function [bTrajNew, traj, info] = fp_liver_particles(policyNet, bInit, opts)
%FP_LIVER_PARTICLES  100細胞（母集団）を有限ホライズン[0,T]でSDE前向き
%                     シミュレーションし、Fokker-Planck方程式の経験分布
%                     近似（パーティクル法）と、母集団が再構成する
%                     血中因子の軌跡 b(t) を得る。
%
%   [bTrajNew, traj, info] = fp_liver_particles(policyNet, bInit, opts)
%
%   このモデルには継続的な外部供給が無いため（DDPGでも初期値を目標値+1000に
%   ずらすだけで、あとは自然に推移させる設計だった）、定常分布は存在しない。
%   そのためこの関数は「burn-inを捨てて後半を平均する」のではなく、
%   [0,T]全体の軌跡 b(t) をそのまま次のPicard反復の入力として返す。
%
%   入力
%     policyNet : hjb_liver_pinn.m で学習した方策ネット（dlnetwork、
%                 入力は正規化済み[x;t]の7次元）。
%                 function_handle @(t,x) または @(t,x,b) も渡せる
%                 （t: スカラー[sec], x: 6×N, b: 4×1 → 6×N の制御を返す）。
%                 controlMode='argminH' では argmin_policy.m を包んだ @(t,x,b) を渡す。
%     bInit     : 4×1  血中因子の初期値（省略時は DDPG と同じ [6000;2000;1000;100]）
%     opts      : struct（省略可）。PARSE_OPTS 参照。
%                 .policyBlood = 'actual'（既定。方策に実際の血中 B^N(t) を渡す）/
%                                'path'（固定経路 .bPath を渡す）
%
%   出力
%     bTrajNew : struct  .t(1×M), .val(4×M)  母集団が再構成した血中因子の軌跡
%     traj     : struct  可視化用の詳細な時系列。.xAll(6×N×M)は全100細胞の
%                状態をまるごと記録したもので、次回のhjb_liver_pinn.m呼び出し
%                時にrefTrajとして渡すと、実際に訪れた状態付近を重点的に
%                学習させることができる。
%     info     : struct  シミュレーション設定など

    if nargin < 2 || isempty(bInit)
        bInit = [6000; 2000; 1000; 100]; % DDPG の resetFcnLocal と同じ
    end
    if nargin < 3, opts = struct(); end
    opts = parse_opts(opts);

    if isfile('re_params.mat')
        S = load('re_params.mat','re');
        re = S.re;
    else
        error(['re_params.mat が見つかりません。model_single.m と同じ ', ...
               're ベクトルを re_params.mat に保存してください。']);
    end

    N       = opts.numCells;
    VoB     = 5; VoL = 1.5; % 流束は liver_cell_drift.m の bflux に内蔵済み。ここでは総量 M の計算にだけ使う
    wX = [1;1;1;1;8;25]; wB = [1;25;8;1];   % total_mass.m と同じ重み
    clipAdd = 0;                            % 'clip' の切り詰めで足した物質の累計（M の単位）
    scaleX  = opts.scaleX;
    sigma   = opts.sigmaFrac .* scaleX;
    T       = opts.T;
    dt      = opts.dt;
    nSteps  = round(T / dt);

    % --- 血管側（model_single.m の "ODEs of Blood vessels" に対応） ---
    r45fun = @(x02, re) re(45) .* x02 ./ (re(46) + x02);
    r46fun = @(x01, re) re(9)  .* x01 ./ (re(10) + x01);
    c3 = 3;

    isFuncPolicy = isa(policyNet, 'function_handle');

    % 共通乱数（common random numbers）: Picard反復ごとに同じ初期分布・同じノイズ列を
    % 使うことで、b(t)の変化を「方策の変化」だけに帰着させ、反復間のMCノイズを消す
    if ~isempty(opts.seed), rng(opts.seed); end

    % --- 初期値の生成（母集団の初期分布。DDPGと同じ「目標値+1000」を中心に） ---
    x0center = scaleX; % 細胞内状態は目標値そのままスタート(+1000は血中因子側のみ)
    x = x0center .* (1 + opts.initSpreadFrac .* randn(6, N));
    x = max(x, 0);
    if ~isempty(opts.x0)
        % 初期状態を外から与える（FBSM 版で、最適応答を計算した細胞と同じ細胞を使うため）。
        % 上の randn は呼んだままにして、ノイズの乱数列を PINN 版と同じに保つ
        x = opts.x0;
    end
    b = bInit;

    % --- 'theory' モード（理論メモ 9.2〜9.4 と同じ定義）の準備 ---
    %   ドリフトは状態を箱 K に射影してから評価する: f(P_K(x), a, P_K(b))（状態そのものは切り詰めない）
    %   血中は b = c + ybar。ybar = 細胞の累積フラックス y_i の平均、c は c と ybar だけの ODE で進める
    isTheory = strcmpi(opts.stateModel, 'theory');
    if isTheory
        [xHi, bHi] = state_box(x, b, T);
        % h(x,a,b) = h1(x,a) - C*b の C を数値で求める（b について厳密に線形）
        xt = repmat(max(x(:,1), 0), 1, 5); at = repmat(aLowHigh_mid(opts), 1, 5);
        [~, hT] = liver_cell_drift_limited(xt, at, [zeros(4,1), 1000 .* eye(4)], re, max(opts.tauFast, dt));
        Cmat = -(hT(:, 2:5) - hT(:, 1)) ./ 1000;
        epsY = opts.epsYFrac .* [6000; 2000; 1000; 100];
        y = zeros(4, N); cBlood = b;      % y_i(0) = 0, c(0) = b(0)
        nBelow = 0; nAbove = 0;           % 射影が効いた（粒子が 0 未満 / 上端より上に出た）ステップ数
    end

    % --- ログ用バッファ ---
    logEvery = max(1, floor(nSteps / opts.numLogPoints));
    nLog = floor(nSteps / logEvery) + 1;
    tLog = zeros(nLog,1);
    bLog = zeros(4, nLog);
    xMeanLog = zeros(6, nLog);
    xStdLog  = zeros(6, nLog);
    xAllLog  = zeros(6, N, nLog); % 100細胞ぶんの状態をまるごと記録
                                   % (次回HJB学習で「実際に訪れた点」として使う)
    aMeanLog = zeros(6, nLog);    % 方策出力aの母集団平均（診断用）
    clipLog  = zeros(1, nLog);    % 'clip' の切り詰めで足した物質の累計（M の単位）
    li = 1;
    tLog(1) = 0; bLog(:,1) = b; xMeanLog(:,1) = mean(x,2); xStdLog(:,1) = std(x,0,2);
    xAllLog(:,:,1) = x;

    aLow  = opts.aLow;
    aHigh = opts.aHigh;

    % --- 共状態（随伴方程式）計算用: 先頭 recordCells 個の細胞の初期状態と、
    %     制御更新ごとの制御・血中状態を記録する（costate_targets.m で使う） ---
    nRec = min(opts.recordCells, N);
    nCtrl = ceil(nSteps / opts.controlEvery);
    if nRec > 0
        recX0 = x(:, 1:nRec);
        recA  = zeros(6, nRec, nCtrl);
        recB  = zeros(4, nCtrl);
    end
    ic = 0;

    for step = 1:nSteps
        tCur = (step-1) * dt;

        % --- 方策の評価（controlEvery ステップごとに更新し、その間は保持する） ---
        if mod(step-1, opts.controlEvery) == 0
            if isFuncPolicy && nargin(policyNet) >= 3
                % 方策に渡す血中: 'actual' = シミュレーション中の実際の血中 B^N(t)（従来どおり）、
                % 'path' = 固定経路 bPath(t)（∇V を学習したのと同じ経路。細胞どうしが独立になる）。
                % どちらでも、血中・細胞のダイナミクスと recB には実際の b を使う。
                if strcmp(opts.policyBlood, 'path') && ~isempty(opts.bPath)
                    bPol = interp1(opts.bPath.t, opts.bPath.val', tCur, 'linear', 'extrap')';
                else
                    bPol = b;
                end
                a = policyNet(tCur, x, bPol); % argmin_policy など、血中状態 b も使う方策
            elseif isFuncPolicy
                a = policyNet(tCur, x); % 6×N の double
            else
                Xn = dlarray(net_input(x, tCur, scaleX, T), 'CB');
                aRaw = forward(policyNet, Xn);
                a = extractdata(aRaw);
            end
            a = min(max(a, aLow), aHigh);
            ic = ic + 1;
            if nRec > 0
                recA(:,:,ic) = a(:, 1:nRec);
                recB(:,ic)   = b;
            end
        end

        if isTheory
            % --- 理論と同じ定義: 射影したドリフト、状態は切り詰めない、y にノイズ ---
            xp = min(max(x, 0), xHi);
            bp = min(max(b, 0), bHi);
            nBelow = nBelow + any(x(:) < 0);
            nAbove = nAbove + any(x(:) > repmat(xHi, N, 1));
            [dxdt, bflux] = liver_cell_drift_limited(xp, a, repmat(bp, 1, N), re, max(opts.tauFast, dt));
            h1 = bflux + Cmat * bp;                                % b を含まない部分 h1(P_K(x), a)
            x = x + dxdt .* dt + sigma .* sqrt(dt) .* randn(6, N);
            y = y + h1 .* dt + epsY .* sqrt(dt) .* randn(4, N);
            kb = [-r46fun(bp(1), re); -r45fun(bp(2), re); c3*r45fun(bp(2), re); r45fun(bp(2), re)];
            cBlood = cBlood + (-Cmat * bp + kb) .* dt;
            b = min(max(cBlood + mean(y, 2), 0), bHi);   % 細胞・方策・ログが見る血中は射影後の値
        else
            % --- 各細胞の細胞内ドリフト + 血中側フラックス ---
            bRep = repmat(b, 1, N);
            % 速い反応 r13 は dt 秒で使い切る速さが上限（陽的Eulerで質量が増えるのを防ぐ）
            [dxdt, bflux] = liver_cell_drift_limited(x, a, bRep, re, max(opts.tauFast, dt));

            % --- 細胞内状態の更新（Euler-Maruyama） ---
            noise = sigma .* sqrt(dt) .* randn(6, N);
            x = x + dxdt .* dt + noise;
            % 非負制約。切り詰めで足した物質の量（重みつき総量 M の単位）を記録する
            clipAdd = clipAdd + VoL * mean(wX' * max(-x, 0));
            x = max(x, 0);

            % --- 血中プールの更新 ---
            % liver_cell_drift.m の bflux は「フルVoLの代表エージェント」として
            % 既に VoL/VoB スケーリング込みで計算されている。N細胞に一般化する際は
            % 1細胞あたり VoL/N を負担させて総和する ( = sum(bflux_k)/N = mean(bflux) )
            % のと等価なので、ここでは単純平均するだけでよい（VoL/VoBを再度掛けない）。
            cellContribToBlood = mean(bflux, 2); % 4×1

            r45 = r45fun(b(2), re);
            r46 = r46fun(b(1), re);
            dGLU  = cellContribToBlood(1) - r46;
            dVLDL = cellContribToBlood(2) - r45;
            dFFA  = cellContribToBlood(3) + c3*r45;
            dGLR  = cellContribToBlood(4) + r45;

            b = b + [dGLU; dVLDL; dFFA; dGLR] .* dt;
            clipAdd = clipAdd + VoB * (wB' * max(-b, 0));
            b = max(b, 0);
        end

        if mod(step, logEvery) == 0
            li = li + 1;
            tLog(li) = step*dt;
            bLog(:,li) = b;
            xMeanLog(:,li) = mean(x,2);
            xStdLog(:,li)  = std(x,0,2);
            xAllLog(:,:,li) = x;
            aMeanLog(:,li) = mean(a,2);
            clipLog(li) = clipAdd;
        end
    end
    tLog = tLog(1:li); bLog = bLog(:,1:li);
    xMeanLog = xMeanLog(:,1:li); xStdLog = xStdLog(:,1:li);
    xAllLog = xAllLog(:,:,1:li);
    aMeanLog = aMeanLog(:,1:li);
    clipLog = clipLog(1:li);

    bTrajNew = struct('t', tLog', 'val', bLog);

    traj = struct('t', tLog, 'b', bLog, 'xMean', xMeanLog, 'xStd', xStdLog, ...
                   'xAll', xAllLog, 'aMean', aMeanLog, 'xFinal', x, 'aFinal', a, 'clipMass', clipLog);
    if nRec > 0
        traj.ctrlRec = struct('x0', recX0, 'a', recA(:,:,1:ic), 'b', recB(:,1:ic), ...
            'dt', dt, 'dtCtrl', opts.controlEvery * dt, 'T', T);
    end
    info = struct('opts', opts, 'bInit', bInit);
    info.stateModel  = opts.stateModel;    % 'clip'（従来）/ 'theory'（理論メモ 9.4）
    info.policyBlood = opts.policyBlood;   % 'actual' / 'path'
    if isTheory
        info.xHi = xHi; info.bHi = bHi; info.Cmat = Cmat;
        info.fracBelow = nBelow / nSteps;   % どれかの粒子が 0 未満にいたステップの割合（下端の射影が効いた）
        info.fracAbove = nAbove / nSteps;   % どれかの粒子が上端より上にいたステップの割合
        traj.yFinal = y;
    end

    save('fp_solution.mat', 'traj', 'info', 'bTrajNew');
    fprintf('[FP] シミュレーション完了。 b(0) = [%s] -> b(T) = [%s]\n', ...
        mat2str(bInit',4), mat2str(bLog(:,end)',4));

    if opts.doPlot
        plot_fp_results(traj);
    end
end

% =====================================================================
function plot_fp_results(traj)
    figure('Name','FP: population statistics');
    subplot(2,1,1);
    plot(traj.t/3600, traj.b'); grid on;
    xlabel('time [hour]'); ylabel('blood level');
    legend({'GLU','VLDL','FFA','GLR'}, 'Location','best');
    title('Blood pool trajectory (shared across 100 cells, finite horizon)');

    subplot(2,1,2);
    plot(traj.t/3600, traj.xMean'); grid on;
    xlabel('time [hour]'); ylabel('mean intracellular level');
    legend({'x05','x06','x07','x08(coa)','x09','x10'}, 'Location','best');
    title('Population mean of intracellular state');

    figure('Name','FP: final population density (empirical, at t=T)');
    labels = {'x05','x06','x07','x08(coa)','x09','x10'};
    for i = 1:6
        subplot(2,3,i);
        histogram(traj.xFinal(i,:), 20);
        title(labels{i});
    end
end

% =====================================================================
function a = aLowHigh_mid(opts)
    a = (opts.aLow + opts.aHigh) ./ 2;
end

% =====================================================================
function opts = parse_opts(opts)
    c = mfg_cost_opts();   % 制御範囲・スケール・時間などは mfg_cost_opts.m と共通
    defaults = struct( ...
        'numCells',       100, ...
        'scaleX',         c.scaleX, ...
        'sigmaFrac',      0.05 / sqrt(24*3600), ...
        'initSpreadFrac', 0.1, ...
        'dt',             10, ...    % [sec] Euler-Maruyamaの刻み幅（24hホライズンなので少し粗くする）
        'T',              c.T, ...   % [sec] ホライズン
        'numLogPoints',   500, ...
        'aLow',           c.aLow, ...
        'aHigh',          c.aHigh, ...
        'doPlot',         true, ...
        'seed',           [], ...    % 乱数シード（[]なら設定しない）
        'controlEvery',   1, ...     % 制御を何ステップごとに再計算するか（間はゼロ次ホールド）
        'tauFast',        c.tauFast, ... % 速い反応 r13 の頭打ちの時定数[秒]
        'recordCells',    0, ...     % 共状態計算用に制御を記録する細胞数（0なら記録しない）
        'x0',             [], ...    % 6×N の初期状態を直接与える場合（[]なら乱数で生成）
        'stateModel',     c.stateModel, ... % 'clip'（従来: 状態を max(x,0) で切り詰め）/
                                     % 'theory'（理論と同じ: 射影したドリフト＋累積フラックス y にノイズ ε）
        'epsYFrac',       0.01 / sqrt(24*3600), ... % 'theory' での y のノイズ ε = epsYFrac*[6000;2000;1000;100]
        'policyBlood',    'actual', ... % 方策に渡す血中: 'actual'=実際のB^N(t), 'path'=固定経路bPath
        'bPath',          [] ...        % policyBlood='path' のときの経路 struct(.t, .val)
    );
    fn = fieldnames(defaults);
    for k = 1:numel(fn)
        if ~isfield(opts, fn{k}) || isempty(opts.(fn{k}))
            opts.(fn{k}) = defaults.(fn{k});
        end
    end
end
