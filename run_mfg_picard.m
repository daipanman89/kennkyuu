%RUN_MFG_PICARD  HJB(代表エージェント,有限ホライズン,Deep BSDE法) と FP(100細胞) を
%                 交互に解いて、血中因子の軌跡 b(t) の不動点を求める外側ループ。
%
%   このモデルには継続的な外部供給が無い（DDPGでも初期値を目標値+1000に
%   ずらして、あとは自然推移させる設計）ため、b は定数ではなく
%   時間の関数 b(t)（軌跡）として扱う。
%
%   構造（Picard反復 / fictitious play）:
%     1) bTraj_k を所与として hjb_liver_deepbsde.m で有限ホライズンの
%        最適方策 a(t,x) を求める（血中→細胞、一方向の結合）。
%        前回のFPロールアウトの実軌道(refTraj)があれば、チャンク開始点の
%        サンプリングに混ぜる（重点サンプリング）。
%     2) その方策で fp_liver_particles.m を実行し、100細胞を
%        [0,T]で前向きシミュレーション。母集団の代謝フラックスを
%        集計して新しい軌跡 bTraj_{k+1} を再構成する（細胞→血中）
%     3) bTraj_{k+1} と bTraj_k の差が小さくなるまで 1)-2) を繰り返す
%        （ダンピングを入れて振動を抑える。両者は同じ時間グリッドを
%         共有するので、時刻ごとに単純平均でダンピングできる）
%
%   事前準備: re_params.mat に既存モデルの反応速度パラメータ re を保存しておくこと。

clearvars; clc;

%% ---- 共通設定 ----
T = 24*3600; % 24時間（DDPGのt1=360sec×240step相当）

%% ---- Picard反復の設定 ----
maxOuterIter = 40;
damping      = 0.2;          % dampingMode='constant' のときの混合率
% 'fictitious': 混合率を α_k = 1/(k+1) と反復ごとに小さくする（fictitious play）。
%   これまでの結果の平均 b_{k+1} = (k b_k + Φ(b_k))/(k+1) を取ることに相当し、
%   最適応答が b に対して不連続に切り替わる（bang-bang な制御）場合でも、
%   一定の混合率のような振動（残差が 0.1〜0.3 で横ばい）を起こしにくい。
dampingMode  = 'fictitious'; % 'fictitious' または 'constant'
tolRel       = 1e-3;
% 途中から再開する場合は、その反復番号を入れる（例: 20 なら mfg_iter_20.mat から再開）。
% 0 なら最初から。再開時も不動点残差・b(T)の推移は plot_picard_convergence.m で見られる。
resumeFrom   = 0;
% 方策 a*(t,x,b) = argmin_a H に渡す血中:
%   'actual' : シミュレーション中の実際の血中 B^N(t)（従来どおり。細胞が血中を感知する閉ループ）
%   'path'   : 固定経路 bTraj(t)（∇V を学習したのと同じ経路。細胞どうしが独立になる）
% 結果ファイルは 'actual' なら従来どおり mfg_iter_XX.mat / mfg_state.mat、
% 'path' なら mfg_path_iter_XX.mat / mfg_path_state.mat（上書きしないように分ける）。
% plot_picard_convergence.m で見るときは prefix を 'mfg_path_iter_' にする。
policyBloodMode = 'actual';

% PINN版のオプション
hjbOpts = struct('T', T, 'numIters', 40000, 'batchSize', 256, ...
                  'lrValue', 1e-3, 'lrPolicy', 1e-4, 'printEvery', 1000);

fpOpts = struct('T', T, 'numCells', 100, 'dt', 1, 'doPlot', false, ... % dt=10は不安定と判明(diagnose_stability.m)
                'seed', 1, ...       % 全反復で同じ乱数列（共通乱数）を使い、MCノイズによる振動を防ぐ
                'controlEvery', 10, ... % argminH の制御は10秒ごとに再計算（∇Vの評価が重いため）
                'recordCells', 16);     % 共状態（随伴方程式）を計算する細胞数
R = load('re_params.mat', 're'); re = R.re;
hjbSeed = 1;

%% ---- 初期値（DDPGと同じ） ----
% DDPG（model_singlea2.m の resetFcnLocal）と同じ血中初期値:
% GLU, VLDL は目標値+1000、FFA, GLR は目標値そのまま
b0 = [6000; 2000; 1000; 100]; % [GLU;VLDL;FFA;GLR]

% 初回のbTraj推定：時間一定（b0のまま）と仮定してスタート
bTraj = struct('t', [0, T], 'val', [b0, b0]);
if strcmp(policyBloodMode, 'path')
    filePrefix = 'mfg_path_iter_'; stateFile = 'mfg_path_state.mat';
else
    filePrefix = 'mfg_iter_';      stateFile = 'mfg_state.mat';
end
refTraj = []; % 初回はまだFPの実軌道が無いので、チャンク開始点は一様サンプリングのみ

bHistoryFinal = zeros(4, maxOuterIter+1); % 各反復での b(T)（終端値）の推移を記録（収束の目安表示用）
bHistoryFinal(:,1) = b0;
valueNet = []; policyNet = []; % 2回目以降は前回のネットからウォームスタートする

if resumeFrom > 0
    Rz = load(sprintf('%s%02d.mat', filePrefix, resumeFrom), 'bTraj', 'valueNet', 'policyNet', 'traj', 'cs');
    bTraj = Rz.bTraj; valueNet = Rz.valueNet; policyNet = Rz.policyNet;
    refTraj = struct('t', Rz.traj.t, 'xAll', Rz.traj.xAll);
    if isfield(Rz, 'cs') && ~isempty(Rz.cs), refTraj.costate = Rz.cs; end
    bHistoryFinal(:, 1:resumeFrom) = NaN;
    bHistoryFinal(:, resumeFrom+1) = bTraj.val(:,end);
    fprintf('%s%02d.mat から再開します。\n', filePrefix, resumeFrom);
end

for k = resumeFrom+1:maxOuterIter
    fprintf('\n========== Picard反復 %d / %d ==========\n', k, maxOuterIter);
    fprintf('現在の b(0) = [%s]\n', mat2str(bTraj.val(:,1)',4));

    % --- 1) HJBを解く（代表エージェントの最適方策、有限ホライズン、PINN法） ---
    % refTraj: 前回のFPロールアウトの実軌道（k=1では空 = 一様サンプリングのみ）
    % 前回のネットを初期値にする（毎回ランダム初期化すると、HJBの未収束ぶんの
    % ばらつきが反復ごとに入れ替わり、b(t)が収束せず振動する原因になる）
    hjbOptsK = hjbOpts;
    hjbOptsK.seed = hjbSeed;
    hjbOptsK.initValueNet  = valueNet;
    hjbOptsK.initPolicyNet = policyNet;
    if k > 1
        hjbOptsK.pretrainIters = 0; % Valueは前回の解から始まるので事前学習は不要
    end
    [valueNet, policyNet, hjbInfo] = hjb_liver_pinn(bTraj, hjbOptsK, refTraj);

    % --- 2) FPを解く（100細胞シミュレーションで新しいb(t)を再構成） ---
    % controlMode='argminH' では、各細胞の制御を ∇V から a* = argmin_a H で直接計算する
    if strcmp(hjbInfo.opts.controlMode, 'argminH')
        fpPolicy = @(t, x, b) argmin_policy(valueNet, t, x, b, re, hjbInfo.opts);
    else
        fpPolicy = policyNet;
    end
    fpOpts.policyBlood = policyBloodMode;   % 'actual' または 'path'
    fpOpts.bPath = bTraj;                   % 'path' のとき方策に渡す経路（今回 ∇V を学習した経路）
    [bTrajNew, traj, fpInfo] = fp_liver_particles(fpPolicy, bTraj.val(:,1), fpOpts); %#ok<ASGLU>

    % --- 次回のHJB学習で使う「実際に訪れた点」として今回のtrajを保存 ---
    refTraj = struct('t', traj.t, 'xAll', traj.xAll);

    % --- 次回のHJB学習で使う共状態: 今回の制御に沿って随伴方程式を後ろ向きに解く ---
    cs = [];
    if hjbInfo.opts.w_costate > 0 && isfield(traj, 'ctrlRec')
        cs = costate_targets(traj, re, hjbInfo.opts);
        refTraj.costate = cs;
    end

    % --- 3) 時刻グリッドを揃えてダンピング、収束判定 ---
    bOldOnNewGrid = interp1(bTraj.t, bTraj.val', bTrajNew.t, 'linear', 'extrap')';
    if strcmp(dampingMode, 'fictitious')
        alpha = 1 / (k + 1);
    else
        alpha = damping;
    end
    bUpdatedVal = (1-alpha) .* bOldOnNewGrid + alpha .* bTrajNew.val;

    % 不動点残差 ||Φ(b_k) - b_k|| / ||b_k||（ダンピング前で評価する。ダンピング後の差で
    % 評価すると damping 倍だけ小さく見え、許容値が実質 1/damping 倍緩くなってしまう）
    relChange = norm(bTrajNew.val - bOldOnNewGrid, 'fro') / max(norm(bOldOnNewGrid,'fro'), 1e-8);

    fprintf('b_new(T)(FPより) = [%s]\n', mat2str(bTrajNew.val(:,end)',4));
    fprintf('b_updated(T)     = [%s]   (不動点残差 %.4g, 混合率 %.3g)\n', mat2str(bUpdatedVal(:,end)',4), relChange, alpha);

    bTraj = struct('t', bTrajNew.t, 'val', bUpdatedVal);
    bHistoryFinal(:,k+1) = bUpdatedVal(:,end);

    save(sprintf('%s%02d.mat', filePrefix, k), 'bTraj', 'valueNet', 'policyNet', 'traj', 'hjbInfo', 'fpInfo', 'cs', '-v7.3');

    if relChange < tolRel
        fprintf('\n収束しました（不動点残差 %.4g < 許容値 %.4g）。反復 %d で終了。\n', ...
            relChange, tolRel, k);
        bHistoryFinal = bHistoryFinal(:,1:k+1);
        break;
    end
end

save(stateFile, 'bTraj', 'policyBloodMode'); % 次回起動時のウォームスタート用

figure('Name','Picard反復の収束履歴（終端値 b(T)）');
plot(0:size(bHistoryFinal,2)-1, bHistoryFinal', '-o'); grid on;
xlabel('outer iteration k'); ylabel('blood level at t=T');
legend({'GLU','VLDL','FFA','GLR'}, 'Location','best');
title('MFG fixed point: convergence of b(T) across outer iterations');

figure('Name','最終的な血中因子の軌跡 b(t)');
plot(bTraj.t/3600, bTraj.val'); grid on;
xlabel('time [hour]'); ylabel('blood level');
legend({'GLU','VLDL','FFA','GLR'}, 'Location','best');
title('MFG equilibrium trajectory b*(t)');

% --- コストに直接効いている細胞内状態（x05, coa=x08）も表示する ---
targetX05 = 5000 * (5/1.5); % hjb_liver_pinn.m のデフォルトと合わせること
targetCoA = 1000;

figure('Name','最終反復：x05(肝グリコーゲン相当)とcoa(x08)の母集団平均');
subplot(2,1,1);
plot(traj.t/3600, traj.xMean(1,:), 'LineWidth',1.3); hold on;
yline(targetX05, 'k--', 'DisplayName','x05 target');
grid on; xlabel('time [hour]'); ylabel('x05 (mean)');
legend({'x05 (population mean)','target'}, 'Location','best');
title('x05: 肝グリコーゲン相当（血中GLUと3.33倍の釣り合い関係）');

subplot(2,1,2);
plot(traj.t/3600, traj.xMean(4,:), 'LineWidth',1.3); hold on;
yline(targetCoA, 'k--', 'DisplayName','coa target');
grid on; xlabel('time [hour]'); ylabel('coa=x08 (mean)');
legend({'coa (population mean)','target'}, 'Location','best');
title('coa(x08): ATP変換経路への基質');

fprintf('\n最終的な血中因子の軌跡（平均場均衡） b*(T) = [%s]\n', mat2str(bTraj.val(:,end)',4));
fprintf('最終反復のx05(T)平均 = %.4g （目標 %.4g）\n', traj.xMean(1,end), targetX05);
fprintf('最終反復のcoa(T)平均 = %.4g （目標 %.4g）\n', traj.xMean(4,end), targetCoA);
