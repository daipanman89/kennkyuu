function exp_A_mean_path_residual(halfOnly)
%EXP_A_MEAN_PATH_RESIDUAL  実験 A：答えとして出している「平均経路」の不動点残差を測る。
%
%   exp_A_mean_path_residual          % 後半の平均経路と、最後の混合後の経路の両方を評価
%   exp_A_mean_path_residual(true)    % 後半の平均経路だけ（時間が半分）
%
%   run_mfg_fbsm.m の結果（fbsm_iter_XX.mat と fbsm_state.mat）を使う。
%   fictitious play で答えとして出しているのは、各反復の FP 出力 Φ(b_k) の後半の平均 b̄
%   （plot_picard_convergence.m の「後半の平均」の図）。その b̄ を入力として Φ を 1 回だけ
%   計算し（FBSM で最適応答 → 100 細胞の FP）、本当の精度
%       ||Φ(b̄) - b̄|| / ||b̄||
%   を表示する。設定（重み・スイープ数・細胞・乱数）は run_mfg_fbsm.m と同じ。
%   所要時間は run_mfg_fbsm.m の 1 反復ぶん × 評価する経路の数。
    if nargin < 1, halfOnly = false; end
    prefix = 'fbsm_iter_';
    f = dir([prefix '*.mat']);
    if isempty(f), error('fbsm_iter_XX.mat がありません。先に run_mfg_fbsm を実行してください。'); end
    nums = sort(cellfun(@(s) str2double(regexprep(s, ['^' prefix '(\d+)\.mat$'], '$1')), {f.name}));
    nums = nums(~isnan(nums));
    nK = numel(nums);
    half = nums(max(1, floor(nK / 2) + 1):end);

    % 後半の Φ(b_k) の平均 b̄
    phi = [];
    for k = half
        S = load(sprintf('%s%02d.mat', prefix, k), 'traj');
        if isempty(phi), tPhi = S.traj.t(:)'; phi = zeros(4, numel(tPhi)); end
        phi = phi + interp1(S.traj.t(:), S.traj.b', tPhi(:), 'linear', 'extrap')';
    end
    bBar = struct('t', tPhi, 'val', phi / numel(half));
    L = load(sprintf('%s%02d.mat', prefix, nums(end)), 'bTraj', 'costOpts', 'brOpts');
    cand = {bBar, L.bTraj};
    names = {sprintf('後半（反復 %d〜%d）の Φ(b_k) の平均 b̄', half(1), half(end)), ...
             sprintf('最後の混合後の経路 b_%d', nums(end))};
    if halfOnly, cand = cand(1); names = names(1); end

    St = load('fbsm_state.mat', 'A', 'x0');
    R = load('re_params.mat', 're'); re = R.re;
    brOpts = L.brOpts;
    N = size(St.x0, 2);
    fpOpts = struct('T', L.costOpts.T, 'numCells', N, 'dt', 1, 'doPlot', false, ...
                    'seed', 1, 'controlEvery', brOpts.dtCtrl, 'x0', St.x0);
    nCtrl = round(L.costOpts.T / brOpts.dtCtrl);

    fprintf('\n===== 実験 A：平均経路の不動点残差（反復 %d 回分の結果を使用） =====\n', nK);
    res = zeros(1, numel(cand)); out = cell(1, numel(cand));
    for i = 1:numel(cand)
        fprintf('\n--- %s ---\n', names{i});
        [A, br] = fbsm_best_response(St.x0, cand{i}, re, brOpts, St.A);
        pol = @(t, x, b) A(:, :, min(floor(t / brOpts.dtCtrl) + 1, nCtrl));
        [bNew, traj] = fp_liver_particles(pol, cand{i}.val(:, 1), fpOpts);
        bIn = interp1(cand{i}.t(:), cand{i}.val', bNew.t(:), 'linear', 'extrap')';
        res(i) = norm(bNew.val - bIn, 'fro') / norm(bIn, 'fro');
        out{i} = struct('bIn', bIn, 'bOut', bNew, 'traj', traj, 'pmpRes', br.hist(end).pmpRes, ...
                        'sweeps', numel(br.hist) - 1, 'Jmean', mean(br.J));
        fprintf('  ||Φ(b) - b|| / ||b|| = %.4g   （FBSM %d スイープ、PMP 残差 %.3g、平均コスト %.6g）\n', ...
            res(i), out{i}.sweeps, out{i}.pmpRes, out{i}.Jmean);
    end
    fprintf('\n===== まとめ =====\n');
    for i = 1:numel(cand)
        fprintf('  %-40s 残差 %.4g\n', names{i}, res(i));
    end
    fprintf(['読み方: 発表で示す平均経路の精度は、1 行目の値。最後の反復の残差（run_mfg_fbsm の\n', ...
             '表示、例 0.026）は「1 回の反復の入力と出力の差」で、平均経路の精度とは別物。\n']);
    save('expA_results.mat', 'names', 'res', 'out', 'bBar');

    figure('Name', '実験 A：平均経路 b̄ と Φ(b̄)');
    lbl = {'GLU', 'VLDL', 'FFA', 'GLR'};
    for s = 1:4
        subplot(2, 2, s);
        plot(out{1}.bOut.t / 3600, out{1}.bIn(s, :), '-', out{1}.bOut.t / 3600, out{1}.bOut.val(s, :), '--', 'LineWidth', 1.3);
        grid on; xlabel('time [hour]'); title(lbl{s});
        if s == 1, legend({'b̄（入力）', 'Φ(b̄)（出力）'}, 'Location', 'best'); end
    end
end
