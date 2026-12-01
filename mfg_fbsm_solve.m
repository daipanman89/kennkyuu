function [bTraj, A, info] = mfg_fbsm_solve(bGuess, x0, b0, re, costOpts, brOpts, fpOpts, maxOuterIter, tolRel, A, verbose)
%MFG_FBSM_SOLVE  FBSM-MFG の外側反復（run_mfg_fbsm.m と同じ手順）を関数にしたもの。
%
%   [bTraj, A, info] = mfg_fbsm_solve(bGuess, x0, b0, re, costOpts, brOpts, fpOpts, ...
%                                     maxOuterIter, tolRel, A, verbose)
%
%   bGuess : 血中経路の初期推定 struct('t', 1×K, 'val', 4×K)。val(:,1) は b0 と一致させること
%            （FP は bGuess ではなく b0 から始める）。
%   A      : 制御の初期推定（6×N×nCtrl、[] なら fbsm_best_response の既定）
%   手順: b(t) 所与 → FBSM で最適応答 → FP → fictitious play（混合率 1/(k+1)）で b(t) を更新。
%   info.relChange : 反復ごとの不動点残差,  info.Jmean : 最適応答のコストの細胞平均,
%   info.traj      : 最後の FP の結果（母集団平均など）
    if nargin < 10, A = []; end
    if nargin < 11, verbose = true; end
    nCtrl = round(costOpts.T / brOpts.dtCtrl);
    bTraj = bGuess;
    relHist = nan(1, maxOuterIter); Jhist = nan(1, maxOuterIter);
    traj = [];
    for k = 1:maxOuterIter
        [A, brInfo] = fbsm_best_response(x0, bTraj, re, brOpts, A);
        brOpts.omega0 = min(1, max(2 .* brInfo.omega, 1/64));
        Ahold = A;
        fpPolicy = @(t, x, b) Ahold(:, :, min(floor(t / brOpts.dtCtrl) + 1, nCtrl));
        [bNew, traj] = fp_liver_particles(fpPolicy, b0, fpOpts);
        bOld = interp1(bTraj.t, bTraj.val', bNew.t, 'linear', 'extrap')';
        alpha = 1 / (k + 1);
        relHist(k) = norm(bNew.val - bOld, 'fro') / max(norm(bOld, 'fro'), 1e-8);
        Jhist(k) = mean(brInfo.J);
        bTraj = struct('t', bNew.t, 'val', (1 - alpha) .* bOld + alpha .* bNew.val);
        if verbose
            fprintf('  反復 %2d: 不動点残差 %.4g, 平均コスト %.6g, GLU(T) = %.1f\n', ...
                k, relHist(k), Jhist(k), bTraj.val(1, end));
        end
        if relHist(k) < tolRel, break; end
    end
    info = struct('relChange', relHist(1:k), 'Jmean', Jhist(1:k), 'traj', traj, 'iters', k);
end
