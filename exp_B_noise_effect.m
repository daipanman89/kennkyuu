function exp_B_noise_effect(sigmaScales)
%EXP_B_NOISE_EFFECT  実験 B：FBSM の最適応答はノイズなし（σ = 0）で計算しているので、
%   その近似がどれだけ効くかを見る。均衡の制御（fbsm_state.mat の A）を固定し、
%   FP の細胞ノイズ σ の大きさだけを変えて 100 細胞を動かし、血中経路と x05・coa を比べる。
%
%   exp_B_noise_effect                 % σ = 既定（5 %/24h）× [1, 0.2, 0.02, 0]
%   exp_B_noise_effect([1 0.5 0.1 0])  % 倍率を指定
%
%   既定の σ（mfg_cost_opts と fp_liver_particles の sigmaFrac = 0.05/√(24h)）は
%   「24 時間で状態の約 5 %」。σ → 0 で差が消えていけば、FBSM の σ = 0 近似の誤差は
%   σ の大きさで抑えられる、と言える。所要時間は FP を σ の数だけ回すぶん（FBSM は回さない）。
    if nargin < 1, sigmaScales = [1, 0.2, 0.02, 0]; end
    St = load('fbsm_state.mat', 'A', 'x0', 'bTraj');
    c = mfg_cost_opts();
    [~, N, nCtrl] = size(St.A);
    dtCtrl = 10; T = nCtrl * dtCtrl;
    pol = @(t, x, b) St.A(:, :, min(floor(t / dtCtrl) + 1, nCtrl));
    base = struct('T', T, 'numCells', N, 'dt', 1, 'doPlot', false, 'seed', 1, ...
                  'controlEvery', dtCtrl, 'x0', St.x0);
    sig0 = 0.05 / sqrt(24 * 3600);
    nS = numel(sigmaScales);
    B = cell(1, nS); X = cell(1, nS);
    for i = 1:nS
        o = base; o.sigmaFrac = sig0 * sigmaScales(i);
        [bN, tr] = fp_liver_particles(pol, St.bTraj.val(:, 1), o);
        B{i} = bN; X{i} = tr;
    end
    [~, iRef] = min(sigmaScales);    % 比べる基準（σ が一番小さいもの、既定では σ = 0）
    fprintf('\n===== 実験 B：細胞ノイズ σ の大きさの影響（制御は均衡の制御で固定） =====\n');
    fprintf('基準: σ × %g\n', sigmaScales(iRef));
    fprintf('%10s %16s %14s %14s %12s %12s\n', 'σ の倍率', '血中経路の相対差', 'x05 平均の差', 'coa 平均の差', 'GLU(T)', 'coa(T)');
    for i = 1:nS
        db = norm(B{i}.val - B{iRef}.val, 'fro') / norm(B{iRef}.val, 'fro');
        dx = norm(X{i}.xMean(1, :) - X{iRef}.xMean(1, :)) / norm(X{iRef}.xMean(1, :));
        dc = norm(X{i}.xMean(4, :) - X{iRef}.xMean(4, :)) / norm(X{iRef}.xMean(4, :));
        fprintf('%10g %16.3e %14.3e %14.3e %12.1f %12.1f\n', sigmaScales(i), db, dx, dc, ...
            B{i}.val(1, end), X{i}.xMean(4, end));
    end
    fprintf(['読み方: σ × 1（理論と FP の設定）と基準との差が小さければ、FBSM を σ = 0 で解いた近似の\n', ...
             '影響は小さい。差が σ にほぼ比例して小さくなれば、σ → 0 で元の問題に近づいている。\n']);
    save('expB_results.mat', 'sigmaScales', 'B', 'X');

    figure('Name', '実験 B：σ を変えたときの GLU と coa');
    subplot(2, 1, 1); hold on;
    for i = 1:nS, plot(B{i}.t / 3600, B{i}.val(1, :), 'LineWidth', 1.2); end
    grid on; xlabel('time [hour]'); title('血中 GLU');
    legend(arrayfun(@(s) sprintf('σ × %g', s), sigmaScales, 'UniformOutput', false), 'Location', 'best');
    subplot(2, 1, 2); hold on;
    for i = 1:nS, plot(X{i}.t / 3600, X{i}.xMean(4, :), 'LineWidth', 1.2); end
    grid on; xlabel('time [hour]'); title('coa（細胞平均）');
end
