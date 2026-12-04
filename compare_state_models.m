%COMPARE_STATE_MODELS  FP の 2 つの状態モデルを同じ制御・同じ乱数で比べる。
%
%   'clip'   : 従来のコード。状態をそのまま進め、負になった分を max(x,0) で切り詰める。
%   'theory' : 理論メモ 9.4 と同じ定義。ドリフトを箱 K に射影した状態で評価し
%              （f(P_K(x), a, P_K(b))）、状態そのものは切り詰めない。累積フラックス y に
%              小さいノイズ ε > 0 を入れ、血中は b = c + ybar で作る。
%   2 つの b(t) がほぼ同じなら、従来の数値結果はそのまま理論のモデルの近似解として使える。
%   なお下端（0）の射影は、枯渇しやすい x07・x09 がノイズで少し負になるため頻繁に効く。
%   これは理論のモデルの定義どおりの挙動（ドリフトは 0 での値を使う）で、負の幅は σ 程度。
%   制御には fbsm_state.mat の最適制御（あれば）、なければ aRef（基準の制御）を使う。
%   重みつき総量 M(t) も両モードで計算し、'clip' の切り詰めで増えた物質の量を時間ごとに表示する。

clearvars; clc;
T = 24*3600; N = 100;
c = mfg_cost_opts();
b0 = [6000; 2000; 1000; 100];
rng(1); x0 = max(c.scaleX .* (1 + 0.1 .* randn(6, N)), 0);
dtCtrl = 10; nCtrl = round(T / dtCtrl);
if isfile('fbsm_state.mat')
    S = load('fbsm_state.mat', 'A', 'x0'); A = S.A; x0 = S.x0; N = size(x0, 2);
    pol = @(t, x, b) A(:, :, min(floor(t / dtCtrl) + 1, nCtrl));
    fprintf('fbsm_state.mat の最適制御を使います。\n');
else
    aRef = min(max(c.aRef, c.aLow), c.aHigh);
    pol = @(t, x, b) repmat(aRef, 1, size(x, 2));
    fprintf('fbsm_state.mat がないので、基準の制御 aRef を使います。\n');
end
base = struct('T', T, 'numCells', N, 'dt', 1, 'doPlot', false, 'seed', 1, ...
              'controlEvery', dtCtrl, 'x0', x0);
o1 = base; o1.stateModel = 'clip';
o2 = base; o2.stateModel = 'theory';
[b1, t1] = fp_liver_particles(pol, b0, o1);
[b2, t2, i2] = fp_liver_particles(pol, b0, o2);

rel = norm(b2.val - b1.val, 'fro') / norm(b1.val, 'fro');
fprintf('\n血中経路の相対差 ||b_theory - b_clip|| / ||b_clip|| = %.3e\n', rel);
fprintf('GLU(T): clip %.2f, theory %.2f\n', b1.val(1, end), b2.val(1, end));
fprintf('射影が効いたステップの割合: 下端 0（どれかの粒子が負） %.2f %%,  上端 %.2f %%\n', ...
    100 * i2.fracBelow, 100 * i2.fracAbove);
fprintf('箱 K の上端: x <= %s\n              b <= %s\n', mat2str(i2.xHi', 3), mat2str(i2.bHi', 3));
fprintf('実際の最大値: x %s\n              b %s\n', ...
    mat2str(max(max(t2.xAll, [], 3), [], 2)', 3), mat2str(max(b2.val, [], 2)', 3));
fprintf('x の最小値（theory。負なら 0 の境界をノイズで越えている）: %s\n', ...
    mat2str(min(min(t2.xAll, [], 3), [], 2)', 3));

% 重みつき総量 M(t)（total_mass.m）。'clip' は負になった分を 0 に切り上げるので物質が増える。
% 2 つのモードの M の差が、切り詰めで「無から」増えた物質の量の目安になる。
nL = numel(t1.t);
M1 = zeros(1, nL); M2 = zeros(1, nL);
for j = 1:nL
    M1(j) = total_mass(t1.xAll(:, :, j), t1.b(:, j));
    M2(j) = total_mass(t2.xAll(:, :, j), t2.b(:, j));
end
fprintf('\n重みつき総量 M（M(0) に対する比）と、clip の切り詰めで足された物質（M(0) に対する %%）\n');
fprintf('  （2 つのモードはノイズの乱数列がずれるので、M の差にはノイズの違いも入る。\n');
fprintf('    切り詰めの影響は「足された量」で見る）\n');
for th = [1 2 6 12 24]
    [~, j] = min(abs(t1.t / 3600 - th));
    if abs(t1.t(j) / 3600 - th) > 0.5, continue; end
    fprintf('  %4.1f 時間: M/M0 clip %.5f, theory %.5f   切り詰めで足された量 %.3f %%\n', t1.t(j) / 3600, ...
        M1(j) / M1(1), M2(j) / M2(1), 100 * t1.clipMass(j) / M1(1));
end
fprintf('  終端（%.1f 時間）: 切り詰めで足された量 %.3f %%\n', t1.t(end) / 3600, 100 * t1.clipMass(end) / M1(1));
for th = [2 24]
    [~, j1] = min(abs(b1.t / 3600 - th));
    if abs(b1.t(j1) / 3600 - th) > 0.5, continue; end
    fprintf('  %4.1f 時間までの血中経路の相対差: %.3e\n', b1.t(j1) / 3600, ...
        norm(b2.val(:, 1:j1) - b1.val(:, 1:j1), 'fro') / norm(b1.val(:, 1:j1), 'fro'));
end

figure('Name', '状態モデルの比較（clip vs theory）');
lbl = {'GLU', 'VLDL', 'FFA', 'GLR'};
for s = 1:4
    subplot(2, 2, s);
    plot(b1.t / 3600, b1.val(s, :), '-', b2.t / 3600, b2.val(s, :), '--', 'LineWidth', 1.3);
    grid on; xlabel('time [hour]'); title(lbl{s});
    if s == 1, legend({'clip（従来）', 'theory（理論の定義）'}, 'Location', 'best'); end
end
figure('Name', '重みつき総量 M(t)');
plot(t1.t / 3600, M1 / M1(1), '-', t2.t / 3600, M2 / M2(1), '--', 'LineWidth', 1.3); grid on;
xlabel('time [hour]'); ylabel('M(t) / M(0)'); legend({'clip（従来）', 'theory（理論の定義）'}, 'Location', 'best');
