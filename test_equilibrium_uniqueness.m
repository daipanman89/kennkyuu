%TEST_EQUILIBRIUM_UNIQUENESS  初期推定を変えて FBSM-MFG を解き、同じ均衡に行くかを調べる。
%
%   理論（Djete の枠組み）で保証されるのは「均衡が存在すること」と「ε-ナッシュであること」
%   までで、一意性は保証されない（単調性条件が成り立つとは示せていない）。そこで数値的に、
%   血中経路の初期推定を大きく変えて解き、たどり着く均衡が同じかどうかを確かめる。
%     推定1: b(t) = b0 で一定（run_mfg_fbsm.m と同じ）
%     推定2: 低血糖へ下がる経路（GLU: 6000 → 3000）
%     推定3: 高血糖へ上がる経路（GLU: 6000 → 9000）
%     推定4: 制御なし（aRef のまま）で FP を回したときの経路
%   どの推定も b(0) = b0 は同じ（FP は常に b0 から始まる）。
%   混合率は 1/k（1 回目で初期推定を捨てる）にする。1/(k+1) だと初期推定が重み 1/(k+1) で
%   残り、反復が少ないうちは「初期推定の名残り」と「別の均衡」の区別がつかないため。
%   判定は、推定どうしの差が反復とともに 0 へ向かって縮むかどうかで行う（差の推移を表示する）。
%   結果は uniqueness_results.mat に保存し、図を描く。
%   重いので、既定では細胞数・反復回数を run_mfg_fbsm.m より少なくしている。

clearvars; clc;

%% ---- 設定 ----
T            = 24*3600;
N            = 30;      % 細胞数（run_mfg_fbsm.m は100）
maxOuterIter = 20;
tolRel       = 1e-3;

costOpts = mfg_cost_opts();
costOpts.T = T;
brOpts = costOpts;
brOpts.dt = 1; brOpts.dtCtrl = 10;
brOpts.maxSweeps = 40; brOpts.minSweeps = 5; brOpts.tolRel = 1e-2;
fpOpts = struct('T', T, 'numCells', N, 'dt', 1, 'doPlot', false, ...
                'seed', 1, 'controlEvery', brOpts.dtCtrl / 1);
R = load('re_params.mat', 're'); re = R.re;
b0 = [6000; 2000; 1000; 100];
rng(fpOpts.seed);
x0 = max(costOpts.scaleX .* (1 + 0.1 .* randn(6, N)), 0);
fpOpts.x0 = x0;

%% ---- 初期推定 ----
tg = linspace(0, T, 25);
ramp = @(bEnd) struct('t', tg, 'val', b0 + (bEnd - b0) .* (tg / T));
aRef = min(max(costOpts.aRef, costOpts.aLow), costOpts.aHigh);
[bFree, ~] = fp_liver_particles(@(t, x, b) repmat(aRef, 1, size(x, 2)), b0, fpOpts);
guesses = { ramp(b0), ramp([3000; 2000; 1000; 100]), ramp([9000; 2000; 1000; 100]), ...
            struct('t', bFree.t, 'val', bFree.val) };
names = {'一定 b0', '低血糖へ', '高血糖へ', '制御なしの経路'};

%% ---- 各推定から解く ----
nG = numel(guesses);
res = cell(1, nG);
for g = 1:nG
    fprintf('\n===== 推定 %d: %s =====\n', g, names{g});
    tic;
    [bT, ~, info] = mfg_fbsm_solve(guesses{g}, x0, b0, re, costOpts, brOpts, fpOpts, ...
                                   maxOuterIter, tolRel, [], true, true);
    res{g} = struct('bTraj', bT, 'info', info, 'time', toc);
end

%% ---- 比較 ----
tc = res{1}.bTraj.t;
Bc = zeros(4, numel(tc), nG);
for g = 1:nG
    Bc(:, :, g) = interp1(res{g}.bTraj.t, res{g}.bTraj.val', tc, 'linear', 'extrap')';
end
fprintf('\n===== 均衡どうしの差（血中経路の相対差 ||b_i - b_j|| / ||b_1||） =====\n');
D = zeros(nG);
for i = 1:nG
    for j = 1:nG
        D(i, j) = norm(Bc(:, :, i) - Bc(:, :, j), 'fro') / norm(Bc(:, :, 1), 'fro');
    end
end
disp(D);
% 差の推移: 推定 g と推定 1 の差（反復ごと）。縮んでいれば同じ均衡へ向かっている
fprintf('\n推定1 との差の推移（反復ごと。共通の反復数まで）\n');
kMin = min(cellfun(@(r) r.info.iters, res));
Dk = zeros(nG, kMin);
for k = 1:kMin
    B1 = res{1}.info.bHist{k};
    for g = 2:nG
        Bg = interp1(res{g}.info.bHist{k}.t, res{g}.info.bHist{k}.val', B1.t, 'linear', 'extrap')';
        Dk(g, k) = norm(Bg - B1.val, 'fro') / norm(B1.val, 'fro');
    end
end
for g = 2:nG
    fprintf('  %-14s %s\n', names{g}, mat2str(Dk(g, :), 3));
end
fprintf('最後の不動点残差: %s\n', mat2str(cellfun(@(r) r.info.relChange(end), res), 3));
fprintf('平均コスト       : %s\n', mat2str(cellfun(@(r) r.info.Jmean(end), res), 6));
fprintf('GLU(T)           : %s\n', mat2str(squeeze(Bc(1, end, :))', 5));
fprintf(['読み方: 差が反復とともに縮み、最後に不動点残差と同じ程度（1e-3〜1e-2）になれば、\n', ...
         'どの推定からも同じ均衡に行っている（一意性の数値的な裏づけ。証明ではない）。\n', ...
         '差が縮まずに残り、どちらも不動点残差が小さいなら、均衡が複数ある可能性がある。\n']);
save('uniqueness_results.mat', 'res', 'names', 'guesses', 'D', 'Dk', 'Bc', 'tc', '-v7.3');

figure('Name', '初期推定を変えたときの均衡');
lbl = {'GLU', 'VLDL', 'FFA', 'GLR'};
for s = 1:4
    subplot(2, 2, s); hold on;
    for g = 1:nG
        plot(guesses{g}.t / 3600, guesses{g}.val(s, :), ':', 'LineWidth', 1);
    end
    set(gca, 'ColorOrderIndex', 1);
    for g = 1:nG
        plot(tc / 3600, Bc(s, :, g), '-', 'LineWidth', 1.4);
    end
    grid on; xlabel('time [hour]'); title(lbl{s});
    if s == 1, legend([strcat(names, '（推定）'), strcat(names, '（均衡）')], 'Location', 'best'); end
end
