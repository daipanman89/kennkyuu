function diagnose_best_response(doMoreSweeps, nMore, gTest)
%DIAGNOSE_BEST_RESPONSE  test_equilibrium_uniqueness.m の「最適応答の一致チェック」の続き。
%   同じ血中経路 b(t) に対して、出発点の違う FBSM が別々の制御に着いたとき、
%   「最適応答が複数ある（局所解が複数）」のか「コストの谷が平らで収束が遅いだけ」なのかを切り分ける。
%
%   uniqueness_results.mat（test_equilibrium_uniqueness.m の出力）を読み、次を表示する。
%   (1) 線分上のコスト: 推定1 の制御 A1 と推定 g の制御 Ag を結ぶ線分 (1-s)A1 + s*Ag 上で
%       コスト J(s) を評価する（FBSM は回さない。軽い）。途中に山があれば局所解が2つ、
%       単調なら平らな谷。
%   (2) PMP 残差の内訳: FBSM が表示する PMP 残差は
%           || A - argmin_{a∈箱} H(x, a, p) || / || A ||
%       （箱の上で H を最小化した制御との差。上下限に張り付いた成分は 0 になる）。
%       a1, a2 の argmin は 48 点の対数グリッドで探しているので、制御がグリッドの間にあると
%       0 まで下がらない。その「グリッドの床」と、成分ごとの内訳を表示する。
%   (3) 射影勾配による停留性: || a - Proj_箱(a - γ∇_a H(x,a,p)) || / || A ||、γ = 1/(2 w_ctrl)。上下限に張り付き、
%       勾配が外向きの成分は自動的に 0 になる。局所的な停留条件（KKT）の残差で、(2) の
%       「箱の上の大域的な argmin との差」より弱い条件。
%   使い方: diagnose_best_response            % (1)〜(3) だけ（軽い）
%           diagnose_best_response(true, 50)  % (4) も実行（重い）
%   (4) 任意: doMoreSweeps = true なら、推定1〜3 の制御からさらに nMore スイープ回す（重い）。
%       それらが推定4 のコストまで下りれば「収束が遅いだけ」、とどまれば「局所解が複数」。

if nargin < 1, doMoreSweeps = false; end
if nargin < 2, nMore = 50; end
if nargin < 3, gTest = 4; end      % 推定1 と比べる推定（4 = 制御なしの経路）

R = load('uniqueness_results.mat'); BR = R.BR; res = R.res; names = R.names;
c = mfg_cost_opts();
[~, N, nCtrl] = size(BR{1}.A);
opts = c; opts.dt = 1; opts.dtCtrl = 10; opts.T = nCtrl * opts.dtCtrl;
S = load('re_params.mat', 're'); re = S.re;
rng(1); x0 = max(c.scaleX .* (1 + 0.1 .* randn(6, N)), 0);   % test_equilibrium_uniqueness.m と同じ細胞
bRef = res{1}.bTraj;
evalJ = @(A) eval_cost(x0, bRef, re, opts, A);

%% (1) 線分上のコスト
A1 = BR{1}.A; Ag = BR{gTest}.A;
s = linspace(0, 1, 11);
Js = zeros(size(s));
for k = 1:numel(s)
    Js(k) = mean(evalJ((1 - s(k)) .* A1 + s(k) .* Ag));
end
fprintf('\n(1) 線分 (1-s)*A[%s] + s*A[%s] 上の平均コスト\n', names{1}, names{gTest});
fprintf('   s = %s\n   J = %s\n', mat2str(s, 2), mat2str(Js, 8));
[Jmax, kmax] = max(Js);
if kmax > 1 && kmax < numel(s) && Jmax > max(Js(1), Js(end))
    fprintf('   → 途中に山があります（s = %.1f で %.6g）。局所解が 2 つある可能性が高いです。\n', s(kmax), Jmax);
else
    fprintf('   → 途中に山はありません。平らな谷（または同じ谷）の上にあると考えられます。\n');
end

%% (2)(3) PMP 残差の内訳と射影勾配
for g = [1, gTest]
    A = BR{g}.A;
    [~, out] = fbsm_best_response(x0, bRef, re, setfield(opts, 'maxSweeps', 0), A); %#ok<SFLD>
    X = out.Xk(:, :, 1:nCtrl); P = out.P(:, :, 1:nCtrl);
    x = reshape(X, 6, []); p = reshape(P, 6, []); a = reshape(A, 6, []);
    b = kron(out.bk, ones(1, N));
    aStar = in_chunks(@(ii) optimal_control(x(:, ii), b(:, ii), p(:, ii), re, opts), size(x, 2), 2000);
    nrm = norm(a(:));
    fprintf('\n[%s]  PMP 残差 %.3g\n', names{g}, norm(aStar(:) - a(:)) / nrm);
    fprintf('   成分ごと ||a_i - a*_i|| / ||A||: %s\n', mat2str(sqrt(sum((aStar - a).^2, 2))' ./ nrm, 3));
    % グリッドの床: a1, a2 を最寄りのグリッド点に丸めたときの差（argmin はグリッド上の値しか返さない）
    snap = a;
    for i = 1:2
        gr = unique([c.aLow(i), c.aLow(i) + logspace(-2, log10(c.aHigh(i) - c.aLow(i)), c.nGridA - 1)]);
        [~, j] = min(abs(a(i, :) - gr(:)), [], 1);
        snap(i, :) = gr(j);
    end
    fprintf('   グリッドの床 ||a - (a1,a2 を最寄りのグリッド点に丸めた a)|| / ||A|| = %.3g\n', ...
        norm(snap(:) - a(:)) / nrm);
    % 射影勾配: r = a - Proj_箱( a - γ ∇_a H )（上下限に張り付いて外向きの勾配を持つ成分は 0）。
    % 歩幅 γ は単位に依存するので、H の制御コスト部分の曲率 2*w_ctrl の逆数にとる。
    % ゲイン a3..a6 では H は「1次 + w_ctrl*(a-aRef)^2」なので、この γ で r は (2) の残差と一致する。
    gam = 1 / (2 * c.w_ctrl);
    Ga  = in_chunks(@(ii) grad_H(x(:, ii), a(:, ii), b(:, ii), p(:, ii), re, opts), size(x, 2), 20000);
    aR  = repmat(min(max(c.aRef, c.aLow), c.aHigh), 1, size(a, 2));
    rPG = a - min(max(a - gam .* Ga, c.aLow), c.aHigh);
    GR  = in_chunks(@(ii) grad_H(x(:, ii), aR(:, ii), b(:, ii), p(:, ii), re, opts), size(x, 2), 20000);
    rR  = aR - min(max(aR - gam .* GR, c.aLow), c.aHigh);
    fprintf('   射影勾配の残差 ||a - Proj(a - γ∇H)|| / ||A||（γ = 1/(2 w_ctrl)）= %.3g（aRef では %.3g）\n', ...
        norm(rPG(:)) / nrm, norm(rR(:)) / nrm);
    fprintf('   成分ごと: %s\n', mat2str(sqrt(sum(rPG.^2, 2))' ./ nrm, 3));
    tol = 1e-6 .* (c.aHigh - c.aLow);
    atLo = a <= c.aLow + tol; atHi = a >= c.aHigh - tol;
    fprintf('   上下限に張り付いた割合: %s\n', mat2str(mean(atLo | atHi, 2)', 2));
end

%% (4) 任意: さらにスイープを回す
if doMoreSweeps
    brMore = opts; brMore.maxSweeps = nMore; brMore.minSweeps = nMore; brMore.tolRel = 0;
    fprintf('\n(4) さらに %d スイープ\n', nMore);
    for g = 1:numel(BR)
        [~, o] = fbsm_best_response(x0, bRef, re, brMore, BR{g}.A);
        fprintf('   %-14s 平均コスト %.8g  PMP残差 %.3g\n', names{g}, mean(o.J), o.hist(end).pmpRes);
    end
end
end

% =====================================================================
function Y = in_chunks(fun, n, chunk)
%   列が多い（細胞数 × 制御区間数）とメモリが足りなくなるので、列を chunk 個ずつに分けて計算する
    Y = [];
    for i0 = 1:chunk:n
        ii = i0:min(i0 + chunk - 1, n);
        y = fun(ii);
        if isempty(Y), Y = zeros(size(y, 1), n); end
        Y(:, ii) = y;
    end
end

function J = eval_cost(x0, bTraj, re, opts, A)
    o = opts; o.maxSweeps = 0;
    [~, out] = fbsm_best_response(x0, bTraj, re, o, A);
    J = out.J;
end

function G = grad_H(x, a, b, p, re, opts)
%   ∂H/∂a。中心差分、上下限では片側差分
    h = 1e-4 .* (opts.aHigh - opts.aLow);
    G = zeros(size(a));
    for i = 1:6
        ap = a; am = a;
        ap(i, :) = min(a(i, :) + h(i), opts.aHigh(i));
        am(i, :) = max(a(i, :) - h(i), opts.aLow(i));
        Hp = hamiltonian(x, ap, b, p, re, opts); Hm = hamiltonian(x, am, b, p, re, opts);
        G(i, :) = (Hp - Hm) ./ max(ap(i, :) - am(i, :), eps);
    end
    G(~isfinite(G)) = 0;
end

function H = hamiltonian(x, a, b, p, re, opts)
%   H = L(x,a) + p・f(x,a,b)。a に依存しない状態コストは省く（勾配には効かない）
    dxdt = liver_cell_drift_limited(x, a, b, re, max(opts.tauFast, opts.dt));
    coaExcess = max((x(4,:) - opts.targetCoA) ./ opts.targetCoA, 0);
    bonus = opts.w_coaPush .* coaExcess .* (a(5,:) ./ opts.aHigh(5) + a(6,:) ./ opts.aHigh(6));
    H = opts.w_ctrl .* sum((a - opts.aRef).^2, 1) - bonus + sum(p .* dxdt, 1);
end
