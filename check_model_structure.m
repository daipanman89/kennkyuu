%CHECK_MODEL_STRUCTURE  理論（Djete の枠組みへの当てはめ）で使うモデルの性質を、数値で確かめる。
%
%   理論メモの「拡張モデル」で使う 4 つの性質を確認する。学習は不要で、すぐ終わる。
%     (1) 分離性：血中 b は細胞の式に線形・加法的に入る
%            f(x,a,b) = f1(x,a) + B*b,   h(x,a,b) = h1(x,a) - C*b   （B, C は定数行列）
%     (2) 重みつき総量の保存：total_mass.m の M は r17 と r46 の分だけしか減らない
%     (3) 状態の有界性：血中が有界なら、1 細胞の重みつき総量 w'x は
%            w'x(t) <= w'x(0) + t * (VoB/VoL) * sup_s (w_in' * B0 * b(s))
%         で抑えられる（流入は血中からだけなので）
%     (4) 状態の拡張：各細胞に累積フラックス y_i（dy = h1(x,a) dt）を加えると、血中は
%            d(b - ybar)/dt = -C*b + k(b),   ybar = mean_i y_i
%         だけで再現できる（血中は「状態の分布の履歴」だけで決まる）
%   いずれも liver_cell_drift_limited.m（FP・FBSM と同じダイナミクス）で確かめる。

clearvars; clc;
%% 設定（重い場合は Thours や N を小さくする）
Thours = 24;     % シミュレーション時間[時間]
N      = 100;    % 細胞数
R = load('re_params.mat', 're'); re = R.re;
c = mfg_cost_opts();
VoB = 5; VoL = 1.5; c3 = 3;
tau = max(c.tauFast, 1);
r45fun = @(x02) re(45) .* x02 ./ (re(46) + x02);
r46fun = @(x01) re(9)  .* x01 ./ (re(10) + x01);
kfun = @(b) [-r46fun(b(1)); -r45fun(b(2)); c3*r45fun(b(2)); r45fun(b(2))];   % 血中だけの反応 k(b)
rng(0);

%% ---- (1) 分離性 ----
nS = 200;
X = c.scaleX .* (0.2 + 1.8 .* rand(6, nS));
A = c.aLow + (c.aHigh - c.aLow) .* rand(6, nS);
Bv = [6000; 2000; 1000; 100] .* (0.2 + 1.8 .* rand(4, nS));
[f, h] = liver_cell_drift_limited(X, A, Bv, re, tau);
[f0, h0] = liver_cell_drift_limited(X, A, zeros(4, nS), re, tau);
Bmat = (f - f0) / Bv;       % 最小二乗で f - f0 = Bmat * b
Cmat = -(h - h0) / Bv;
resB = norm(f - f0 - Bmat * Bv, 'fro') / norm(f - f0, 'fro');
resC = norm(h - h0 + Cmat * Bv, 'fro') / norm(h - h0, 'fro');
fprintf('(1) 分離性: f(x,a,b)-f(x,a,0) = B*b の相対残差 %.2e,  h の相対残差 %.2e\n', resB, resC);
fprintf('    B（細胞内の式への血中の入り方, 6×4）:\n'); disp(Bmat);
fprintf('    C（血中フラックスの血中自身への依存, 4×4）:\n'); disp(Cmat);
% 制御 a や状態 x を変えても B*b が変わらないこと（残差が丸め誤差程度なら、線形・加法的）

%% ---- (2)-(4) 集団のシミュレーション（ノイズなし・ありの両方） ----
T = Thours*3600; dt = 1; nSteps = T/dt; dtCtrl = 10;
x0 = max(c.scaleX .* (1 + 0.1 .* randn(6, N)), 0);
b0 = [6000; 2000; 1000; 100];
% 制御: 10秒ごとに範囲内の一様乱数（どんな制御でも性質が成り立つことを見るため）
for withNoise = [false, true]
    rng(1);
    sigma = withNoise * (0.05 / sqrt(T)) .* c.scaleX;
    x = x0; b = b0; ybar = zeros(4, 1); cRec = b0 - ybar;   % 再構成用: c = b - ybar
    wx = [1;1;1;1;8;25];
    M = zeros(1, nSteps/dtCtrl + 1); sinkInt = 0; kk = 1; clipAdd = 0;   % clipAdd: 切り詰めで足した物質
    [M(1), ~] = total_mass(x, b, [], re);
    maxRecErr = 0; maxCell = max(wx' * x); maxB = 0;
    inflowInt = 0; maxExcess = -Inf;   % (3) 用: 血中からの流入の累積  ∫ w'*B*b dt
    for s = 1:nSteps
        if mod(s-1, dtCtrl) == 0
            a = c.aLow + (c.aHigh - c.aLow) .* rand(6, N);
        end
        [dxdt, hb] = liver_cell_drift_limited(x, a, repmat(b, 1, N), re, tau);
        [~, sink] = total_mass(x, b, a, re);
        h1 = hb + Cmat * b;                        % h1(x,a) = h(x,a,b) + C*b（b を含まない部分）
        xPre = x + dxdt .* dt + sigma .* sqrt(dt) .* randn(6, N);
        bPre = b + (mean(hb, 2) + kfun(b)) .* dt;                 % 直接計算（FP と同じ）
        clipAdd = clipAdd + VoL * mean(wx' * max(-xPre, 0)) + VoB * ([1;25;8;1]' * max(-bPre, 0));
        x = max(xPre, 0); b = max(bPre, 0);
        % (4) 拡張状態による再構成: 血中を「ybar（細胞の累積フラックスの平均）」と
        %     c = b - ybar に分け、c は c と ybar だけの ODE で進める（細胞の個々の値は使わない）
        bRec = cRec + ybar;                                       % 今の時刻の再構成値
        cRec = cRec + (-Cmat * bRec + kfun(bRec)) .* dt;
        ybar = ybar + mean(h1, 2) .* dt;
        bNew = max(cRec + ybar, 0); cRec = bNew - ybar;           % 直接計算と同じく非負に切り詰め
        maxRecErr = max(maxRecErr, norm(bNew - b) / norm(b));
        sinkInt = sinkInt + sink * dt;
        inflowInt = inflowInt + max(wx' * Bmat * b, 0) * dt;
        maxExcess = max(maxExcess, max(wx' * x - (wx' * x0 + inflowInt)));
        maxCell = max(maxCell, max(wx' * x)); maxB = max(maxB, max(b));
        if mod(s, dtCtrl) == 0
            kk = kk + 1; M(kk) = total_mass(x, b, [], re);
        end
    end
    tag = {'ノイズなし', 'ノイズあり'};
    fprintf('\n[%s]\n', tag{withNoise + 1});
    fprintf('(2) 総量 M: %.6g -> %.6g,  増加した区間の割合 %.1f %%,  M(T) + ∫sink - M(0) = %.3g（相対 %.2e）\n', ...
        M(1), M(end), 100 * mean(diff(M) > 1e-9 * M(1)), M(end) + sinkInt - M(1), (M(end) + sinkInt - M(1)) / M(1));
    fprintf('    うち切り詰め（max(・,0)）で足した物質 %.3g（M(0) の %.3f %%）。残りはノイズと Euler 法の誤差\n', ...
        clipAdd, 100 * clipAdd / M(1));
    fprintf('(3) 1 細胞の重みつき総量 w''x の最大値 %.4g（初期の最大 %.4g）,  血中の最大値 %.4g\n', ...
        maxCell, max(wx' * x0), maxB);
    fprintf('    上界 w''x_i(0) + ∫w''B b dt からのはみ出しの最大 %.3g（<= 0 なら上界が成り立つ）\n', maxExcess);
    fprintf('(4) 拡張状態から再構成した b と、直接計算した b の最大相対誤差 %.2e\n', maxRecErr);
end
fprintf(['\n読み方: (1) の残差が丸め誤差程度なら f, h は b について線形・加法的。(2) ノイズなしで\n', ...
         '「M(T)+∫sink-M(0)」が 0 に近ければ総量の収支が合っている（ノイズありでは、ノイズと\n', ...
         '非負への切り詰めの分だけずれる）。(4) の誤差が丸め誤差程度なら、血中は拡張状態の平均だけで決まる。\n']);
