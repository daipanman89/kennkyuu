function [xHi, bHi] = state_box(x0, b0, T)
%STATE_BOX  理論で使う「切り詰めの箱」K = [0, xHi] × [0, bHi] を、ノイズなしの系の
%           上界（理論メモ 9.3 の補題2・3）から決める。
%
%   [xHi, bHi] = state_box(x0, b0, T)
%     x0 : 6×N 細胞の初期状態,  b0 : 4×1 血中の初期値,  T : ホライズン[秒]
%
%   理論ではドリフトを「状態を箱に射影してから評価した値」 f(P_K(x), a, P_K(b)) で定義する
%   （箱の外ではドリフトが有界・リプシッツになり、Djete の仮定 2.1 (ii)(iii) を満たす）。
%   ノイズなしの系は箱から出ないので、箱の中では元の速度式と一致する。
%     血中:  0 <= b_j <= M(0) / (VoB * w_b(j))                         （補題2）
%     細胞:  w_x' x_i(t) <= max_i w_x' x_i(0) + T * (w_x' B) * bHi      （補題3）
%            → x_j <= その値 / w_x(j)
%   どちらも粗い上界なので、余裕として 2 倍する。
    VoB = 5;
    [M0, ~, w] = total_mass(x0, b0);
    bHi = 2 * M0 ./ (VoB .* w.b);
    B = zeros(6, 4); B(1,1) = 1/3; B(3,4) = 1/3; B(5,3) = 1/3;   % check_model_structure.m で同定した値
    cellMax = max(w.x' * x0) + T * (w.x' * B) * bHi;
    xHi = 2 * cellMax ./ w.x;
end
