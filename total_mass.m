function [M, sinkRate, w] = total_mass(x, b, a, re)
%TOTAL_MASS  肝臓（細胞の集団）と血中をあわせた「重みつき総量」と、その減少速度。
%
%   [M, sinkRate, w] = total_mass(x, b, a, re)
%
%   モデルの各反応の量論から、次の重み（グルコース1分子を1とする換算）をとると、
%   細胞内の反応・細胞と血中の交換・血中の反応 r45 はすべて重みつき総量を保存する。
%       細胞内 [x05 x06 x07 x08 x09 x10] : [1 1 1 1 8 25]
%       血中   [GLU VLDL FFA GLR]        : [1 25 8 1]
%   （r15: x09 1 -> x08 c1=8、r16: x08 1 -> x09 c2=1/8、
%     r13: x07 1 + x09 c3=3 -> x10 1、r45: VLDL 1 -> FFA 3 + GLR 1 から決まる）
%   総量は
%       M = VoB * w_b' * b + VoL * mean_i( w_x' * x_i )
%   で、これを減らすのは r17（coa の排出）と r46（血中グルコースの消費）だけ:
%       dM/dt = -( VoL * mean_i r17_i + VoB * r46 ) <= 0
%
%   入力
%     x  : 6×N  細胞内状態,  b : 4×1  血中状態,  a : 6×N 制御,  re : 反応速度パラメータ
%   出力
%     M        : 重みつき総量
%     sinkRate : VoL*mean(r17) + VoB*r46（総量が減る速さ。>= 0）
%     w        : struct('x', w_x, 'b', w_b)

    VoB = 5; VoL = 1.5;
    w_x = [1; 1; 1; 1; 8; 25];
    w_b = [1; 25; 8; 1];
    M = VoB * (w_b' * b) + VoL * mean(w_x' * x, 2);

    sinkRate = NaN;
    if nargin >= 4 && ~isempty(a)
        [~, ~, rr] = liver_cell_drift(x, a, b, re);
        r46 = re(9) * b(1) / (re(10) + b(1));          % fp_liver_particles.m の r46 と同じ
        sinkRate = VoL * mean(rr.r17, 2) + VoB * r46;
    end
    w = struct('x', w_x, 'b', w_b);
end
