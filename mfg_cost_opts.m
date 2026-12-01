function opts = mfg_cost_opts()
%MFG_COST_OPTS  個体コスト・制御範囲・モデル設定（★ここが唯一の設定場所★）。
%
%   PINN 版（hjb_liver_pinn.m）、FBSM 版（run_mfg_fbsm.m）、FP（fp_liver_particles.m）は
%   すべてここから値を読む。コストの重み（w_x05, w_coa など）や目標、制御の上限を
%   変えるときは、このファイルだけを編集すること。
%   変えたあとは、古い結果ファイル（mfg_iter_*.mat / fbsm_iter_*.mat）を退避してから
%   run_mfg_picard / run_mfg_fbsm を実行し直す（グラフ用スクリプトは保存済みの結果を
%   表示するだけなので、実行し直さないと変わらない）。

    opts = struct( ...
        'T',          24*3600, ...
        'scaleX',     [5000;200000;1000;1000;1000;1000], ...
        'aLow',       zeros(6,1), ...
        'aHigh',      [100;100;10;10;10;10], ...  % DDPG の行動範囲と同じ
        'aRef',       [10;0;0;0;0;0], ...          % 制御コストの基準。a1=Ka(=10) で act_Ins=act_Gca=0.5（中立）
        'targetX05',  5000 * (5/1.5), ...
        'targetCoA',  1000, ...
        'w_coa',      3.0 * (5/1.5), ...           % coa のずれの重み
        'w_x05',      9.0 * (5/1.5), ...           % 肝臓内グルコース x05 のずれの重み
        'w_coaPush',  0, ...                       % coa過剰時の排出ボーナス（DDPGに無いので0）
        'w_ctrl',     1e-4, ...
        'tauFast',    1, ...                       % 速い反応 r13 の頭打ちの時定数[秒]
        'nGridA',     48, ...                      % argmin H で a1, a2 を探すグリッド点数
        'stateModel', 'clip');                     % FP の状態モデル: 'clip'（従来）/ 'theory'（理論メモ 9.4 と同じ定義）                         % argmin H で a1, a2 を探すグリッド点数
end
