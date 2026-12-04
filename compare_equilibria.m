function compare_equilibria(files)
%COMPARE_EQUILIBRIA  3 つの方法で求めた MFG 均衡の血中経路 b*(t) を重ねて比べる。
%
%   compare_equilibria          % 既定のファイル名で探す
%   compare_equilibria(files)   % files: struct('name', {...}, 'prefix', {...}) で指定
%
%   比べる均衡（それぞれ最大番号の結果ファイルを使う）:
%     1. PINN・'actual'（閉ループ。方策に実際の血中 B^N(t) を渡す）  mfg_iter_XX.mat
%     2. PINN・'path'  （閉ループ。方策に固定経路 b(t) を渡す）      mfg_path_iter_XX.mat
%     3. FBSM          （開ループ。run_mfg_fbsm.m）                  fbsm_iter_XX.mat
%   見つからないものは飛ばす。
%
%   表示するもの:
%     ・血中 4 成分の均衡経路（最終反復の混合後の b(t)。fictitious play の平均）の重ね描き
%     ・均衡どうしの相対差  ||b_i - b_j||_F / ||b_j||_F（共通の時間グリッドに interp1）
%     ・各均衡の最終反復の不動点残差 ||Φ(b_k) - b_k|| / ||b_k||
%       （相対差が不動点残差と同じ程度なら「一致」と判断できる）
%     ・x05、coa（x08）の母集団平均と、制御 a1 の母集団平均（最終反復の FP の値）
%       差が大きいときに、どの時間帯・どの成分で差が出ているかを見るため
%     ・各結果の FP の状態モデル（'clip' / 'theory'）と方策に渡した血中（'actual' / 'path'）

if nargin < 1
    files = struct('name',   {'PINN・actual（閉ループ）', 'PINN・path（閉ループ・固定経路）', 'FBSM（開ループ）'}, ...
                   'prefix', {'mfg_iter_', 'mfg_path_iter_', 'fbsm_iter_'});
end

E = {};
for i = 1:numel(files)
    e = load_last(files(i).prefix);
    if isempty(e)
        fprintf('[%s] %sXX.mat が見つからないので飛ばします。\n', files(i).name, files(i).prefix);
        continue;
    end
    e.name = files(i).name;
    E{end+1} = e; %#ok<AGROW>
end
nE = numel(E);
if nE == 0
    error('比べる結果ファイルがありません。run_mfg_picard.m / run_mfg_fbsm.m を実行してください。');
end

% ---- 概要 ----
fprintf('\n%-34s %6s %12s %10s %10s  %s\n', '均衡', '反復', '不動点残差', 'GLU(T)', 'coa(T)', 'FP の設定');
for i = 1:nE
    e = E{i};
    fprintf('%-34s %6d %12.4g %10.1f %10.1f  stateModel=%s, policyBlood=%s\n', e.name, e.k, e.res, ...
        e.b.val(1, end), e.traj.xMean(4, end), e.stateModel, e.policyBlood);
end

% ---- 相対差（共通グリッド: 1 つ目の均衡の時刻） ----
tc = E{1}.b.t(:)';
Bc = zeros(4, numel(tc), nE);
for i = 1:nE
    Bc(:, :, i) = interp1(E{i}.b.t(:), E{i}.b.val', tc(:), 'linear', 'extrap')';
end
fprintf('\n相対差 ||b_i - b_j||_F / ||b_j||_F（行 i、列 j）\n');
D = zeros(nE);
for i = 1:nE
    for j = 1:nE
        D(i, j) = norm(Bc(:, :, i) - Bc(:, :, j), 'fro') / max(norm(Bc(:, :, j), 'fro'), 1e-12);
    end
end
for i = 1:nE
    fprintf('  %-34s %s\n', E{i}.name, sprintf('%10.3e', D(i, :)));
end
fprintf(['読み方: 相対差が不動点残差と同じ程度（＋モンテカルロ誤差 O(1/√N)）なら一致。\n', ...
         '大きくずれる場合は、a* が b に対して不連続（ほぼ bang-bang）なことが原因の候補。\n', ...
         '下の図の a1 で、どの時間帯に差が出ているかを確認する。\n']);

% ---- 図 1: 血中経路 ----
lbl = {'GLU', 'VLDL', 'FFA', 'GLR'};
sty = {'-', '--', ':', '-.'};
figure('Name', 'MFG 均衡の比較：血中経路 b*(t)');
for s = 1:4
    subplot(2, 2, s); hold on;
    for i = 1:nE
        plot(E{i}.b.t / 3600, E{i}.b.val(s, :), sty{mod(i-1, 4) + 1}, 'LineWidth', 1.4);
    end
    grid on; xlabel('time [hour]'); title(lbl{s});
    if s == 1, legend(cellfun(@(e) e.name, E, 'UniformOutput', false), 'Location', 'best'); end
end

% ---- 図 2: x05・coa・a1 の母集団平均（最終反復の FP） ----
figure('Name', 'MFG 均衡の比較：x05・coa・a1 の母集団平均（最終反復）');
ttl = {'x05（細胞平均）', 'coa = x08（細胞平均）', '制御 a1（細胞平均）'};
for s = 1:3
    subplot(3, 1, s); hold on;
    for i = 1:nE
        tr = E{i}.traj;
        if s == 1, y = tr.xMean(1, :); elseif s == 2, y = tr.xMean(4, :); else, y = tr.aMean(1, :); end
        plot(tr.t / 3600, y, sty{mod(i-1, 4) + 1}, 'LineWidth', 1.3);
    end
    grid on; xlabel('time [hour]'); title(ttl{s});
    if s == 1, legend(cellfun(@(e) e.name, E, 'UniformOutput', false), 'Location', 'best'); end
end
end

% =====================================================================
function e = load_last(prefix)
%   prefix で始まる結果ファイルのうち最大番号を読み、最終反復の不動点残差も計算する
    e = [];
    f = dir([prefix '*.mat']);
    if isempty(f), return; end
    nums = nan(numel(f), 1);
    for i = 1:numel(f)
        tok = regexp(f(i).name, ['^' prefix '(\d+)\.mat$'], 'tokens');
        if ~isempty(tok), nums(i) = str2double(tok{1}{1}); end
    end
    nums = sort(nums(~isnan(nums)));
    if isempty(nums), return; end
    k = nums(end);
    S = load(sprintf('%s%02d.mat', prefix, k), 'bTraj', 'traj', 'fpInfo');
    e.k = k; e.b = S.bTraj; e.traj = S.traj;
    % 不動点残差: この反復の入力 b_k（1 つ前のファイルの混合後の b）と FP の出力 Φ(b_k)
    e.res = NaN;
    if numel(nums) >= 2 && nums(end-1) == k - 1
        P = load(sprintf('%s%02d.mat', prefix, k - 1), 'bTraj');
        bOld = interp1(P.bTraj.t(:), P.bTraj.val', S.traj.t(:), 'linear', 'extrap')';
        e.res = norm(S.traj.b - bOld, 'fro') / max(norm(bOld, 'fro'), 1e-8);
    end
    e.stateModel = 'clip'; e.policyBlood = 'actual';    % 記録がない古い結果は従来の設定
    if isfield(S, 'fpInfo') && isstruct(S.fpInfo) && isfield(S.fpInfo, 'opts')
        o = S.fpInfo.opts;
        if isfield(o, 'stateModel'),  e.stateModel  = o.stateModel;  end
        if isfield(o, 'policyBlood'), e.policyBlood = o.policyBlood; end
    end
    if strncmp(prefix, 'fbsm', 4), e.policyBlood = '—（開ループ。制御は b を見ない）'; end
    if ~isfield(e.traj, 'aMean'), e.traj.aMean = nan(6, numel(e.traj.t)); end
end
