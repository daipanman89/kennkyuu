%MAKE_FIG_RESULT  概要（gaiyou_mfg.tex）の図1「均衡における (a) 血中グルコースと (b) アセチルCoA」を作る。
%
%   run_mfg_fbsm.m の結果（fbsm_iter_XX.mat）がある MATLAB のフォルダで実行する。
%   fictitious play で答えとして出す「後半の反復の Φ(b_k) の平均」（plot_picard_convergence.m の
%   「後半の平均」の図と同じもの）を描き、fig_result.png に保存する。
%   保存先はこのスクリプトと同じ summary_1page フォルダ（gaiyou_mfg.tex と同じ場所）。

prefix = 'fbsm_iter_';
f = dir([prefix '*.mat']);
if isempty(f), error('fbsm_iter_XX.mat が見つかりません。結果のあるフォルダで実行してください。'); end
nums = sort(cellfun(@(s) str2double(regexprep(s, ['^' prefix '(\d+)\.mat$'], '$1')), {f.name}));
nums = nums(~isnan(nums));
half = nums(max(1, floor(numel(nums) / 2) + 1):end);

glu = []; coa = [];
for k = half
    S = load(sprintf('%s%02d.mat', prefix, k), 'traj');
    if isempty(glu), th = S.traj.t(:)' / 3600; glu = zeros(size(th)); coa = zeros(size(th)); end
    glu = glu + interp1(S.traj.t(:) / 3600, S.traj.b(1, :), th, 'linear', 'extrap');
    coa = coa + interp1(S.traj.t(:) / 3600, S.traj.xMean(4, :), th, 'linear', 'extrap');
end
glu = glu / numel(half); coa = coa / numel(half);
c = mfg_cost_opts();

fig = figure('Units', 'centimeters', 'Position', [2 2 16 5.5], 'Color', 'w');
subplot(1, 2, 1);
plot(th, glu, 'LineWidth', 1.5); hold on; yline(5000, 'k--', '目標');
grid on; xlabel('時間 [h]'); ylabel('血中グルコース [nM]'); title('(a) 血中グルコース');
xlim([0 24]); ylim([2500 6200]);
subplot(1, 2, 2);
plot(th, coa, 'LineWidth', 1.5); hold on; yline(c.targetCoA, 'k--', '目標');
grid on; xlabel('時間 [h]'); ylabel('アセチルCoA（細胞平均） [nM]'); title('(b) アセチルCoA');
xlim([0 24]);
fprintf('反復 %d〜%d の平均：GLU %.0f → %.0f、coa %.0f〜%.0f（1時間以降）\n', half(1), half(end), ...
    glu(find(th >= 0.1, 1)), glu(end), min(coa(th >= 1)), max(coa(th >= 1)));

outDir = fileparts(mfilename('fullpath'));
if exist('exportgraphics', 'file')
    exportgraphics(fig, fullfile(outDir, 'fig_result.png'), 'Resolution', 300);
else
    print(fig, fullfile(outDir, 'fig_result.png'), '-dpng', '-r300');
end
fprintf('保存しました: %s\n', fullfile(outDir, 'fig_result.png'));
