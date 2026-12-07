%MAKE_FIG_RESULT  概要（gaiyou_mfg.tex）の図1「均衡における (a) 血中グルコースと (b) アセチルCoA」を作る。
%
%   run_mfg_fbsm.m の結果（fbsm_iter_XX.mat）がある MATLAB のフォルダで実行する。
%   fictitious play で答えとして出す「後半の反復の Φ(b_k) の平均」（plot_picard_convergence.m の
%   「後半の平均」の図と同じもの）を描き、fig_glu.png（血中グルコース）と fig_coa.png（アセチルCoA）の 2 枚に保存する。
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

% 図は (a) 血中グルコース と (b) アセチルCoA の 2 枚に分けて保存する（概要では縦に並べる）。
% (a)(b) の見出しは tex 側で付けるので、画像にはタイトルを入れない。
figs = gobjects(1, 2);
figs(1) = figure('Units', 'centimeters', 'Position', [2 2 8.5 3.8], 'Color', 'w');
plot(th, glu, 'LineWidth', 1.5); hold on; yline(5000, 'k--', '目標');
grid on; xlabel('時間 [h]'); ylabel('血中グルコース [nM]');
xlim([0 24]); ylim([2500 6200]); set(gca, 'FontSize', 9);
figs(2) = figure('Units', 'centimeters', 'Position', [12 2 8.5 3.8], 'Color', 'w');
plot(th, coa, 'LineWidth', 1.5); hold on; yline(c.targetCoA, 'k--', '目標');
grid on; xlabel('時間 [h]'); ylabel('アセチルCoA [nM]');
xlim([0 24]); set(gca, 'FontSize', 9);
fprintf('反復 %d〜%d の平均：GLU %.0f → %.0f、coa %.0f〜%.0f（1時間以降）\n', half(1), half(end), ...
    glu(find(th >= 0.1, 1)), glu(end), min(coa(th >= 1)), max(coa(th >= 1)));

outDir = fileparts(mfilename('fullpath'));
names = {'fig_glu.png', 'fig_coa.png'};
for i = 1:2
    if exist('exportgraphics', 'file')
        exportgraphics(figs(i), fullfile(outDir, names{i}), 'Resolution', 300);
    else
        print(figs(i), fullfile(outDir, names{i}), '-dpng', '-r300');
    end
    fprintf('保存しました: %s\n', fullfile(outDir, names{i}));
end
