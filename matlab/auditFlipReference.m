function audit = auditFlipReference(outputFolder)
%AUDITFLIPREFERENCE Check slide 39 against the published 12/07 CSVs.
% This reads existing aggregate results, NOT a rerun of the private images.
% LLR in diagnoseAugmentation is log p(z|man) - log p(z|woman).
arguments
    outputFolder (1,1) string
end
root = fileparts(fileparts(mfilename('fullpath')));
source = fullfile(root,'docs','augmentation','diagnosis');
llr = readtable(fullfile(source,'llrMean.csv'),'TextType','string');
models = readtable(fullfile(source,'modelsMean.csv'),'TextType','string');
study = readtable(fullfile(root,'docs','augmentation', ...
    'augmentation_study_gain0812_20261207.csv'),'TextType','string');
a = llr(llr.trainingSet == "A0",:); f = llr(llr.trainingSet == "flip",:);
formal = models(models.trainingSet == "flip" & models.model == "PCA+Bayes formal",:);
fixed = models(models.trainingSet == "flip" & startsWith(models.model,"PCA+Bayes k="),:);
lda = study(study.condition == "A2_flip" & study.method == "LDA + MLP",:);
assert(height(a) == 1 && height(f) == 1 && height(formal) == 1 && height(lda) == 1);
metric = ["PCA dimensions A0";"PCA dimensions A2";"Tail variance ratio"; ...
    "Leading absolute LLR";"Tail absolute LLR";"Tail / leading LLR"; ...
    "Share tail favours man";"Share predicted man";"Fixed-q minimum AUC"; ...
    "Fixed-q maximum AUC";"Fixed-q minimum accuracy";"Fixed-q maximum accuracy"; ...
    "LDA + MLP A2 AUC"];
actual = [a.mean_q;f.mean_q;f.mean_varRatioDims160up;f.mean_llrFromDims1to50; ...
    f.mean_llrFromDims51up;f.mean_llrFromDims51up/f.mean_llrFromDims1to50; ...
    f.mean_shareTailFavoursMan;formal.mean_sharePredictedMan;min(fixed.mean_AUC); ...
    max(fixed.mean_AUC);min(fixed.mean_accuracy);max(fixed.mean_accuracy);lda.AUCMean];
slideValue = [159;319;2.37;9.3;115.6;12;1;1;0.93;0.94;0.815;0.855;0.981];
tolerance = [0;0;.005;.05;.05;.5;0;0;.005;.005;.0005;.0005;.0005];
matchesDisplayedPrecision = abs(actual-slideValue) <= tolerance+1e-12;
audit = table(metric,actual,slideValue,tolerance,matchesDisplayedPrecision);
if ~isfolder(outputFolder), mkdir(outputFolder); end
writetable(audit,fullfile(outputFolder,'slide39_reference_audit.csv'));
fig = figure('Visible','off','Color','white','Position',[100,100,1100,430]);
closeFigure = onCleanup(@() close(fig));
if exist('theme','file'), theme(fig,'light'); end
layout = tiledlayout(fig,1,2,'TileSpacing','compact');
ax = nexttile(layout); bar(ax,[f.mean_llrFromDims1to50,f.mean_llrFromDims51up]);
set(ax,'XTick',1:2,'XTickLabel',{'PC 1-50','PC 51-319'}); grid(ax,'on');
ylabel(ax,'Mean absolute summed LLR'); title(ax,'Training + flip: tail / lead = '+string(round(actual(6),2)));
ax = nexttile(layout);
base = study(study.condition == "A0_normal",:); flip = study(study.condition == "A2_flip",:);
[found,index] = ismember(base.method,flip.method); assert(all(found));
bar(ax,[base.AUCMean,flip.AUCMean(index)]); ylim(ax,[0,1.05]); grid(ax,'on');
set(ax,'XTick',1:height(base),'XTickLabel',cellstr(base.method)); xtickangle(ax,15);
ylabel(ax,'Mean five-fold AUC'); legend(ax,{'A0 original','A2 training + flip'},'Location','southoutside');
title(ax,'All methods: same published 12/07 package');
title(layout,'Published reference results | not a new execution by F');
exportgraphics(fig,fullfile(outputFolder,'slide39_reference_flip.png'),'Resolution',180);
disp(audit);
if ~all(matchesDisplayedPrecision)
    warning('FaceLab:F:Slide39Mismatch','One or more slide-39 values need review.');
end
end
