function plotFPipelineSummary(summaryCSV, outputPNG)
%PLOTFPIPELINESUMMARY Redraw aggregate results without refitting any model.
study = readtable(summaryCSV,'TextType','string');
conditions = ["A0_normal";"A2_flip";"B3_flip"];
[found,index] = ismember(conditions,study.condition);
assert(all(found) && height(study) == 3,'Expected the A0, A2 and B3 summaries.');
study = study(index,:);
fig = figure('Visible','off','Color','white','Position',[100,100,1100,470]);
closeFigure = onCleanup(@() close(fig));
if exist('theme','file'), theme(fig,'light'); end
layout = tiledlayout(fig,1,2,'TileSpacing','compact');
labels = {'A0 original','A2 train + flip','B3 valid. flip'};
for panel = 1:2
    ax = nexttile(layout); hold(ax,'on');
    if panel == 1
        values = 100*study.accuracyMean; deviations = 100*study.accuracySD;
        upper = 108; caption = 'Accuracy (%)'; numberFormat = '%.1f%%';
    else
        values = study.AUCMean; deviations = study.AUCSD;
        upper = 1.08; caption = 'AUC (positive class: woman)'; numberFormat = '%.4f';
    end
    bar(ax,1:3,values);
    errorbar(ax,1:3,values,deviations,'.k','LineWidth',1.2);
    for k = 1:3
        text(ax,k,values(k)+deviations(k)+0.015*upper,sprintf(numberFormat,values(k)), ...
            'HorizontalAlignment','center','FontSize',11);
    end
    set(ax,'XTick',1:3,'XTickLabel',labels,'FontSize',11);
    xtickangle(ax,15); xlim(ax,[0.4,3.6]); ylim(ax,[0,upper]); grid(ax,'on');
    ylabel(ax,caption); title(ax,'Five-fold mean +/- sample SD');
end
title(layout,'F | LDA + MLP: original, training augmentation, and validation flip');
exportgraphics(fig,outputPNG,'Resolution',180);
end
