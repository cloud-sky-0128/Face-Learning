function study = runFPipeline(matPath, manifestPath, outputFolder, options)
%RUNFPIPELINE F's complete LDA + MLP pipeline for issue #57.
% A0: original training/validation. A2: training originals + their flips,
% validation originals (the experiment on slide 39). B3: original training,
% flipped validation, reported separately as a robustness experiment.
% The fixed settings are those implemented by fitLDA and fitMLP.
arguments
    matPath (1,1) string
    manifestPath (1,1) string
    outputFolder (1,1) string
    options.WriteROCPlot (1,1) logical = true
    options.GitCommit (1,1) string = ""
end
[parent,~,~] = fileparts(outputFolder);
if strlength(parent) == 0, parent = string(pwd); end
if ~isfolder(parent) || isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:F:OutputFolder', 'Choose a new folder in an existing private location.');
end
checkPrivateFolder(char(parent),fileparts(fileparts(mfilename('fullpath'))));
mkdir(outputFolder);
conditions = ["A0_normal","none","original"; ...
    "A2_flip","flip","original"; "B3_flip","none","flip"];
rows = cell(3,1);
for c = 1:3
    id = conditions(c,1);
    result = pipelineTemplate(matPath,manifestPath,fullfile(outputFolder,id), ...
        'Method',"LDA + MLP",'FitReducer',@fitLDA,'TransformReducer',@transformLDA, ...
        'FitClassifier',@fitMLP,'PredictClassifier',@predictMLP, ...
        'ParameterCount',@countNetworkParameters, ...
        'TrainingAugmentation',conditions(c,2),'ValidationVariant',conditions(c,3), ...
        'WriteROCPlot',options.WriteROCPlot,'GitCommit',options.GitCommit);
    s = result.summaryMetrics;
    s = addvars(s,id,conditions(c,2),conditions(c,3), ...
        max(result.foldMetrics.nTrain),'Before',1,'NewVariableNames', ...
        {'condition','trainingAugmentation','validationVariant','nTrainPerFold'});
    rows{c} = s;
end
study = vertcat(rows{:});
writetable(study,fullfile(outputFolder,'f_pipeline_summary.csv'));
if options.WriteROCPlot
    plotFPipelineSummary(fullfile(outputFolder,'f_pipeline_summary.csv'), ...
        fullfile(outputFolder,'f_lda_mlp_flip.png'));
end
% A reference cross-check, not a declaration that these are the new results.
repoRoot = fileparts(fileparts(mfilename('fullpath')));
reference = fullfile(repoRoot,'docs','augmentation','augmentation_study_gain0812_20261207.csv');
if isfile(reference)
    r = readtable(reference,'TextType','string');
    r = r(r.method == "LDA + MLP" & ismember(r.condition,study.condition),:);
    [found,index] = ismember(study.condition,r.condition);
    if ~all(found), error('FaceLab:F:ReferenceConditions','Missing reference conditions.'); end
    comparison = table(study.condition,study.accuracyMean,r.accuracyMean(index), ...
        study.accuracyMean-r.accuracyMean(index),study.AUCMean,r.AUCMean(index), ...
        study.AUCMean-r.AUCMean(index),'VariableNames',{'condition','actualAccuracy', ...
        'referenceAccuracy','accuracyDifference','actualAUC','referenceAUC','AUCDifference'});
    writetable(comparison,fullfile(outputFolder,'reference_20261207_comparison.csv'));
    disp(comparison);
end
disp(study(:,{'condition','nTrainPerFold','accuracyMean','accuracySD','AUCMean','AUCSD'}));
end

function count = countNetworkParameters(model)
count = sum(cellfun(@numel,model.LayerWeights)) + sum(cellfun(@numel,model.LayerBiases));
end
