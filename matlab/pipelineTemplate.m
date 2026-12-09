function results = pipelineTemplate(matPath, manifestPath, outputFolder, options)
%PIPELINETEMPLATE Shared five-fold scaffold; members fill in four TODO hooks.
% TODO: supply Method, FitReducer, TransformReducer, FitClassifier and
% PredictClassifier. All fit hooks receive ONLY the current training fold.
% PredictClassifier returns [labels, scores, classNames], as in predictMLP.
% Example of a completed pipeline: runFPipeline (LDA + MLP).
% Outputs with sample IDs/scores stay private; summary_metrics.csv is aggregate.
arguments
    matPath (1,1) string
    manifestPath (1,1) string
    outputFolder (1,1) string
    options.Method (1,1) string = "TODO"
    options.FitReducer = []            % TODO: @(Xtrain,ytrain) reducerModel
    options.TransformReducer = []      % TODO: @(model,X) reducedFeatures
    options.FitClassifier = []         % TODO: @(Ztrain,ytrain) classifierModel
    options.PredictClassifier = []     % TODO: [labels,scores,names] = f(model,Z)
    options.ParameterCount = @(model) NaN
    options.TrainingAugmentation (1,1) string {mustBeMember(options.TrainingAugmentation,["none","flip"])} = "none"
    options.ValidationVariant (1,1) string {mustBeMember(options.ValidationVariant,["original","flip"])} = "original"
    options.FeatureCount (1,1) double {mustBeInteger,mustBePositive} = 1024
    options.WriteROCPlot (1,1) logical = true
    options.GitCommit (1,1) string = ""
end
hooks = {options.FitReducer, options.TransformReducer, ...
    options.FitClassifier, options.PredictClassifier, options.ParameterCount};
if options.Method == "TODO" || ~all(cellfun(@(f) isa(f,'function_handle'), hooks))
    error('FaceLab:Pipeline:TODO', 'Fill in Method and all four TODO function handles.');
end
[parent,~,~] = fileparts(outputFolder);
if strlength(parent) == 0, parent = string(pwd); end
if ~isfolder(parent) || isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Pipeline:OutputFolder', 'Choose a new folder under an existing private parent.');
end
repoRoot = fileparts(fileparts(mfilename('fullpath')));
checkPrivateFolder(char(parent), repoRoot);
config = struct('method', options.Method, 'matlabRelease', version('-release'), ...
    'matlabVersion', version, 'platform', computer, 'toolboxes', ver, ...
    'foldSeed', 2026, 'positiveClass', 'woman', 'trainingAugmentation', ...
    options.TrainingAugmentation, 'validationVariant', options.ValidationVariant, ...
    'trainDataSha256', sha256File(matPath), 'foldManifestSha256', sha256File(manifestPath), ...
    'templateSha256', sha256File(mfilename('fullpath') + ".m"));
config.adapterNames = cellfun(@func2str, hooks(1:4), 'UniformOutput', false);
config.adapterSha256 = cell(1,4);
for h = 1:4
    source = functions(hooks{h});
    if ~isempty(source.file), config.adapterSha256{h} = sha256File(source.file); end
end
config.gitCommit = options.GitCommit;
if strlength(config.gitCommit) > 0 && isempty(regexp(config.gitCommit,'^[0-9a-fA-F]{7,40}$','once'))
    error('FaceLab:Pipeline:InvalidGitCommit','GitCommit must be a Git revision hash.');
end
if strlength(config.gitCommit) == 0
    [gitStatus, revision] = system(sprintf('git -C "%s" rev-parse HEAD', repoRoot));
    if gitStatus == 0, config.gitCommit = string(strtrim(revision)); end
end
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
foldRows = cell(5,1); predictionRows = cell(5,1); rocRows = cell(5,1);
classes = ["man"; "woman"];
for fold = 1:5
    [tr, va] = loadFoldData(matPath, manifestPath, fold, options.FeatureCount);
    if options.TrainingAugmentation == "flip"
        tr.X = [tr.X; flipBlockFeatures(tr.X)];
        tr.y = [tr.y(:); tr.y(:)];
    end
    if options.ValidationVariant == "flip", va.X = flipBlockFeatures(va.X); end
    t = tic; reducer = options.FitReducer(tr.X, tr.y(:)); reducerSeconds = toc(t);
    t = tic; Ztr = options.TransformReducer(reducer, tr.X); transformTrain = toc(t);
    t = tic; Zva = options.TransformReducer(reducer, va.X); transformValid = toc(t);
    if size(Ztr,1) ~= numel(tr.y) || size(Zva,1) ~= numel(va.y) ...
            || size(Ztr,2) < 1 || size(Ztr,2) ~= size(Zva,2) ...
            || any(~isfinite(Ztr),'all') || any(~isfinite(Zva),'all')
        error('FaceLab:Pipeline:InvalidFeatures', 'Reducer returned invalid feature matrices.');
    end
    rng(2026, 'twister');
    t = tic; classifier = options.FitClassifier(Ztr, tr.y(:)); fitSeconds = toc(t);
    t = tic; [labels,scores,names] = options.PredictClassifier(classifier, Zva); predictSeconds = toc(t);
    names = string(names(:)); labels = string(labels(:)); truth = string(va.y(:));
    n = numel(truth);
    if ~isequal(sort(names),classes) || ~isequal(size(scores),[n,2]) ...
            || ~isreal(scores) || any(~isfinite(scores),'all') ...
            || numel(labels) ~= n || any(~ismember(labels,classes))
        error('FaceLab:Pipeline:InvalidPredictions', 'Check labels, scores and their classNames.');
    end
    [~, columns] = ismember(classes,names); scores = scores(:,columns);
    actual = truth == "woman"; predicted = labels == "woman";
    tn = sum(~actual & ~predicted); fp = sum(~actual & predicted);
    fn = sum(actual & ~predicted); tp = sum(actual & predicted);
    sensitivityMan = tn/(tn+fp); sensitivityWoman = tp/(tp+fn);
    % Separate ROC/AUC for each fold; never pool scores across fitted models.
    [fpr,tpr,threshold,auc] = perfcurve(actual,scores(:,2),true);
    foldRows{fold} = struct('method',options.Method,'fold',fold, ...
        'nTrain',numel(tr.y),'nValid',n,'tn',tn,'fp',fp,'fn',fn,'tp',tp, ...
        'accuracy',(tn+tp)/n,'balancedAccuracy',(sensitivityMan+sensitivityWoman)/2, ...
        'sensitivityMan',sensitivityMan,'sensitivityWoman',sensitivityWoman, ...
        'AUC',auc,'featureDim',size(Ztr,2),'numParameters',options.ParameterCount(classifier), ...
        'trainSeconds',reducerSeconds+transformTrain+fitSeconds, ...
        'inferenceSeconds',transformValid+predictSeconds);
    predictionRows{fold} = table(repmat(options.Method,n,1),string(va.sampleID(:)), ...
        string(va.groupID(:)),repmat(fold,n,1),truth,labels,scores(:,1),scores(:,2), ...
        'VariableNames',{'method','sampleID','groupID','outerFold','yTrue','yPred','score_man','score_woman'});
    rocRows{fold} = table(repmat(options.Method,numel(fpr),1),repmat(fold,numel(fpr),1), ...
        fpr,tpr,threshold,'VariableNames',{'method','fold','fpr','tpr','threshold'});
    fprintf('%s | fold %d | accuracy %.2f%% | AUC %.4f\n', ...
        options.Method,fold,100*(tn+tp)/n,auc);
end
if ~strcmp(config.trainDataSha256,sha256File(matPath)) ...
        || ~strcmp(config.foldManifestSha256,sha256File(manifestPath))
    error('FaceLab:Pipeline:InputChanged', 'Input files changed during this run.');
end
f = struct2table(vertcat(foldRows{:}));
s = struct('method',options.Method,'nFolds',5,'nOOF',sum(f.nValid), ...
    'tn',sum(f.tn),'fp',sum(f.fp),'fn',sum(f.fn),'tp',sum(f.tp), ...
    'overallAccuracy',sum(f.tn+f.tp)/sum(f.nValid), ...
    'featureDimMin',min(f.featureDim),'featureDimMax',max(f.featureDim), ...
    'numParametersMin',min(f.numParameters),'numParametersMax',max(f.numParameters));
for metric = ["accuracy","balancedAccuracy","AUC","trainSeconds","inferenceSeconds"]
    s.(char(metric+"Mean")) = mean(f.(char(metric)));
    s.(char(metric+"SD")) = std(f.(char(metric)),0);
end
results = struct('foldMetrics',f,'summaryMetrics',struct2table(s), ...
    'oofPredictions',vertcat(predictionRows{:}),'rocCurves',vertcat(rocRows{:}),'runConfig',config);
mkdir(outputFolder);
writetable(f,fullfile(outputFolder,'fold_metrics.csv'));
writetable(results.summaryMetrics,fullfile(outputFolder,'summary_metrics.csv'));
writetable(results.oofPredictions,fullfile(outputFolder,'oof_predictions.csv'));
writetable(results.rocCurves,fullfile(outputFolder,'roc_curves.csv'));
writelines(string(jsonencode(config,'PrettyPrint',true)),fullfile(outputFolder,'run_config.json'));
if options.WriteROCPlot
    fig = figure('Visible','off','Color','white');
    closeFigure = onCleanup(@() close(fig));
    if exist('theme','file'), theme(fig,'light'); end
    ax = axes(fig); hold(ax,'on');
    plot(ax,[0,1],[0,1],':','HandleVisibility','off');
    for k = 1:5
        c = results.rocCurves(results.rocCurves.fold == k,:);
        plot(ax,c.fpr,c.tpr,'LineWidth',1.4,'DisplayName',sprintf('Fold %d',k));
    end
    xlim(ax,[0,1]); ylim(ax,[0,1]); grid(ax,'on');
    xlabel(ax,'False positive rate'); ylabel(ax,'True positive rate');
    title(ax,sprintf('%s | AUC %.4f +/- %.4f',options.Method,s.AUCMean,s.AUCSD));
    legend(ax,'Location','southeast');
    exportgraphics(fig,fullfile(outputFolder,'cv_roc.png'),'Resolution',180);
end
end
