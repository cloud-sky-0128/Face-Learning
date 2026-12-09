function taskFolder = runFIssue57(trainRoot, privateParent, options)
%RUNFISSUE57 Training-only execution and handoff for issue #57.
% With no arguments, select the NEW training PNG folder and a private output
% parent. This repeats the prepareData -> prepareFHandoff -> runCV sequence
% from runProject section 1, then runs F's independently wired LDA + MLP.
% No independent/official test set is accessed.
arguments
    trainRoot (1,1) string = ""
    privateParent (1,1) string = ""
    options.GitCommit (1,1) string = ""
end
repoRoot = fileparts(mfilename('fullpath'));
addpath(fullfile(repoRoot,'matlab'),'-begin');
if strlength(trainRoot) == 0
    selected = uigetdir(pwd,'Select the NEW training image folder (200 PNGs)');
    assert(~isequal(selected,0),'No training folder selected.'); trainRoot = string(selected);
end
if strlength(privateParent) == 0
    selected = uigetdir(pwd,'Select a private output parent outside the Git repository');
    assert(~isequal(selected,0),'No private output folder selected.'); privateParent = string(selected);
end
checkPrivateFolder(char(privateParent),repoRoot);
assert(~isempty(which('fitcnet')) && ~isempty(which('perfcurve')), ...
    'Statistics and Machine Learning Toolbox is required.');
% Synthetic checks run BEFORE any private training data are processed.
testFiles = {fullfile(repoRoot,'tests','testPipelineTemplate.m'), ...
    fullfile(repoRoot,'tests','testComparePipelineResults.m')};
testResultSets = cell(numel(testFiles),1);
for k = 1:numel(testFiles)
    checked = runtests(testFiles{k});
    assertSuccess(checked);
    testResultSets{k} = checked(:);
end
testResults = vertcat(testResultSets{:});
taskFolder = string(tempname(char(privateParent))); mkdir(taskFolder);
diary(fullfile(taskFolder,'f_issue57_log.txt'));
closeLog = onCleanup(@() diary('off'));
fprintf('F issue #57 | MATLAB %s\n',version);
package = prepareData(trainRoot,taskFolder);
matPath = fullfile(package,'train_dataset.mat');
[~,~,paths] = prepareFHandoff(matPath);
baselineFolder = fullfile(taskFolder,'baseline');
baseline = runCV(matPath,paths.manifest,baselineFolder,'GitCommit',options.GitCommit);
studyFolder = fullfile(taskFolder,'f_pipeline');
runFPipeline(matPath,paths.manifest,studyFolder,'GitCommit',options.GitCommit);

% Only F is received so far; A-E stay explicitly missing for the 12/12 audit.
member = ["A";"B";"C";"D";"E";"F"];
method = ["";"";"";"";"";"LDA + MLP"];
summaryPath = repmat("",6,1);
summaryPath(6) = fullfile(studyFolder,'A0_normal','summary_metrics.csv');
submissions = table(member,method,summaryPath);
submissionsFile = fullfile(taskFolder,'pipeline_submissions.csv');
writetable(submissions,submissionsFile);
comparePipelineResults(fullfile(baselineFolder,'summary_metrics.csv'),submissionsFile, ...
    fullfile(taskFolder,'pipeline_audit.csv'));

% This folder is an allow-list of aggregate files to review before assets/.
shareFolder = fullfile(taskFolder,'public_assets'); mkdir(shareFolder);
testSummary = table(string({testResults.Name}).',[testResults.Passed].', ...
    [testResults.Failed].',[testResults.Incomplete].',[testResults.Duration].', ...
    'VariableNames',{'name','passed','failed','incomplete','durationSeconds'});
writetable(testSummary,fullfile(shareFolder,'f_synthetic_tests.csv'));
copyfile(fullfile(baselineFolder,'summary_metrics.csv'),fullfile(shareFolder,'f_baseline_summary.csv'));
copyfile(fullfile(baselineFolder,'cv_roc.png'),fullfile(shareFolder,'f_baseline_roc.png'));
copyfile(fullfile(studyFolder,'f_pipeline_summary.csv'),shareFolder);
copyfile(fullfile(studyFolder,'f_lda_mlp_flip.png'),shareFolder);
copyfile(fullfile(studyFolder,'reference_20261207_comparison.csv'),shareFolder);
auditFlipReference(shareFolder);
disp(baseline.summaryMetrics(:,{'method','accuracyMean','AUCMean'}));
fprintf('\nCompleted execution. Results: %s\n',taskFolder);
fprintf('Review public_assets for aggregate tables/plots; keep the other files private.\n');
fprintf('A-E audit remains pending until their baseline summaries/configs arrive.\n');
end
