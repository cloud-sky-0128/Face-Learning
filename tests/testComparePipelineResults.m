function tests = testComparePipelineResults
tests = functiontests(localfunctions);
end

function setup(testCase)
original = path; testCase.addTeardown(@path,original);
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'matlab'));
end

function testMissingMembersAndTimingDifferences(testCase)
[folder,reference,candidate,submissions] = fixtures(testCase);
candidate.trainSecondsMean = 999; % hardware timing is not an equality criterion
writetable(candidate,fullfile(folder,'member','summary_metrics.csv'));
report = comparePipelineResults(reference,submissions,fullfile(folder,'audit.csv'));
testCase.verifyEqual(report.status(1:5),repmat("missing",5,1));
testCase.verifyTrue(report.passed(6));
testCase.verifyEqual(sum(report.passed),1);
end

function testDifferentDataCannotPassEvenWithMatchingNumbers(testCase)
[folder,reference,~,submissions,cfg] = fixtures(testCase);
cfg.trainDataSha256 = repmat('9',1,64);
writelines(string(jsonencode(cfg)),fullfile(folder,'member','run_config.json'));
report = comparePipelineResults(reference,submissions,fullfile(folder,'audit.csv'));
testCase.verifyFalse(report.passed(6)); testCase.verifyTrue(report.metricsMatch(6));
testCase.verifyFalse(report.dataMatch(6));
end

function testAugmentationCannotMasqueradeAsBaseline(testCase)
[folder,reference,~,submissions,cfg] = fixtures(testCase);
cfg.trainingAugmentation = 'flip'; cfg.validationVariant = 'original';
writelines(string(jsonencode(cfg)),fullfile(folder,'member','run_config.json'));
report = comparePipelineResults(reference,submissions,fullfile(folder,'audit.csv'));
testCase.verifyFalse(report.passed(6));
testCase.verifySubstring(report.detail(6),'not an A0 baseline');
end

function [folder,reference,candidate,submissions,cfg] = fixtures(testCase)
folder = string(tempname); mkdir(folder); testCase.addTeardown(@rmdir,char(folder),'s');
mkdir(fullfile(folder,'ref')); mkdir(fullfile(folder,'member'));
metrics = {'nFolds','nOOF','tn','fp','fn','tp','overallAccuracy', ...
    'accuracyMean','accuracySD','balancedAccuracyMean','balancedAccuracySD', ...
    'AUCMean','AUCSD','featureDimMin','featureDimMax','numParametersMin','numParametersMax', ...
    'trainSecondsMean'};
values = [5,200,90,10,13,87,0.885,0.885,0.03,0.885,0.03,0.942,0.04,1,1,42,42,0.1];
candidate = array2table(values,'VariableNames',metrics);
candidate = addvars(candidate,"LDA + MLP",'Before',1,'NewVariableNames','method');
reference = fullfile(folder,'ref','summary_metrics.csv'); writetable(candidate,reference);
writetable(candidate,fullfile(folder,'member','summary_metrics.csv'));
cfg = struct('trainDataSha256',repmat('a',1,64),'foldManifestSha256',repmat('b',1,64), ...
    'matlabRelease','2026b','trainingAugmentation','none','validationVariant','original');
writelines(string(jsonencode(cfg)),fullfile(folder,'ref','run_config.json'));
writelines(string(jsonencode(cfg)),fullfile(folder,'member','run_config.json'));
member = "F"; method = "LDA + MLP"; summaryPath = "member/summary_metrics.csv";
submissions = fullfile(folder,'submissions.csv'); writetable(table(member,method,summaryPath),submissions);
end
