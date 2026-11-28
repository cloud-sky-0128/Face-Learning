%% Face-Learning main entry
% Run section by section (Ctrl+Enter) in MATLAB with Current Folder set to the
% repository root. Every file picked here must live in the team's private
% location, outside the Git repository.
%
%   Section 1  Training: five-fold cross-validation of the four methods.
%   Section 2  Testing: refit on all 200 training images, then score the
%              independent 100-image test set once settings are frozen.
%
% Build the input packages first if you do not have them yet:
%   prepareData       -> train_dataset.mat  (from the 200 training PNGs)
%   runFStageOne      -> fold_manifest.csv   (shared five folds)
%   prepareTestData   -> test_dataset.mat   (from the 100 test PNGs + label CSV)

clear
clc
addpath(fullfile(pwd, 'matlab'), '-begin')
assert(~isempty(which('fitcnb')) && ~isempty(which('fitcnet')) && ...
       ~isempty(which('perfcurve')), ...
       'This MATLAB session must provide fitcnb, fitcnet, and perfcurve.');

%% 1. Training: five-fold cross-validation
[name, folder] = uigetfile('*.mat', 'Select train_dataset.mat');
assert(~isequal(name, 0), 'No training package selected.');
trainMatPath = fullfile(folder, name);

[name, folder] = uigetfile('*.csv', 'Select fold_manifest.csv');
assert(~isequal(name, 0), 'No fold manifest selected.');
manifestPath = fullfile(folder, name);

privateFolder = uigetdir(pwd, 'Select a private output folder outside the Git repo');
assert(~isequal(privateFolder, 0), 'No output folder selected.');

cvOutput = tempname(privateFolder);
cvResults = runCV(trainMatPath, manifestPath, cvOutput);
disp(cvResults.summaryMetrics(:, {'method', 'accuracyMean', 'accuracySD', ...
    'AUCMean', 'AUCSD', 'featureDimMax', 'numParametersMax', ...
    'trainSecondsMean', 'inferenceSecondsMean'}))
fprintf('Cross-validation results: %s\n', cvOutput);

%% 2. Testing: final models on the independent test set
if ~exist('trainMatPath', 'var')
    [name, folder] = uigetfile('*.mat', 'Select train_dataset.mat');
    assert(~isequal(name, 0), 'No training package selected.');
    trainMatPath = fullfile(folder, name);
end
[name, folder] = uigetfile('*.mat', 'Select test_dataset.mat');
assert(~isequal(name, 0), 'No test package selected.');
testMatPath = fullfile(folder, name);

if ~exist('privateFolder', 'var')
    privateFolder = uigetdir(pwd, 'Select a private output folder outside the Git repo');
    assert(~isequal(privateFolder, 0), 'No output folder selected.');
end

testOutput = tempname(privateFolder);
testResults = runFinalTest(trainMatPath, testMatPath, testOutput);
disp(testResults.summary(:, {'method', 'accuracy', 'AUC', 'featureDim', ...
    'numParameters', 'trainSeconds', 'inferenceSeconds'}))
fprintf('Final test results: %s\n', testOutput);
