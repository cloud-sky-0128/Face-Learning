function tests = testPipelineTemplate
tests = functiontests(localfunctions);
end

function setup(testCase)
original = path;
testCase.addTeardown(@path,original);
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'matlab'));
end

function testFlipMatchesPixelPooling(testCase)
previous = rng; restore = onCleanup(@() rng(previous));
rng(63,'twister');
I = randi([0,255],640,640,3,'uint8');
X = poolFaceImage(I);
testCase.verifyEqual(flipBlockFeatures(X),poolFaceImage(fliplr(I)),'AbsTol',1e-14);
testCase.verifyEqual(flipBlockFeatures(flipBlockFeatures(X)),X);
end

function testUnfilledTemplateStops(testCase)
testCase.verifyError(@() pipelineTemplate("unused","unused",string(tempname)), ...
    'FaceLab:Pipeline:TODO');
end

function testTrainingBoundaryAndReversedScores(testCase)
[folder,matPath,manifestPath,X,manifest] = syntheticFiles(testCase);
seen = {};
hooks = {'Method',"LDA + MLP",'FitReducer',@recordTraining, ...
    'TransformReducer',@(model,A) A(:,2),'FitClassifier',@(Z,y) struct(), ...
    'PredictClassifier',@reversedScores,'ParameterCount',@(model) 42, ...
    'WriteROCPlot',false};
previous = rng;
base = pipelineTemplate(matPath,manifestPath,fullfile(folder,'base'),hooks{:});
testCase.verifyEqual(rng,previous);
aug = pipelineTemplate(matPath,manifestPath,fullfile(folder,'flip'),hooks{:}, ...
    'TrainingAugmentation',"flip");
testCase.verifyEqual(numel(seen),10);
for k = 1:5
    expected = X(manifest.outerFold ~= k,:);
    testCase.verifyEqual(seen{k},expected);
    testCase.verifyEqual(seen{5+k},[expected;flipBlockFeatures(expected)]);
end
testCase.verifyEqual(base.foldMetrics.nTrain,repmat(160,5,1));
testCase.verifyEqual(aug.foldMetrics.nTrain,repmat(320,5,1));
testCase.verifyEqual(base.foldMetrics.nValid,repmat(40,5,1));
testCase.verifyEqual(base.summaryMetrics.accuracyMean,1);
testCase.verifyEqual(base.summaryMetrics.AUCMean,1);
testCase.verifyEqual(base.summaryMetrics.AUCSD,0);
testCase.verifyEqual(base.oofPredictions.score_woman, ...
    0.2+0.6*(base.oofPredictions.yTrue == "woman"),'AbsTol',1e-14);
testCase.verifyEqual(height(unique(base.oofPredictions(:,{'sampleID'}))),200);
testCase.verifyEqual(base.oofPredictions(:,{'sampleID','outerFold'}), ...
    aug.oofPredictions(:,{'sampleID','outerFold'}));
    function model = recordTraining(A,~)
        seen{end+1} = A;
        model = struct();
    end
end

function testRejectsMisalignedManifest(testCase)
[folder,matPath,manifestPath,~,manifest] = syntheticFiles(testCase);
manifest = manifest([2,1,3:200],:); writetable(manifest,manifestPath);
testCase.verifyError(@() pipelineTemplate(matPath,manifestPath,fullfile(folder,'bad'), ...
    'Method',"LDA + MLP",'FitReducer',@(X,y) struct(), ...
    'TransformReducer',@(m,X) X(:,2),'FitClassifier',@(X,y) struct(), ...
    'PredictClassifier',@reversedScores,'WriteROCPlot',false), ...
    'FaceLab:SampleAlignmentMismatch');
end

function testRealLdaMlpMatchesRunCv(testCase)
[folder,matPath,manifestPath] = syntheticFiles(testCase);
reference = runCV(matPath,manifestPath,fullfile(folder,'reference'),'WriteROCPlot',false);
actual = pipelineTemplate(matPath,manifestPath,fullfile(folder,'member'), ...
    'Method',"LDA + MLP",'FitReducer',@fitLDA,'TransformReducer',@transformLDA, ...
    'FitClassifier',@fitMLP,'PredictClassifier',@predictMLP, ...
    'ParameterCount',@(m) sum(cellfun(@numel,m.LayerWeights))+sum(cellfun(@numel,m.LayerBiases)), ...
    'WriteROCPlot',false);
r = reference.foldMetrics(reference.foldMetrics.method == "LDA + MLP",:);
cols = {'fold','nTrain','nValid','tn','fp','fn','tp','accuracy','AUC','featureDim','numParameters'};
for k = 1:numel(cols)
    testCase.verifyEqual(actual.foldMetrics.(cols{k}),r.(cols{k}),'AbsTol',1e-12);
end
end

function [labels,scores,classNames] = reversedScores(~,Z)
pw = min(max(Z(:,1),0),1);
scores = [pw,1-pw]; classNames = ["woman";"man"];
text = repmat("man",size(Z,1),1); text(pw > 0.5) = "woman";
labels = categorical(text,["man";"woman"]);
end

function [folder,matPath,manifestPath,X,manifest] = syntheticFiles(testCase)
folder = string(tempname); mkdir(folder);
testCase.addTeardown(@rmdir,char(folder),'s');
labels = [repmat("man",100,1);repmat("woman",100,1)];
y = categorical(labels,["man";"woman"]);
sampleID = compose("synthetic-%03d",(1:200)');
groupID = labels+"-"+string(repmat(repelem((1:50)',2),2,1));
X = zeros(200,1024); X(:,1) = (1:200)'/200;
X(:,2) = 0.2+0.6*(labels == "woman");
X(:,3) = 0.3+0.1*sin((1:200)');
preprocessSpec = struct('gridSize',[32,32]);
manifest = createFoldManifest(X,y,sampleID,groupID);
matPath = fullfile(folder,'train_dataset.mat'); manifestPath = fullfile(folder,'fold_manifest.csv');
save(matPath,'X','y','sampleID','groupID','preprocessSpec'); writetable(manifest,manifestPath);
end
