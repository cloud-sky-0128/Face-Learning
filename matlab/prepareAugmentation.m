function augmentPath = prepareAugmentation(trainRoot, packageFolder)
%PREPAREAUGMENTATION Build augmented training features next to train_dataset.mat.
%   AUGMENTPATH = PREPAREAUGMENTATION(TRAINROOT, PACKAGEFOLDER) reads every
%   training PNG listed in PACKAGEFOLDER/data_manifest.csv, makes three
%   variants of each image, and pools them exactly like the original
%   features. The result, train_augment.mat, is private (it holds face features).
%
%   Variants (rows aligned with train_dataset.mat by sampleID):
%     Xflip    left-right mirror of the image
%     Xdark    every RGB value times 0.8, rounded, saturated to 0..255
%     Xbright  every RGB value times 1.2, rounded, saturated to 0..255
%
%   Augmented rows are used only inside training folds (runCV option
%   Augmentation) or as perturbed validation rows (runCV option
%   ValidationVariant). They never enter the official test set.

arguments
    trainRoot (1,1) string
    packageFolder (1,1) string
end
matPath = fullfile(packageFolder, 'train_dataset.mat');
manifestPath = fullfile(packageFolder, 'data_manifest.csv');
if ~isfile(matPath) || ~isfile(manifestPath)
    error('FaceLab:Augment:MissingPackage', ...
        'The package folder must hold train_dataset.mat and data_manifest.csv.');
end
S = load(matPath, 'X', 'sampleID', 'preprocessSpec');
options = detectImportOptions(manifestPath, 'TextType', 'string');
options = setvartype(options, {'sampleID', 'sourceFile'}, 'string');
manifest = readtable(manifestPath, options);
if ~isequal(string(S.sampleID(:)), manifest.sampleID(:))
    error('FaceLab:Augment:Misaligned', 'data_manifest.csv rows do not match train_dataset.mat.');
end

augmentSpec = struct('version', 'FaceLab-augment-v1', ...
    'flip', 'fliplr on the 640x640x3 image before pooling', ...
    'darkGain', 0.8, 'brightGain', 1.2, ...
    'gainRule', 'uint8(double(I) * gain): round to nearest, saturate to 0..255', ...
    'pooling', S.preprocessSpec.version, ...
    'use', 'training folds only, or as perturbed validation rows; never the official test set');
n = size(S.X, 1);
Xflip = zeros(n, 1024);
Xdark = zeros(n, 1024);
Xbright = zeros(n, 1024);
for k = 1:n
    I = readFaceImage(fullfile(char(trainRoot), char(manifest.sourceFile(k))));
    if max(abs(poolFaceImage(I) - S.X(k, :))) > 1e-12
        error('FaceLab:Augment:SourceChanged', ...
            'A training image no longer matches its stored features.');
    end
    Xflip(k, :) = poolFaceImage(fliplr(I));
    Xdark(k, :) = poolFaceImage(uint8(double(I) * augmentSpec.darkGain));
    Xbright(k, :) = poolFaceImage(uint8(double(I) * augmentSpec.brightGain));
end
sampleID = S.sampleID;
trainDataSha256 = sha256File(matPath);
augmentPath = fullfile(packageFolder, 'train_augment.mat');
save(augmentPath, 'Xflip', 'Xdark', 'Xbright', 'sampleID', 'augmentSpec', ...
    'trainDataSha256', '-v7');
fprintf('Augmented features written: flip, dark (x0.8), bright (x1.2) for %d images.\n', n);
end
