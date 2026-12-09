function flipped = flipBlockFeatures(X)
%FLIPBLOCKFEATURES Mirror the project's row-major 32-by-32 block grid.
% Equivalent to poolFaceImage(fliplr(I)) for the fixed 640-by-640 RGB input.
validateattributes(X, {'double'}, {'2d', 'real', 'finite', 'nonsparse'});
if size(X, 2) ~= 1024
    error('FaceLab:Pipeline:FlipWidth', 'Flip requires the formal 1024 block features.');
end
grid = reshape(1:1024, 32, 32).';
grid = fliplr(grid);
columns = reshape(grid.', 1, []);
flipped = X(:, columns);
end
