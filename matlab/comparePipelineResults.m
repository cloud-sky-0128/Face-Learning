function report = comparePipelineResults(referenceSummary, submissionsCSV, outputCSV, options)
%COMPAREPIPELINERESULTS Audit A-F baseline outputs against one runCV run.
% submissionsCSV: member,method,summaryPath (relative paths are relative to CSV).
% Each summary must have run_config.json beside it, matching the reference
% trainDataSha256/foldManifestSha256. Missing members remain incomplete.
% Wall-clock timings are reported by each pipeline but are never pass/fail.
arguments
    referenceSummary (1,1) string
    submissionsCSV (1,1) string
    outputCSV (1,1) string
    options.Members (1,:) string = ["A","B","C","D","E","F"]
    options.Tolerance (1,1) double {mustBeFinite,mustBeNonnegative} = 1e-10
end
reference = readtable(referenceSummary,'TextType','string');
submissions = readtable(submissionsCSV,'TextType','string');
if ~all(ismember({'member','method','summaryPath'},submissions.Properties.VariableNames))
    error('FaceLab:Compare:Schema','Submissions need member, method and summaryPath columns.');
end
referenceConfig = configBeside(referenceSummary);
base = fileparts(submissionsCSV);
if strlength(base) == 0, base = string(pwd); end
metrics = ["nFolds","nOOF","tn","fp","fn","tp","overallAccuracy", ...
    "accuracyMean","accuracySD","balancedAccuracyMean","balancedAccuracySD", ...
    "AUCMean","AUCSD","featureDimMin","featureDimMax", ...
    "numParametersMin","numParametersMax"];
rows = cell(numel(options.Members),1);
for k = 1:numel(options.Members)
    member = options.Members(k);
    s = submissions(submissions.member == member,:);
    row = struct('member',member,'method',"",'status',"missing", ...
        'dataMatch',false,'foldsMatch',false,'releaseMatch',false, ...
        'metricsMatch',false,'passed',false,'detail',"No submission received");
    if height(s) > 1
        error('FaceLab:Compare:DuplicateMember','Each member needs one baseline submission.');
    end
    if height(s) == 1
        row.method = s.method(1);
        file = s.summaryPath(1);
        if ismissing(file) || strlength(strtrim(file)) == 0
            file = "";
        elseif ~startsWith(file,filesep) && isempty(regexp(char(file),'^[A-Za-z]:[\\/]','once'))
            file = fullfile(base,file);
        end
        if strlength(file) > 0 && isfile(file)
            try
                actual = readtable(file,'TextType','string');
                a = actual(actual.method == row.method,:);
                r = reference(reference.method == row.method,:);
                if height(a) ~= 1 || height(r) ~= 1
                    error('FaceLab:Compare:Method','Expected one matching method in each summary.');
                end
                cfg = configBeside(file);
                row.dataMatch = strcmp(cfg.trainDataSha256,referenceConfig.trainDataSha256);
                row.foldsMatch = strcmp(cfg.foldManifestSha256,referenceConfig.foldManifestSha256);
                row.releaseMatch = strcmp(cfg.matlabRelease,referenceConfig.matlabRelease);
                % A2/B3 summaries cannot masquerade as the A0 baseline.
                if isfield(cfg,'trainingAugmentation')
                    isBaseline = string(cfg.trainingAugmentation) == "none" ...
                        && string(cfg.validationVariant) == "original";
                elseif isfield(cfg,'augmentation')
                    isBaseline = string(cfg.augmentation.training) == "none" ...
                        && string(cfg.augmentation.validation) == "original";
                else
                    isBaseline = true;
                end
                differences = strings(0,1);
                for metric = metrics
                    if ~ismember(metric,string(a.Properties.VariableNames)) ...
                            || ~ismember(metric,string(r.Properties.VariableNames))
                        differences(end+1) = metric+": missing column"; %#ok<AGROW>
                    else
                        av = a.(char(metric)); rv = r.(char(metric));
                        if ~isfinite(av) || ~isfinite(rv) || abs(av-rv) > options.Tolerance
                            differences(end+1) = metric+": "+av+" vs "+rv; %#ok<AGROW>
                        end
                    end
                end
                row.metricsMatch = isempty(differences);
                row.passed = row.dataMatch && row.foldsMatch && row.releaseMatch ...
                    && row.metricsMatch && isBaseline;
                row.status = "mismatch";
                if row.passed, row.status = "passed"; end
                row.detail = strjoin(differences,"; ");
                if ~row.dataMatch, row.detail = row.detail+"; different data hash"; end
                if ~row.foldsMatch, row.detail = row.detail+"; different fold hash"; end
                if ~row.releaseMatch, row.detail = row.detail+"; different MATLAB release"; end
                if ~isBaseline, row.detail = row.detail+"; not an A0 baseline run"; end
            catch cause
                row.status = "invalid"; row.detail = string(cause.message);
            end
        else
            row.detail = "Summary file not received";
        end
    end
    rows{k} = row;
end
report = struct2table(vertcat(rows{:}));
writetable(report,outputCSV);
disp(report);
fprintf('Passed %d/%d members; missing or mismatched submissions are not complete.\n', ...
    sum(report.passed),height(report));
end

function config = configBeside(summaryPath)
configPath = fullfile(fileparts(summaryPath),'run_config.json');
if ~isfile(configPath)
    error('FaceLab:Compare:MissingConfig','run_config.json is required beside each summary.');
end
config = jsondecode(fileread(configPath));
required = {'trainDataSha256','foldManifestSha256','matlabRelease'};
if ~all(isfield(config,required))
    error('FaceLab:Compare:ConfigSchema','Run config is missing input hashes or MATLAB release.');
end
end
