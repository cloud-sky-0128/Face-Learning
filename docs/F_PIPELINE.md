# F：完整管線與 #57 驗收

基底為 `develop/Phase-1`，工作分支為 `feature/f-pipeline`，PR 目標也是 `develop/Phase-1`。

## 執行

MATLAB 的 Current Folder 設成專案根目錄，執行：

```matlab
runFIssue57
```

選新版 200 張訓練 PNG 的資料夾，再選 repo 外的私人輸出位置。程式先跑合成測試，再依 `runProject.m` 第 1 節相同順序建立 MAT、共同分組及四方法五折，接著執行 F 的 LDA＋MLP。這個入口只做訓練集五折，不讀取助教的正式測試資料。

F 的三個條件分開保存：

| 條件 | 每折訓練 | 每折驗證 | 用途 |
|---|---|---|---|
| A0_normal | 原圖 160 | 原圖 40 | 與 runCV 基準核對 |
| A2_flip | 原圖＋當折訓練圖的翻轉，共 320 | 原圖 40 | 簡報第 39 頁的訓練擴增 |
| B3_flip | 原圖 160 | 翻轉圖 40 | 額外的輸入擾動檢查 |

結果的 `public_assets/` 只收彙總表與圖，可 review 後放入 `assets/f/`。其他 MAT、manifest、逐筆預測和含私人路徑的收件表均留在私人位置。圖上的結果必須來自本次 MATLAB 執行，不能拿既有參考值當成自己的重跑結果。

## 給組員的範本

`matlab/pipelineTemplate.m` 已有讀資料、五折、ROC/AUC 與 CSV 輸出；填入 `Method` 與四個 TODO 函式 handle。`runFPipeline.m` 是完成 LDA＋MLP 的範例，直接呼叫既有 `fitLDA/transformLDA/fitMLP/predictMLP`，未改共用演算法。分類器參數量以 `ParameterCount` handle 提供。

## 收件核對（12/12 收齊再執行）

私人 `pipeline_submissions.csv` 欄位為 `member,method,summaryPath`。A–F 各一列，`summaryPath` 指向該成員 **A0 基準**的 `summary_metrics.csv`，旁邊必須有 `run_config.json`。路徑可相對於收件 CSV。每個人要使用同一份 MAT 和 manifest。

```matlab
addpath('matlab');
report = comparePipelineResults(referenceSummary, submissionsCSV, outputCSV);
```

逐人核對資料／分組 SHA-256、MATLAB release、五折指標、維度、參數量與混淆矩陣合計；時間不要求跨電腦相等。缺件、不同資料、不同 MATLAB release、非 A0 或指標差異均不算通過。不同平台的 MLP 若有差異，先回報並查核，不修改結果湊數。

## 翻轉參考值核對

`auditFlipReference(outputFolder)` 讀取 repo 已有的 `llrMean.csv`、`modelsMean.csv` 與 12/07 擴增彙總，按簡報第 39 頁顯示精度核對並畫圖。這是對既有公開結果的核對，與本人使用新版影像重跑分開。

這裡的 LLR 為 `log p(z|man) - log p(z|woman)`，正值偏向 man。2.37 是各折「第 160 維以後驗證／訓練變異數比的中位數」再取五折平均；12 倍則是已彙總的尾段／前段平均絕對 LLR 之比，不是每張影像的比值平均。

本次已在 MATLAB Online 執行，8 個合成測試均通過，F 與 runCV 的核對為 passed；詳見 [實際結果與來源](../assets/f/PROVENANCE.md)。A–E 尚待 12/12 收件後核對。只要重畫 F 的彙總圖，可執行 `plotFPipelineSummary(summaryCSV, outputPNG)`，不必重跑模型。
