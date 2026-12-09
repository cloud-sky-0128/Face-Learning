# F 的結果（2026/12/09）

新版 200 張訓練 PNG 已在本人的 MATLAB Online 執行。環境：MATLAB R2026b Update 2（26.2.0.3468271）、GLNXA64；數值實驗的程式版本為 `d10984d1ddff874ebb8c8260b4579e03afbcdf5f`。實際環境、輸入雜湊及共用模組雜湊見 `f_run_config.json`。

- 合成測試 **8/8 通過**：`f_synthetic_tests.csv`。
- 四條基準管線重跑結果：`f_baseline_summary.csv`、`f_baseline_roc.png`。準確率／AUC 與 repo 的 12/07 參考值一致。
- F 獨立接線的 LDA＋MLP 與同次 runCV 完全核對一致：`pipeline_audit.csv` 的 F 為 passed。A–E 為尚未收件，等待 12/12 收齊後再核對，不代表其他成員未完成。

## F 完整管線

`f_pipeline_summary.csv`、`f_lda_mlp_flip.png`：相同五折、相同 LDA/MLP 設定，僅改變指定條件。

| 條件 | 每折訓練／驗證 | 準確率（五折平均 ± 樣本 SD） | AUC（五折平均 ± 樣本 SD） |
|---|---|---|---|
| A0 原圖 | 原圖 160／原圖 40 | 88.50% ± 3.35% | 0.9420 ± 0.0391 |
| A2 訓練加翻轉 | 原圖＋訓練圖翻轉共 320／原圖 40 | 94.50% ± 4.81% | 0.9805 ± 0.0353 |
| B3 驗證圖翻轉 | 原圖 160／翻轉圖 40 | 87.00% ± 4.81% | 0.9175 ± 0.0459 |

三個條件分別與既有 12/07 參考表一致（浮點差異小於 2e-16），見 `reference_20261207_comparison.csv`。A2 與 B3 是不同實驗，不能互相混稱。這次比較沒有修改正式流程預設或宣稱擴增普遍有效。

圖的數據均來自 MATLAB 實際輸出。`f_lda_mlp_flip.png` 以 Matplotlib 讀取同份彙總 CSV 重排中文標籤，沒有重訓或重算指標；MATLAB 程式不呼叫 Python。另提供 `plotFPipelineSummary(summaryCSV, outputPNG)` 作為 MATLAB 原生重繪入口。

## 簡報第 39 頁

`slide39_reference_audit.csv`、`slide39_reference_flip.png` 核對 `d7b37a6` 已公開的 `llrMean.csv`、`modelsMean.csv` 與 12/07 擴增彙總；13 項均符合簡報顯示精度。這兩個檔案是**既有參考結果的核對**，不是重跑整套 PCA 診斷。可用 `auditFlipReference` 重現。

## 私人資料

本目錄只有彙總表、圖、測試紀錄與不含路徑的環境紀錄。PNG 原圖、MAT、manifest、收件路徑與逐筆預測均留在私人位置。
