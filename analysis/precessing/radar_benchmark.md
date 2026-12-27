# Radar 3D-to-2D 實驗結果自動化分析與視覺化工具說明

本工具組包含兩份檔案，協助你在未來新增不同 AoA 訊號處理演算法或神經網路模型實驗數據時，快速完成量化統計、配對檢定與論文級圖表繪製：

1. **`radar_benchmark_analyzer.py`**：Python 全自動分析與繪圖管線（支援資料夾掃描、圖片形狀指標補算、輸出 9 張高解析度 PNG 圖表、Markdown 統計檢定報告與最新 Excel 儀表板）。
2. **`radar_benchmark_template.xlsx`**：免寫程式的動態公式 Excel 儀表板（內建 `AVERAGEIFS`、`COUNTIFS`、`INDEX/MATCH`、`RANK` 公式與 8 張原生圖表，適合日常檢視與討論）。

---

## 一、環境與正確執行條件（Prerequisites）

### 1. Python 腳本執行環境
* **Python 版本**：建議 **Python 3.9 ~ 3.11**（與本專題 `.venv` 或 Google Colab 皆相容）。
* **必要套件**：
  ```bash
  pip install pandas numpy matplotlib seaborn scipy
  ```
* **選用套件**（依使用模式安裝）：
  * `openpyxl`：若需要由腳本自動產出 `.xlsx` 儀表板活頁簿（未安裝時可加 `--no-excel` 略過）。
  * `opencv-python`：僅在使用 `--pred-dir` 搭配 `--gt-dir` 自動計算影像形狀指標（偏移 `centroid_shift_px`、實心度 `solidity`、連通塊數 `num_blobs`）時需要。
* **一鍵安裝全部套件**：
  ```bash
  pip install pandas numpy matplotlib seaborn scipy openpyxl opencv-python
  ```

### 2. 輸入資料夾與檔案格式條件

#### 條件 A：CSV 必要欄位
無論是單一合併 CSV 或 `prediction/` 下的個別測試結果檔，都**必須**包含以下基礎欄位：
* **核心必要欄位**：`car_folder`、`pred_file`、`iou`
* **標準建議欄位**：`mat_file`、`gt_file`、`num_points`、`white_ratio_pct`、`elapsed_ms`、`dice`、`precision`、`recall`、`pixel_acc`
* **形狀合理性欄位**（可由腳本搭配 `--gt-dir` 自動補算）：`num_blobs`、`solidity`、`pred_aspect_ratio`、`centroid_shift_px`
* *(註：腳本會自動過濾各檔最末列的 `car_folder == "SUMMARY"` 摘要列，無需手動刪除；但手動貼入 Excel 時請勿貼入 `SUMMARY` 列。)*

#### 條件 B：資料夾結構規範（使用 `--pred-dir` 模式時）
若要直接掃描推論輸出目錄並自動配對圖片，請維持以下結構：
```text
project_root/
├── prediction/                   # 對應 --pred-dir
│   ├── test_result_v7_41.csv     # 根目錄直接存放各版本 CSV
│   ├── test_result_v7_42.csv
│   ├── ...
│   ├── test_result_v7.41/        # 各版本預測圖子資料夾（自動相容小數點 . 與底線 _）
│   ├── test_result_v12.1/
│   └── ...
└── test_img/                     # 對應 --gt-dir（存放所有 Ground Truth 遮罩圖，有無子資料夾皆可）
    ├── car07_000028_gt.png
    └── ...
```
* **命名正規化規則**：腳本會自動去除 `test_result_` 前綴並將 `.` 與 `-` 統一轉為 `_`（例如 `test_result_v12_1.csv` 會自動精準配對 `test_result_v12.1/` 子資料夾）。

#### 條件 C：Excel 範本執行環境
* 支援 **Microsoft Excel 2016 及以上版本**、**Microsoft 365** 或 **Google 試算表**（全活頁簿皆採通用標準公式，不使用新舊版不相容函數）。

---

## 二、`radar_benchmark_analyzer.py` 操作說明

### 模式 1：直接掃描 `prediction/` 與 `test_img/`（最推薦）
自動合併所有測試 CSV、配對預測圖與 GT 遮罩補算形狀指標、驗算 `mean_iou_diff`，並產出全部圖表、報告與 Excel：
```bash
python radar_benchmark_analyzer.py \
  --pred-dir "./prediction" \
  --gt-dir "./test_img" \
  --out "./analysis_output"
```
> 若只需分析 CSV 數值、暫不計算圖片偏移與實心度，省略 `--gt-dir` 即可，程式會自動調整排版不會報錯。

### 模式 2：讀取已合併的單一 CSV
```bash
python radar_benchmark_analyzer.py \
  --csv "./all_results_with_shape_metrics.csv" \
  --out "./analysis_output"
```

### 模式 3：未來新增實驗版本／新模型（使用 `--config` 外掛對應表）
當你訓練了新模型（例如 `v13_1`～`v13_4` 對應 `Model 4.1 (SegFormer)`）或新 AoA 演算法時，**不需要修改 Python 程式碼**，只需建立一份三欄 CSV（例如 `extra_mapping.csv`）：

```csv
version,aoa,model
v13_1,Capon,Model 4.1 (SegFormer)
v13_2,SOMP,Model 4.1 (SegFormer)
v13_3,MUSIC,Model 4.1 (SegFormer)
v13_4,Bartlett,Model 4.1 (SegFormer)
```

執行時加上 `--config` 參數即可自動將新版本接續排在既有版本之後，並自動擴張熱力矩陣與所有比較圖：
```bash
python radar_benchmark_analyzer.py \
  --pred-dir "./prediction" \
  --gt-dir "./test_img" \
  --config "./extra_mapping.csv" \
  --out "./analysis_output_v13"
```
*(若想永久寫入預設設定，也可直接編輯 `radar_benchmark_analyzer.py` 最上方的 `AOA_ORDER`、`MODEL_ORDER` 與 `EXPERIMENT_MAPPING`。)*

### 執行輸出清單（於 `--out` 指定資料夾內）
| 輸出檔案 | 內容說明 |
| :--- | :--- |
| `01_version_frame_scatter.png` | 嚴格版本順序之 41 幀逐點散佈圖（IoU 與質心偏移） |
| `02_multi_metric_scatter.png` | 2×2 多維度版本散佈圖儀表板（準確率/穩定度、PR、偏移、困難車型） |
| `03_version_iou_dice_fail_bars.png` | 嚴格版本順序之 Mean IoU、Mean Dice 與嚴重失敗幀數長條圖 |
| `04_version_per_car_boxplot.png` | 嚴格版本順序之分車型 Mean IoU 長條圖＋盒鬚分佈圖 |
| `05_version_quality_tiers_fps.png` | 四級品質佔比堆疊圖＋即時推論效率（30 FPS 基準線）散佈圖 |
| `06_aoa_comparison.png` | 前端 AoA 訊號處理 2×2 比較圖（含配對 Wilcoxon 顯著性 $p$ 值） |
| `07_model_comparison.png` | 後端神經網路架構 2×2 比較圖（含 AoA 敏感度與 FPS 氣泡圖） |
| `08_aoa_x_model_interaction.png` | AoA × Model 雙熱力矩陣、交互折線圖與二因子變異數歸因圖 |
| `09_model_radar_and_distributions.png` | 6 軸模型能力雷達圖＋AoA / Model 彙整盒鬚分佈圖 |
| `analysis_report.md` | 完整 Markdown 數據表、Wilcoxon / Paired t-test 檢定表與變異數歸因 |
| `summary_by_*.csv` | 依版本、AoA、Model 彙總的三份乾淨統計 CSV |
| `radar_benchmark_analysis.xlsx` | 同步生成的最新動態公式 Excel 儀表板 |

---

## 三、`radar_benchmark_template.xlsx` 操作說明

### 1. 工作表架構
* **`Dashboard`**：7 張頂部 KPI 卡、兩組動態 `AoA × Model` 條件色階矩陣（Mean IoU、Mean Shift）與 4 張原生動態圖表。
* **`Version_Summary`**：嚴格版本順序完整指標表（下方已預留 **10 列** 格式化公式槽）。
* **`AoA_Comparison`**：各 AoA 演算法彙總表（預留 **3 列**）＋ 2 張圖表。
* **`Model_Comparison`**：各神經網路模型彙總表（預留 **4 列**）＋ 2 張圖表。
* **`Mapping_Config`**：版本對照表（`version` → `AoA` / `Model`），預留 **15 列**。
* **`Raw_Data`**：逐幀原始資料（A～Q 欄）＋ 6 個自動計算輔助欄（R～W 欄）。

### 2. 套用新數據的 3 個步驟
1. **更新對照表**：在 `Mapping_Config` 最下方空白列新增新版本的 `version`、`AoA`、`Model`（例如 `v13_1` | `Capon` | `Model 4.1`）。
2. **貼上原始數據並下拉公式**：
   * 將新 CSV 的測試列（**不含標題列與 `SUMMARY` 列**）依序貼到 `Raw_Data` 的 A～Q 欄最下方。
   * 選取上一列已有的 **R～W 欄公式**（`AoA`、`Model`、`Pass_05`、`Fail_03`、`Bad_Blob`、`Is_Steady`），向下填滿至最新資料的最後一列。
3. **填入摘要表鍵值**：
   * 在 `Version_Summary` 下方預留空白列的 **A 欄** 填入新版本名稱（如 `v13_1`），整列數據會自動算出。
   * 若新增了全新模型或新 AoA，同步在 `Model_Comparison` 或 `AoA_Comparison` 的空白列 **A 欄** 填入新名稱即可。

---

## 四、常見問題與排解（Troubleshooting）

1. **出現 `Unmapped` 標籤**
   * **原因**：CSV 中的版本名稱尚未登記在 `EXPERIMENT_MAPPING`（Python）或 `Mapping_Config`（Excel）中。
   * **解法**：透過 `--config extra_mapping.csv` 補上對應，或在 Excel 的 `Mapping_Config` 補填該版本即可。
2. **`scan_audit_summary.csv` 中 `mean_iou_diff` 不為 `0.0000`**
   * **原因**：預測圖子資料夾與 CSV 檔名配對錯位，或 GT 遮罩尺寸／二值化門檻不一致。
   * **解法**：檢查 `scan_audit_summary.csv` 的 `matched_folder` 欄位，確認每個版本都配對到獨立且正確的子資料夾。
3. **Excel 新增版本後，原圖表未顯示最新一列**
   * **原因**：Excel 原生圖表的資料範圍預設框選至原本的 24 組。
   * **解法**：點選圖表 → 右鍵「選取資料」將列範圍向下拉至新版本列；或直接重新執行一次 `radar_benchmark_analyzer.py`，讓程式自動生成已擴展好圖表範圍的新版 `.xlsx`。
4. **穩態推論耗時（`ms_steady` / `Is_Steady`）的計算規則**
   * 由於各版本第 1 幀包含 GPU 模型初始化暖機時間（約 300～600 ms），Python 與 Excel 皆會自動排除每個版本的第 1 幀，僅以第 2 幀起計算平均推論耗時與 FPS。