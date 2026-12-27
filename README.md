# 3D 毫米波雷達點雲轉 2D 車輛黑白遮罩分割系統 (Radar 3D-to-2D Segmentation)

本專案為電機專題之雷達訊號分析與深度學習實作，輸入 MATLAB 透過不同 AoA 演算法（Capon、SOMP、MUSIC、Bartlett）解算出的 3D 毫米波雷達點雲（`.mat`），經由多代 **3D-to-2D 深度學習網路架構（`model_v1` ～ `model_v6`）**，端對端預測並輸出 2D 相機視角的車輛黑白二值遮罩圖（背景純黑 `0`、車身純白 `255`），同時整合批次推論評分、GIF 動態視覺化與多版本基準分析工具。

---

## 實驗成果搶先看（Results Showcase）

在 3 台完全未見測試車（41 幀、跨 34 組實驗共 1,394 幀標準化評估）中：
* **最佳單組精度**：`v13_2`（SOMP + `model_v5_2d` ViT-Tiny）達 **Mean IoU `0.6332`**、`v15_3`（MUSIC + `model_v6` SegFormer）達 **`0.6320`**。
* **最穩健通用架構**：`model_v2` 跨 4 種 AoA 均分 **`0.6186`** 奪冠；`model_v6` 跨 4 種 AoA 均分 **`0.6152`** 且**四種 AoA 全數突破 0.60**。
* **最佳前端訊號處理**：**SOMP（Top-25%，每幀僅約 66.5 點）** 以約 1/4 點數在跨 8 模型均分（**`0.6115`**）顯著領先 MUSIC（`0.5787`）、Capon（`0.5712`）與 Bartlett（`0.5654`）。

| `v15_2`（SOMP + `model_v6`）`car07` 預測對照 | `v15_2`（SOMP + `model_v6`）`car37` 預測對照 |
| :---: | :---: |
| ![v15_2 car07](results/gifs/v15_2_SOMP_Model6_car07.gif) | ![v15_2 car37](results/gifs/v15_2_SOMP_Model6_car37.gif) |

![Version Progression and 34-Run Ranking](results/charts/01_version_progression_and_32_ranking.png)

> 完整 34 組數據排行榜、CSV 總表、最新分析圖表（含 `4×8` 熱力矩陣、統計檢定、誤差歸因與 TP/FP/FN 疊圖）與更多動態 GIF 請參閱 **[`results/README.md`](results/README.md)** 與 **[`results/benchmark_summary_34runs.csv`](results/benchmark_summary_34runs.csv)**。

---

## 一、 專案目錄結構與檔案說明

```text
專案根目錄/
├── .venv/                         # Python 獨立虛擬環境（不納入版控）
├── .env.example                   # 本機資料路徑與環境變數設定範本（複製為 .env 使用）
├── LICENSE                        # 學術非商業研究授權條款
├── requirements.txt               # Python 套件版本清單
├── verify_env.py                  # 環境、GPU 與 .mat 讀取驗證腳本
├── version_record.txt             # 實驗版本紀錄（v1 ~ v15，涵蓋各 AoA × 模型組合）
│
├── matlab/
│   ├── README.md                  # MATLAB 版本需求、資料位置、參數修改與使用教學
│   └── plot_carandpointcloud_v3.m # 【MATLAB 最終版】TI AWR2243 192 通道訊號處理（Doppler + MAD + Top-P% + Capon/OMP/MUSIC/Bartlett）
├── results/                       # 【公開成果展示】34 組基準數據 CSV、分析圖表與預測對照 GIF（詳見 results/README.md）
│   ├── README.md                  # 成果圖文總覽與量化數據排行榜
│   ├── benchmark_summary_34runs.csv # 34 組標準化實驗完整數據表
│   ├── charts/                    # 精選代表性實驗分析圖與 TP/FP/FN 誤差疊圖
│   └── gifs/                      # 獨立測試車動態預測對照 GIF 動畫
│
├── model_v1.py                    # 【核心共用 + v1】DEFAULT_CONFIG、.mat 讀取、3D 體素化、損失函數、指標與 v1 網路
├── model_v2.py                    # 【模型 v2】DSConv3d + DepthCollapse-Attention Bridge + 2D UpConv
├── model_v3.py                    # 【模型 v3】Decoupled Location + Shape STN 雙分支解耦網路
├── model_v3_1.py                  # 【模型 v3.1】全容量 3D RoI 質心對齊 + FiLM2D + Edge Refiner
├── model_v3_11.py                 # 【模型 v3.11】抗雜波質心 + 限幅 Bounded FiLM + 多尺度融合
├── model_v4.py                    # 【模型 v4】Hybrid 3D SparseCoord CNN + Pre-LN Transformer + 2D Cross-Attn
├── model_v5.py                    # 【模型 v5_2d / v5_3d】正視角物理投影 + 預訓練 ViT-Tiny / 純 3D Tubelet ViT
├── model_v6.py                    # 【模型 v6】針孔透視投影 + 預訓練 SegFormer (MiT-B0) + CoordConv 精修解碼器 + WeightedBCEDiceLoss
│
├── train.py                       # 【訓練主程式】支援切換 v1 ~ v6、差異化學習率、凍結層與自動紀錄
├── predict.py                     # 【推論主程式】自動辨識權重版本、單檔/批次預測、對照圖與 CSV 評分輸出
├── make_gif.py                    # 【輔助工具】依車號將預測圖/對照圖自然排序並合成循環 GIF
├── data_process.py                # 【後處理分析】彙整多版本 CSV、計算形狀合理性指標與 TP/FP/FN 誤差疊圖
│
├── checkpoints/                   # train.py 自動輸出（含各版本子資料夾 v6 ~ v15.4）
│   ├── best_model.pth             # 驗證集 IoU 最高之最佳模型權重（含 model_ver 與 config）
│   ├── last_model.pth             # 最後一輪訓練權重
│   ├── training_history.csv       # 各 Epoch 訓練與驗證數據表
│   └── training_curves.png        # Loss 與 IoU/Dice 變化曲線圖
├── predictions/                   # predict.py 自動輸出：預測遮罩圖、對照圖與 prediction_scores.csv
├── analysis/                      # 多版本實驗統計、報表與繪圖輸出
│   ├── graph/                     # 統整比較圖表（IoU 分布、AoA/模型比較、質心偏移等）
│   └── precessing/                # 自動化基準分析工具（radar_benchmark_analyzer.py、說明文件與 Excel 範本）
└── data/                          # 資料集根目錄
    ├── point_clouds/              # 訓練/驗證用 3D 點雲（及各 AoA 版本資料夾 point_clouds_v2 ~ v10）
    │   ├── car01/
    │   │   ├── car01_000033.mat
    │   │   └── ...
    │   └── car02/
    ├── images/                    # X-AnyLabeling 匯出之黑白遮罩圖（Ground Truth）
    │   ├── car01-33.png
    │   └── ...
    ├── test_point_clouds/         # 【建議】獨立測試集點雲（完全不參與訓練）
    └── test_images/               # 【建議】獨立測試集真值遮罩圖
```

---

## 二、 所需檔案格式與命名規範

### 1. 雷達點雲檔（`.mat`）
* **存放位置**：`data/point_clouds/car**/`（或各版本資料夾如 `data/point_clouds_v7.1/car**/`，依車輛編號分層存放）。
* **相容版本**：同時支援 MATLAB 預設 `v7` 格式與大型 `-v7.3`（HDF5）格式。
* **內部變數格式**：
  * 支援變數名稱：`storedata`、`points`（建議為 `single` / `float32` 之 $(N, 4)$ 矩陣，欄位依序為 `[X, Y, Z, Power_dB]`），亦相容包含 `Xpc`, `Ypc`, `Zpc`, `pointPower_dB`（或 `X/Y/Z/P_dB`）的結構體或獨立變數。
  * 建議附帶 `meta` 結構體（含 `img_name` 欄位）以確保精準配對。
* **座標系定義**：$+X$ 為橫向（公尺）、$+Y$ 為前向距離（公尺）、$+Z$ 為高度（公尺），`Power_dB` 為相對反射強度（dB，範圍約 `[-40, 0]`）。

### 2. 車輛標記遮罩圖（`.png`）
* **存放位置**：`data/images/`（可直接平放於 `images/` 下，或依 `images/car01/` 分層）。
* **格式要求**：由 **X-AnyLabeling** 匯出的單通道黑白遮罩圖（背景像素值為 `0` 純黑，車身區域為 `255` 純白）。
  * [X-AnyLabeling GitHub](https://github.com/CVHub520/X-AnyLabeling/tree/main)
* **自動配對規則**：程式優先讀取 `.mat` 內的 `meta.img_name`；若無，則自動結合資料夾車號與檔名尾端數字進行配對（例如 `car01/car01_000033.mat` 自動配對 `images/car01-33.png`）。
* **缺圖處理**：若部分 `.mat` 沒有對應的遮罩圖，`train.py` 會自動略過並於 Console 顯示略過筆數，不會中斷執行。

---

## 三、 環境建置與安裝步驟

建議使用 **Python 3.10** 或 **3.11**（與 PyTorch CUDA 版及科學運算套件相容性最佳）。

### 1. 啟動虛擬環境（Windows PowerShell）
```powershell
.venv\Scripts\Activate.ps1
```

### 2. 安裝相依套件
```powershell
pip install -r requirements.txt
```
* **核心訓練 / 推論套件**：`torch`（CUDA）、`numpy`、`scipy`、`h5py`、`pillow`、`matplotlib`、`python-dotenv`、`open3d`
* **Transformer / 預訓練骨幹套件**：
  * `timm`：執行 `v5_2d`（預訓練 `vit_tiny_patch16_224`）時必要。
  * `transformers`：執行 `v6`（預訓練 `nvidia/mit-b0` SegFormer）時必要。
* **後處理與基準分析選用套件**（供 `data_process.py` 與 `analysis/precessing/radar_benchmark_analyzer.py` 使用）：`pandas`、`opencv-python`、`seaborn`、`openpyxl`。

### 3. 驗證環境與設定路徑
```powershell
python verify_env.py
```
確認輸出顯示 Python 路徑指向 `.venv` 且 `CUDA available: True` 即完成建置。  
預設資料路徑可於專案根目錄 `.env` 中設定（`train.py` 會自動讀取）：
```env
MATLAB_PC_DIR=./data/point_clouds_v7.1
SCENE_IMG_DIR=./data/images
MODEL_SAVE_DIR=./checkpoints
```

---

## 四、 前處理規格與多代模型架構（`model_v1` ～ `model_v6`）

### 1. 共用點雲前處理與 3D 體素化（定義於 `model_v1.py`）
所有模型共用同一組 3D 體素輸入介面 `(B, 1, 128, 48, 64)` 與輸出解析度 `(B, 1, 256, 512)`：
* **體素物理範圍**：$X \in [-8, 8]\text{ m}$、$Y \in [0, 15]\text{ m}$、$Z \in [-3.2, 3.2]\text{ m}$。
* **強度正規化**：反射強度 `[-40, 0] dB` 線性映射至 `[0.1, 1.0]`，空體素為 `0.0`；同一體素取最大反射強度。
* **訓練期資料增強**：於體素化前套用 **隨機丟棄 15% 點雲（Point Dropout）** 與 **XYZ 高斯座標雜訊（$\sigma = 0.05\text{ m}$）**。

### 2. 模型演進與架構對照表（透過 `train.py --model-ver` 切換）

| `--model-ver` | 對應檔案與類別 | 核心架構與設計特色 |
| :--- | :--- | :--- |
| **`v1`** | `model_v1.py`<br>`Radar3Dto2DNet` | 4 層 3D CNN Encoder + 全連接橋接層（`latent_dim=2048`）+ 6 層雙線性上採樣 2D Decoder（基礎基準模型）。 |
| **`v2`** *(預設)* | `model_v2.py`<br>`Radar3Dto2DNet` | 輕量化 3D 深度可分離卷積（`DSConv3d`）+ 深度摺疊與 2D 空間自注意力橋接（`DepthCollapseAttentionBridge` + CoordConv）。 |
| **`v3`** | `model_v3.py`<br>`Radar3Dto2DNet` | **位置與形狀解耦雙分支（Decoupled Location + Shape STN）**：結合無參數 3D 能量加權質心與 CoordConv3D 預測目標框，再以 STN 貼合車身形狀。 |
| **`v3_1`** | `model_v3_1.py`<br>`Radar3Dto2DNet` | 全容量 3D 殘差網路 + 可微分 3D 質心對齊裁切（`CentroidAlignedRoI3D`）+ `FiLM2D` 姿態條件調變 + 殘差上採樣邊緣精修（Edge Refiner）。 |
| **`v3_11`** | `model_v3_11.py`<br>`Radar3Dto2DNet` | `v3_1` 強化版：加入 **抗雜波質心（過濾 `<40%` 峰值弱雜點並平方能量加權）**、**限幅 `Bounded FiLM`（tanh 防雜點特徵爆炸）** 與多尺度融合。 |
| **`v4`** | `model_v4.py`<br>`Radar3Dto2DNet` | **Hybrid 3D CNN + Transformer**：稀疏遮罩座標編碼幹道（`SparseCoordStem3D`）+ Pre-LN Bottleneck Transformer + 2D Cross-Attention 解碼。 |
| **`v5_2d`** | `model_v5.py`<br>`RadarViT2CNNNet` | **正視角物理投影（Max Power / Depth / Log Density）+ ImageNet 預訓練 2D ViT-Tiny（`timm`）+ CNN Decoder**；支援凍結前 $N$ 層與差異化學習率。 |
| **`v5_3d`** | `model_v5.py`<br>`RadarViT2CNNNet` | **純 3D Tubelet ViT Encoder + CNN Decoder**，直接將 3D 體素切分立體 Patch 進行全局注意力建模。 |
| **`v6`** *(最新)* | `model_v6.py`<br>`RadarSegFormerNet` | **針孔透視投影（`PinholeRadarProjector`，符合 $u=X/Y, v=Z/Y$ 近大遠小比例 + 物理分流高斯光斑膨脹）+ 預訓練 SegFormer（`nvidia/mit-b0`）+ All-MLP 多尺度融合與 CoordConv 2D 精修解碼器**；提供防全黑 `WeightedBCEDiceLoss`。 |

### 3. 損失函數、訓練穩定機制與最佳權重挑選
* **標準複合損失（`BCEDiceLoss`）**：$L_{\text{total}} = 0.5 \cdot L_{\text{BCEWithLogits}} + 0.5 \cdot L_{\text{Dice}}$。
* **前景加權複合損失（`WeightedBCEDiceLoss`）**：透過 `--pos-weight > 1.0` 啟用（預設權重 `0.35 * BCE(pos_weight) + 0.65 * Dice`），改善遠距小目標或前景稀疏時預測全黑的問題。
* **差異化學習率與梯度裁切**：
  * `v5_2d`、`v5_3d`、`v6` 支援 `get_param_groups()`：預訓練 Encoder 套用 `lr * encoder_lr_scale`，Decoder 使用完整 `lr`，且自動排除 `bias` / `norm` 的 weight decay。
  * Transformer 系列模型（`v4`、`v5_2d`、`v5_3d`、`v6`）自動採用較嚴格梯度裁切上限 `max_grad_norm = 1.0`（CNN 系列為 `5.0`）。
* **最佳權重準則**：每輪結束計算全域驗證集交併比 $\text{IoU} = \frac{TP}{TP + FP + FN}$，刷新紀錄時自動儲存 `best_model.pth`（連同 `model_ver` 與 `config`）。

---

## 五、 核心程式操作說明

### 1. `train.py`（模型訓練與驗證主程式）

#### 常用執行指令
```powershell
# 1. 預設訓練（model_ver=v2, 150 epochs, batch_size=8）
python train.py

# 2. 【推薦】使用最新 v6 (SegFormer) 並依車輛資料夾切分訓練/驗證集
python train.py --model-ver v6 --epochs 150 --batch-size 8 --lr 3e-4 --encoder-lr-scale 0.2 --freeze-stages 1 --pos-weight 4.0 --split-by-car --save-dir checkpoints/v15.1

# 3. 訓練 v5_2d（預訓練 ViT-Tiny + 凍結前 4 層 Block）
python train.py --model-ver v5_2d --epochs 150 --batch-size 8 --lr 1e-4 --encoder-lr-scale 0.1 --freeze-blocks 4 --split-by-car --save-dir checkpoints/v13.1

# 4. 訓練 v3_11（抗雜波解耦 RoI 網路）
python train.py --model-ver v3_11 --epochs 200 --batch-size 8 --split-by-car --save-dir checkpoints/v12.1

# 5. 快速除錯（跑 5 輪檢查配對、座標範圍與顯卡記憶體）
python train.py --model-ver v6 --epochs 5 --batch-size 4
```

#### 完整指令參數表
| 參數名稱 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `--pc-dir` | `.env` 或 `data/point_clouds` | 存放 `car**` 點雲 `.mat` 的根目錄 |
| `--img-dir` | `.env` 或 `data/images` | 存放 X-AnyLabeling 黑白遮罩 `.png` 的資料夾 |
| `--save-dir` | `.env` 或 `checkpoints` | 模型權重、CSV 紀錄與學習曲線圖的儲存資料夾 |
| `--model-ver` | `v2` | 模型版本：`v1` / `v2` / `v3` / `v3_1` / `v3_11` / `v4` / `v5_2d` / `v5_3d` / `v6` |
| `--epochs` | `150` | 總訓練輪數 |
| `--batch-size` | `8` | 批次大小（顯卡記憶體不足可調降為 `4`） |
| `--lr` | `1e-4` | 初始學習率（搭配 `AdamW` 與 `CosineAnnealingLR`） |
| `--weight-decay` | `1e-4` | AdamW 權重衰減係數 |
| `--val-ratio` | `0.2` | 驗證集比例（`0.2` 代表 80% 訓練、20% 驗證） |
| `--split-by-car` | 關閉 | 加上此旗標即依 `car**` 資料夾切分 Train / Val，避免相鄰影格資料洩漏 |
| `--seed` | `42` | 固定隨機種子以確保實驗可復現 |
| `--encoder-lr-scale` | `0.1` | 預訓練 Encoder（`v5_2d` / `v6`）相對於 `--lr` 的學習率倍率 |
| `--freeze-blocks` | `4` | `v5_2d` 凍結前幾層 ViT Block（設 `0` 為全層微調） |
| `--freeze-stages` | `1` | `v6` 凍結 MiT-B0 前幾個 Stage（`0`～`3`，預設 `1`） |
| `--pos-weight` | `0.0` | 前景 BCE 加權；設為 `> 1.0`（如 `4.0`）即改用 `WeightedBCEDiceLoss` |

> **修改體素設定**：若 `train.py` 印出的「點雲實測座標範圍」超出預設值，請修改 `model_v1.py` 頂部的 `DEFAULT_CONFIG`（所有版本皆由 `model_v1.py` 匯入此設定並寫入 checkpoint）。

---

### 2. `predict.py`（點雲推論、視覺化與 CSV 評分輸出）

`predict.py` 會自動從 checkpoint 的 `config["model_ver"]` 判斷並載入對應模型版本（`v1` ～ `v6`），其中 `v5_2d` 與 `v6` 推論時會以 `pretrained=False` 直接載入權重檔，免聯網且啟動更快。

#### 常用執行指令
```powershell
# 1. 互動式執行（啟動後可直接將 .mat 檔或資料夾拖曳進終端機按 Enter）
python predict.py

# 2. 預測單一 .mat 點雲檔並產出「點雲 + 預測結果 + 真值」對照圖
python predict.py -i data/point_clouds/car01/car01_000033.mat --compare

# 3. 使用指定版本權重評估獨立測試集，並自訂輸出資料夾與 CSV 檔名
python predict.py -c checkpoints/v15.1/best_model.pth -i data/test_point_clouds --img-dir data/test_images -o predictions/test_result_v15.1 --csv-path predictions/test_result_v15_1.csv --compare

# 4. 微調二值化門檻（車身偏小調低如 0.35；背景雜訊多調高如 0.65）
python predict.py -i data/point_clouds/car01/car01_000033.mat --threshold 0.4 --compare
```

#### 完整指令參數表
| 參數名稱 | 縮寫 | 預設值 | 說明 |
| :--- | :--- | :--- | :--- |
| `--input` | `-i` | 無（互動輸入） | 要預測的單一 `.mat` 檔案或資料夾路徑 |
| `--checkpoint` | `-c` | `checkpoints/best_model.pth` | 指定載入的模型權重檔路徑（自動辨識模型版本） |
| `--output-dir` | `-o` | `predictions` | 預測結果圖片的輸出資料夾 |
| `--img-dir` | 無 | `data/images` | 真值遮罩資料夾（找到對應檔名即自動計算單張 IoU / Dice / Prec / Rec / Acc） |
| `--threshold` | 無 | 訓練設定（`0.5`） | Sigmoid 機率二值化門檻 |
| `--compare` | 無 | 關閉 | 額外儲存 `*_compare.png`（點雲 XY 俯視圖 + 預測遮罩 + 真值遮罩） |
| `--native-size` | 無 | 關閉 | 維持 `512×256` 原生輸出，不縮放回訓練原圖解析度 |
| `--csv-path` | 無 | `<output-dir>/prediction_scores.csv` | 自訂預測分數 CSV 輸出路徑 |

#### 輸出檔案說明
* `檔名_pred.png`：最終預測的單通道黑白車輛遮罩圖（預設還原至原圖解析度）。
* `檔名_compare.png`（開啟 `--compare` 時產生）：左側為雷達點雲 XY 俯視圖、中間為預測黑白遮罩、右側為真值（無真值時改為雙欄）。
* `prediction_scores.csv`（或 `--csv-path` 指定檔名）：逐筆記錄 `car_folder`、`mat_file`、`pred_file`、`gt_file`、`num_points`、`white_ratio_pct`、`elapsed_ms`、`iou`、`dice`、`precision`、`recall`、`pixel_acc`，並於最末列自動附加 `SUMMARY` 整體平均列，同時於終端機印出平均成績與 FPS。

---

## 六、 輔助視覺化與多版本基準分析工具

### 1. `make_gif.py`（車輛影格 GIF 動畫合成）
將資料夾內同一輛車的預測圖或對照圖依影格編號自然排序後合成無限循環 GIF：
```powershell
# 將預測資料夾內所有對照圖依車號分別做成 GIF
python make_gif.py -i predictions/test_result_v15.1 --filter _compare --duration 300 --width 960

# 只針對單一車輛製作預測遮罩 GIF
python make_gif.py -i predictions/test_result_v15.1 --car car07 --filter _pred
```

### 2. `data_process.py`（多版本形狀指標與 TP/FP/FN 誤差疊圖）
批次彙整各實驗版本的 `test_result_*.csv`，並與 GT 遮罩比對補算幾何合理性指標：
* **形狀指標**：連通破碎塊數（`num_blobs`）、實心度（`solidity`）、外接矩形長寬比（`pred_aspect_ratio`）、質心歐式偏移像素（`centroid_shift_px`）。
* **誤差疊圖**：自動挑選每台車的最差 / 中位數 / 最佳影格，輸出 **綠（TP）/ 紅（FP）/ 藍（FN）** 跨版本比較拼圖與 `all_results_with_shape_metrics.csv`。

### 3. `analysis/precessing/radar_benchmark_analyzer.py`（全自動基準分析與報表）
專案內建完整的多版本（AoA 演算法 × 模型架構）自動化統計、顯著性檢定、高解析度圖表與 Excel 儀表板生成管線，詳細執行方式與欄位規範請參閱 [analysis/precessing/radar_benchmark.md](analysis/precessing/radar_benchmark.md)。

### 4. 實驗版本紀錄（`version_record.txt`）
`version_record.txt` 記錄了 `v1` ～ `v15` 各階段之雷達訊號處理演算法與神經網路對照。自 `v7.4` 起採用統一的 `Capon / SOMP / MUSIC / Bartlett` 四組 AoA 資料順序搭配各模型版本（`v11` 對應 `model_v4`、`v12` 對應 `model_v3.1 / v3.11`、`v13` 對應 `model_v5 (2D)`、`v14` 對應 `model_v5 (3D)`、`v15` 對應 `model_v6`）。

---

## 七、 常見問題排查（FAQ）

1. **`RuntimeError: 有效配對資料不足`**
   * 請確認點雲 `.mat` 位於 `--pc-dir`（或 `.env` 指定目錄）下的 `car**/` 子資料夾，遮罩 `.png` 位於 `--img-dir`，且檔名符合配對規則（如 `car01_000033.mat` 對應 `car01-33.png`）。
2. **`ImportError: ... 需要 timm / transformers 套件`**
   * 使用 `--model-ver v5_2d` 需安裝 `timm`；使用 `--model-ver v6` 需安裝 `transformers`。初次訓練 `v5_2d` 或 `v6` 時需保持網路連線以從 Hugging Face 下載預訓練權重（推論時則免聯網）。
3. **`CUDA out of memory`（顯示卡記憶體不足）**
   * 執行 `train.py` 時將 `--batch-size` 調降為 `4` 或 `2`；若使用 `v3_1` / `v3_11` / `v4` 等較大 3D 模型可優先調小 Batch Size。
4. **預測出的黑白圖整張全黑**
   * 確認訓練時 `Val IoU` 是否已正常收斂；訓練 `v6` 或前景佔比偏小的資料集時，建議加上 `--pos-weight 4.0` 啟用 `WeightedBCEDiceLoss`。
   * 推論時可嘗試在 `predict.py` 加上 `--threshold 0.3` 測試機率響應，並確認輸入點雲的 XYZ 座標是否落在 `model_v1.py` 的 `DEFAULT_CONFIG` 體素範圍內。

---

## 八、 授權與學術用途聲明（License & Academic Use Only）

* **僅限學術與非商業用途**：本儲存庫內所有內容（包含 Python 深度學習程式碼、MATLAB 雷達訊號處理腳本 [`matlab/plot_carandpointcloud_v3.m`](matlab/plot_carandpointcloud_v3.m) 與基準分析工具）**僅供非商業學術研究與教學使用**，未經授權不得用於任何商業用途。詳見 [LICENSE](LICENSE)。
* **資料與權重說明**：原始毫米波雷達 ADC 資料、點雲 `.mat` 資料集與訓練後模型權重檔不包含於本公開儲存庫中；使用者可依本說明之格式規範套用自有資料進行學術實驗。
* **第三方模型授權**：`model_v5.py` 與 `model_v6.py` 所呼叫之第三方預訓練骨幹（如 `timm` ViT 與 `nvidia/mit-b0` SegFormer）仍受其各自原始授權條款（包含 NVIDIA 非商業研究授權）規範。
