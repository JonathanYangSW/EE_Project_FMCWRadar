# MATLAB 77 GHz 級聯毫米波雷達訊號處理模組 (`plot_carandpointcloud_v3.m`)

本資料夾包含本專案前端雷達訊號處理之最終版本腳本 [`plot_carandpointcloud_v3.m`](plot_carandpointcloud_v3.m)，用於將 **TI AWR2243 四晶片級聯雷達（12 TX × 16 RX = 192 虛擬通道）** 所量測之原始複數 ADC 資料（`adc_*.mat`）解算為 3D 點雲（`.mat`），並同步產出 3D 視覺化圖（`.png`）與動態影格動畫（`.gif`），作為後端 Python 深度學習模型（`train.py` / `predict.py`）之標準輸入。

> **授權聲明**：本資料夾內之 MATLAB 程式碼與文件**僅供非商業學術研究與教學用途使用**，詳見專案根目錄 [`LICENSE`](../LICENSE)。

---

## 一、 MATLAB 版本與 Toolbox 需求

| 項目 | 需求規格 | 說明 |
| :--- | :--- | :--- |
| **最低 MATLAB 版本** | **R2020a** | 腳本使用 `exportgraphics()`（R2020a 新增）與 `tiledlayout()` / `nexttile()`（R2019b 新增）進行高解析度圖表輸出。 |
| **建議 MATLAB 版本** | **R2022a ～ R2024b** | 經過完整測試，繪圖與矩陣運算效能最穩定（註：R2022a 起 `caxis` 仍可相容執行，亦可視需求改為 `clim`）。 |
| **Image Processing Toolbox** | **建議安裝（選用）** | 僅在 `INCLUDE_SCENE_PHOTO = true` 時呼叫 `imshow()` 並排顯示現場照片。若未安裝此 Toolbox，將 `INCLUDE_SCENE_PHOTO` 設為 `false` 即可**僅使用基礎 MATLAB** 完整執行點雲解算與輸出。 |
| **其他 Toolbox** | **不需要** | 腳本內之 FFT、SVD、Cholesky、Capon、SOMP、MUSIC、Bartlett 與 MAD 統計皆以純核心 MATLAB 實作，無須安裝 Signal Processing Toolbox 或 Phased Array System Toolbox。 |

---

## 二、 資料儲存位置與目錄結構

請先將原始雷達 ADC 資料放置於 `matlab/raw_data/`（或於腳本中自訂 `rootFolder` 指向你的資料位置）。程式執行後會自動將 `.mat` 點雲輸出至專案根目錄的 `../data/point_clouds/`，可直接銜接 `train.py`：

```text
專案根目錄/
├── data/
│   ├── point_clouds/                  # 【預設 .mat 輸出位置】outMatRoot（供 Python train.py 讀取）
│   │   ├── car01/
│   │   │   ├── car01_000033.mat
│   │   │   └── ...
│   │   └── car02/
│   └── point_clouds_gif/              # 【預設 .gif 輸出位置】outGifRoot
│       ├── car01_CAPON_DOPP_TOP10.gif
│       └── ...
└── matlab/
    ├── README.md                      # 本說明文件
    ├── plot_carandpointcloud_v3.m     # MATLAB 最終版主腳本
    └── raw_data/                      # 【預設輸入位置】rootFolder（不納入 Git 版控）
        ├── 20250827_car01/            # 車輛資料夾（名稱須包含 car + 數字，如 car01）
        │   ├── adc_000033.mat         # 單幀原始 ADC 檔（內含 adcData，尺寸 [256 x 64 x 16 x 12]）
        │   ├── adc_000034.mat
        │   └── ...
        ├── 20250827_car02/
        └── images/                    # 【選用】現場照片或遮罩圖（供視覺化並排對照與自動寫入 meta.img_name）
            ├── car01-33.jpg           # 支援 carXX-N.jpg / .png 或補零格式 carXX-000033.jpg / .png
            └── ...
```

### 輸入 `adc_*.mat` 規格要求
- 檔名須符合 `adc_<數字>.mat`（例如 `adc_000033.mat`）。
- 檔案內部須包含複數四維陣列變數 `adcData`，維度固定為 **`[256, 64, 16, 12]`**，依序對應 `[numADCSample, numChirps, numRX, numTX]`。

---

## 三、 執行前在 MATLAB 中需要修改的參數

開啟 [`plot_carandpointcloud_v3.m`](plot_carandpointcloud_v3.m)，所有需要調整的參數皆集中在**第 1 節（第 34～82 行）**：

### 1. 路徑設定（必改）
```matlab
rootFolder = fullfile('.', 'raw_data');                  % 改為存放 *car* 原始 ADC 資料夾的母目錄
outPngRoot = fullfile(rootFolder, 'images');             % 3D 點雲圖 (.png) 輸出根目錄
outMatRoot = fullfile('..', 'data', 'point_clouds');     % 點雲檔 (.mat) 輸出目錄（對接 Python）
outGifRoot = fullfile('..', 'data', 'point_clouds_gif'); % 動畫 (.gif) 輸出目錄
```

### 2. AoA 演算法與篩選比例（依實驗需求修改）
| 參數變數 | 預設值 | 說明與建議修改值 |
| :--- | :--- | :--- |
| `AOA_METHOD` | `'BARTLETT'` | 角度估計演算法，可切換 `'CAPON'`、`'OMP'`（即 SOMP）、`'MUSIC'`、`'BARTLETT'`。 |
| `TOP_POINT_RATIO` | `0.10` | 線性功率域保留前 $P\%$ 強點：<br>• `CAPON` / `MUSIC` / `BARTLETT`：建議 **`0.10`**（前 10%）<br>• `OMP`（SOMP）：因候選點較精簡，建議調高為 **`0.25`**（前 25%） |
| `doppCfg.enableMtiNotch` | `true` | 是否濾除零都卜勒靜態背景雜波；**若量測對象為靜止車輛，請務必改為 `false`**。 |
| `RANGE_MIN_M` / `RANGE_MAX_M` | `4.0` / `15.0` | 物理觀測距離範圍（位於第 3 節）；若要涵蓋全距離 `0 ~ 15.19 m`，可設為 `0` 與 `inf`。 |

### 3. 輸出控制開關（依需求調整）
| 參數變數 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `SAVE_MAT` | `true` | 是否輸出供 Python 訓練用之 `.mat` 點雲檔。 |
| `SAVE_PNG` | `true` | 是否輸出單幀 3D 點雲圖 `.png`（大量跑資料時設 `false` 可大幅加速）。 |
| `SAVE_GIF` | `true` | 是否為每台車合成 `.gif` 動畫（無需預覽動畫時可設 `false` 節省時間）。 |
| `INCLUDE_SCENE_PHOTO` | `true` | 輸出 PNG/GIF 時是否右側並排現場照片；**若未安裝 Image Processing Toolbox 或沒有現場照片，請設為 `false`**。 |
| `EXPORT_5D_VELOCITY` | `false` | `false` 時 `storedata` 維持 `(N, 4)` 相容目前 `train.py`；若未來擴充速度通道可改 `true`。 |

---

## 四、 使用方法（步驟指南）

1. **啟動 MATLAB**（R2020a 以上），將目前工作資料夾（Current Folder）切換至本專案的 `matlab/` 目錄。
2. **準備原始資料**：將包含 `adc_*.mat` 的車輛資料夾（名稱須含 `car` 與編號，如 `20250827_car01`）放入 `matlab/raw_data/`，或在腳本第 1 節修改 `rootFolder` 指向實際路徑。
3. **確認第 1 節參數**：設定好 `AOA_METHOD`、`TOP_POINT_RATIO`、`outMatRoot` 與輸出開關後存檔。
4. **執行腳本**：在 MATLAB Command Window 輸入：
   ```matlab
   plot_carandpointcloud_v3
   ```
5. **互動式選擇要處理的車輛資料夾**：程式會列出偵測到的所有 `*car*` 資料夾並等待輸入：
   - 輸入 `0`：一次批次處理全部車輛資料夾
   - 輸入 `1`（或直接按 Enter）：只處理第 1 組資料夾
   - 輸入 `[1 3 5]`：複選處理第 1、3、5 組資料夾
6. **檢查輸出與銜接 Python 訓練**：
   - 執行完成後，終端機將印出總處理幀數與 `.mat` / `.png` / `.gif` 輸出路徑。
   - 接著即可回到專案根目錄，直接透過 `python train.py --pc-dir data/point_clouds ...` 進行深度學習訓練。

---

## 五、 輸出 `.mat` 檔案欄位規格

每個輸出檔案（例如 `car01_000033.mat`）皆以 `-v7` 格式儲存，確保 Python `scipy.io.loadmat` 可直接高速讀取，內部包含以下變數：

| 變數名稱 | 型態 / 維度 | 說明 |
| :--- | :--- | :--- |
| `storedata` / `points` | `single (N, 4)` | 預設輸出 `[X, Y, Z, Power_dB]`（公尺 / dB）；若 `EXPORT_5D_VELOCITY = true` 則為 `(N, 5)`。 |
| `points_5d` | `single (N, 5)` | 完整 5D 點雲 `[X, Y, Z, Power_dB, Velocity_mps]`。 |
| `velocity` | `single (N, 1)` | 各散射點之徑向速度估計值（單位：`m/s`）。 |
| `meta` | `struct` | 紀錄 `car_tag`、`frame_num`、`mat_name`、`img_name`、`aoa_method`、`top_point_ratio`、`n_range_bins`、`n_inlier_dopp`、`med_dopp_bin`、`n_raw_points`、`n_vel_inlier_pts`。 |

---

## 六、 常見問題排查（FAQ）

1. **`在 ...\raw_data 中找不到任何名稱包含 car 的資料夾！`**
   - 請確認 `rootFolder` 路徑正確，且其下的車輛子資料夾名稱包含 `car`（例如 `car01` 或 `20250827_car01`）。
2. **`Unrecognized function or variable 'imshow'`**
   - 代表目前 MATLAB 未安裝 **Image Processing Toolbox**。將第 1 節的 `INCLUDE_SCENE_PHOTO` 改為 `false` 即可繞過此錯誤並正常產出點雲與 `.mat`。
3. **`Unrecognized function or variable 'exportgraphics'` 或 `'tiledlayout'`**
   - 代表 MATLAB 版本低於 **R2020a**，請升級至 MATLAB R2020a 以上版本（建議 R2022a～R2024b）。
4. **點雲點數過少或目標消失**
   - 若量測對象為靜止車輛，請將 `doppCfg.enableMtiNotch` 改為 `false`；若使用 `OMP`，請將 `TOP_POINT_RATIO` 調高至 `0.20`～`0.25`。
