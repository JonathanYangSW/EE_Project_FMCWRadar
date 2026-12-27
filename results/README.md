# 實驗成果展示與基準數據（Results Showcase & Benchmark Data）

本資料夾彙整本專案於 **3 台完全未見測試車（`car07`、`car16`、`car37`，共 41 幀獨立測試影格）** 上之標準化跨演算法基準評估結果，涵蓋 **34 組實驗（1,394 幀推論評估，含完整 `4 AoA × 8 Model = 32` 組平衡交叉矩陣與 2 組純 3D ViT 消融實驗）**。

> **資料說明**：本資料夾僅公開基準統計數據（CSV）、分析圖表（PNG）與純點雲／黑白遮罩動態對照動畫（GIF），不含原始雷達 ADC 資料或任何原始光學現場照片；所有內容**僅供非商業學術研究與教學參考**（詳見 [`LICENSE`](../LICENSE)）。

---

## 一、 動態推論成果展示（GIF 動畫）

以下動畫皆由獨立測試集生成，每一幀由左至右依序為：**3D 雷達點雲 XY 俯視圖**、**模型預測 2D 車輛黑白遮罩**、**Ground Truth 真值遮罩**。

### 1. `v15_2`（SOMP + `model_v6` 針孔透視投影 SegFormer，平均 IoU = `0.6214`）

| 測試車 `car07`（中距離標準車） | 測試車 `car16`（遠距小型目標） | 測試車 `car37`（動態轉向與大視角變化） |
| :---: | :---: | :---: |
| ![v15_2 car07](gifs/v15_2_SOMP_Model6_car07.gif) | ![v15_2 car16](gifs/v15_2_SOMP_Model6_car16.gif) | ![v15_2 car37](gifs/v15_2_SOMP_Model6_car37.gif) |

### 2. `v8_2`（SOMP + `model_v2` 輕量化 DSConv3d + DepthCollapse Attention，平均 IoU = `0.6200`）

| 測試車 `car07` | 測試車 `car37` |
| :---: | :---: |
| ![v8_2 car07](gifs/v8_2_SOMP_Model2_car07.gif) | ![v8_2 car37](gifs/v8_2_SOMP_Model2_car37.gif) |

---

## 二、 核心量化數據與排行榜

完整 34 組實驗數據表請見：[`benchmark_summary_34runs.csv`](benchmark_summary_34runs.csv)

### 1. 單組實驗 Top-10 排行榜（41 幀未見測試集平均）

| 排名 | 實驗版本 | 前端 AoA 演算法 | 後端模型架構 | Mean IoU | Mean Dice | Precision | Recall | 質心偏移 (px) | 實心度 (Solidity) | 平均點數/幀 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`v13_2`** | SOMP (Top-25%) | `model_v5_2d` (ViT-Tiny) | **0.6332** | 0.7593 | 0.7068 | 0.8416 | 84.3 | 0.9603 | 66.5 |
| 2 | **`v15_3`** | MUSIC (Top-10%) | `model_v6` (SegFormer) | **0.6320** | **0.7599** | 0.7301 | 0.8022 | 80.0 | 0.9540 | 289.5 |
| 3 | **`v11_2`** | SOMP (Top-25%) | `model_v4` (Hybrid Trans.) | **0.6309** | 0.7590 | 0.7543 | 0.7693 | 83.5 | 0.9750 | 66.5 |
| 4 | **`v9_2`** | MUSIC (Top-10%) | `model_v2` (DSConv3d+Attn) | **0.6255** | 0.7557 | 0.7396 | 0.7804 | 80.5 | 0.9631 | 289.5 |
| 5 | **`v13_1`** | Capon (Top-10%) | `model_v5_2d` (ViT-Tiny) | **0.6250** | 0.7394 | **0.7933** | 0.7476 | **75.7** | 0.8972 | 292.0 |
| 6 | **`v15_2`** | SOMP (Top-25%) | `model_v6` (SegFormer) | **0.6214** | 0.7446 | 0.7283 | 0.7665 | 92.2 | 0.9504 | 66.5 |
| 7 | **`v8_2`** | SOMP (Top-25%) | `model_v2` (DSConv3d+Attn) | **0.6200** | 0.7486 | 0.7435 | 0.7594 | 90.8 | 0.9596 | 66.5 |
| 8 | **`v7_42`** | Capon (Top-10%) | `model_v2` (DSConv3d+Attn) | **0.6169** | 0.7420 | 0.7550 | 0.7343 | 84.0 | 0.9551 | 292.0 |
| 9 | **`v10_2`** | Bartlett (Top-10%) | `model_v2` (DSConv3d+Attn) | **0.6119** | 0.7396 | 0.7308 | 0.7579 | 86.9 | 0.9612 | 290.8 |
| 10 | **`v8_3`** | SOMP (Top-25%) | `model_v3` (Decoupled STN) | **0.6085** | 0.7475 | 0.7185 | 0.7855 | 84.7 | **0.9776** | 66.5 |

### 2. 前端 AoA 演算法橫向比較（跨 8 種平衡模型，每法 328 幀）

| 前端 AoA 演算法 | 平均點數 / 幀 | 跨 8 模型平均 IoU | 核心觀察 |
| :--- | :---: | :---: | :--- |
| **SOMP (Top-25%)** | **66.5** | **0.6115** | **以約 1/4 點數顯著勝出**，驗證「高訊噪比（SNR）優於高點數密度」。 |
| **MUSIC (Top-10%)** | 289.5 | 0.5787 | 子空間超解析，搭配強後端（`model_v6` / `model_v2`）表現亮眼。 |
| **Capon (Top-10%)** | 292.0 | 0.5712 | 對角載入 MVDR，旁瓣抑制平衡、表現中上。 |
| **Bartlett (Top-10%)** | 290.8 | 0.5654 | 運算最快，但主瓣較寬導致邊界擴散雜訊較多。 |

### 3. 後端深度網路架構橫向比較（跨 4 種 AoA，每模型 164 幀）

| 模型架構 | 跨 4 種 AoA 平均 IoU | 核心設計與表現特徵 |
| :--- | :---: | :--- |
| **`model_v2`** | **0.6186** | **通用穩健冠軍**：輕量 3D 深度可分離卷積 + 深度摺疊注意力，跨 4 種 AoA 標準差最小且推論最快。 |
| **`model_v6`** | **0.6152** | **透視幾何最穩健**：針孔透視投影 + 預訓練 SegFormer (`nvidia/mit-b0`)，**唯一在四種 AoA 全數突破 0.60 IoU**（`0.6013`～`0.6320`）。 |
| **`model_v5_2d`** | **0.6039** | 預訓練 ViT-Tiny 創下全場最高單組峰值（`v13_2` 達 `0.6332`），但於高雜訊 MUSIC/Bartlett 下滑較明顯。 |
| **`model_v4`** | 0.5836 | Hybrid 3D SparseCoord CNN + Transformer，於 SOMP 高 SNR 點雲下達 `0.6309`。 |
| **`model_v3`** | 0.5795 | 位置與形狀解耦 STN，形狀實心度極高（> 0.97）。 |
| **`model_v1`** | 0.5628 | 基礎 3D CNN + 全連接橋接基準模型。 |
| **`model_v3_1` / `v3_11`** | 0.5471 / 0.5428 | 3D 質心裁切與 FiLM 調變，於小資料集跨車泛化時對質心定位誤差較敏感。 |

---

## 三、 最新 34 組實驗分析圖表與誤差疊圖（含完整 `v13` 與 `v15`）

### 1. 版本演進與全 34 組標準化實驗完整排名
![Version Progression and 34-Run Ranking](charts/01_version_progression_and_32_ranking.png)

### 2. `4 AoA × 8 Model` 熱力矩陣、質心偏移與二因子變異數分解
![AoA x Model Heatmap and ANOVA](charts/02_aoa_x_model_4x7_heatmap_and_anova.png)

### 3. 前端 AoA 統計檢定與多代模型架構比較

| 前端四種 AoA 演算法統計比較 | 九種深度神經網路架構綜合比較 |
| :---: | :---: |
| ![AoA Statistical Comparison](charts/03_aoa_statistical_comparison_7models.png) | ![Model Architecture Comparison](charts/04_model_architecture_comparison_all9.png) |

### 4. 誤差歸因分析與訓練收斂動態
實驗顯示超過 98% 的測試影格皆能生成單一完整的車身輪廓（平均實心度 > 0.95），主要 IoU 損失並非來自車身破碎，而是來自雷達與光學相機間缺乏外參標定板所殘留之空間質心偏移（約 75～110 px）：

![Error Attribution and Training Dynamics](charts/05_error_attribution_and_training_dynamics.png)

### 5. 跨版本 TP / FP / FN 誤差疊圖（綠 = TP、紅 = FP、藍 = FN）
![Visual TP/FP/FN Overlays v7.4 to v15](charts/06_visual_tp_fp_fn_overlays_v74_to_v15.png)

| 測試車 `car07`（全 34 組） | 測試車 `car16`（遠距小車，全 34 組） | 測試車 `car37`（全 34 組） |
| :---: | :---: | :---: |
| ![compare car07](charts/compare_car07.png) | ![compare car16](charts/compare_car16.png) | ![compare car37](charts/compare_car37.png) |
