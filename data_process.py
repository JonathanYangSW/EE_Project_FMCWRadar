from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================= 請修改成你的雲端硬碟路徑 =================
# 1. 各版本資料夾的母目錄（假設每個版本內含 test_result_*.csv 與對應 pred 圖片）
EXP_ROOT = Path("/content/drive/MyDrive/你的實驗資料夾")
# 2. Ground Truth 黑白遮罩所在資料夾
GT_ROOT  = Path("/content/drive/MyDrive/你的GT遮罩資料夾")
# 3. 濃縮輸出資料夾（跑完只需上傳這裡面的檔案給我）
OUT_DIR  = Path("/content/drive/MyDrive/for_gemini_review")
OUT_DIR.mkdir(parents=True, exist_ok=True)
# ============================================================

def shape_sanity_metrics(pred_bin, gt_bin):
    """計算幾何合理性指標：破碎塊數、實心度、長寬比與質心偏移(px)"""
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)
    blobs = num_labels - 1  # 扣除背景

    contours, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return blobs, 0.0, 0.0, np.nan

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    solidity = area / hull_area if hull_area > 0 else 0.0
    _, _, w, h = cv2.boundingRect(largest)
    pred_ar = w / max(h, 1)

    # 計算預測與 GT 的質心歐式距離 (pixels)
    py, px = np.where(pred_bin > 0)
    gy, gx = np.where(gt_bin > 0)
    if len(px) > 0 and len(gx) > 0:
        shift_px = float(np.hypot(px.mean() - gx.mean(), py.mean() - gy.mean()))
    else:
        shift_px = np.nan
    return blobs, round(solidity, 3), round(pred_ar, 3), round(shift_px, 1)

def make_overlay(pred_bin, gt_bin):
    """建立 TP(綠) / FP(紅) / FN(藍) 彩色誤差疊圖"""
    p = pred_bin > 0
    g = gt_bin > 0
    rgb = np.zeros((*p.shape, 3), dtype=np.uint8)
    rgb[p & g]  = [40, 210, 80]   # TP: 綠 (預測正確)
    rgb[p & ~g] = [235, 65, 65]   # FP: 紅 (多預測/溢位)
    rgb[~p & g] = [65, 145, 245]  # FN: 藍 (漏檢/缺角)
    return rgb

# 步驟 A：遞迴找出所有 test_result_*.csv 並補算形狀指標
csv_files = sorted(EXP_ROOT.rglob("test_result_*.csv"))
print(f"找到 {len(csv_files)} 份 CSV")

all_rows = []
pred_lookup = {}  # (version, pred_file) -> Path

for csv_path in csv_files:
    ver = csv_path.stem.replace("test_result_", "")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = df[df["car_folder"] != "SUMMARY"].copy()
    df.insert(0, "version", ver)

    # 建立該版本的預測圖索引
    img_map = {p.name: p for p in csv_path.parent.rglob("*.png")}
    blobs_list, sol_list, ar_list, shift_list = [], [], [], []

    for _, row in df.iterrows():
        p_path = img_map.get(str(row["pred_file"]))
        g_candidates = list(GT_ROOT.rglob(str(row["gt_file"])))
        g_path = g_candidates[0] if g_candidates else None

        if p_path and g_path:
            pred_lookup[(ver, row["pred_file"])] = (p_path, g_path)
            p_img = cv2.imread(str(p_path), cv2.IMREAD_GRAYSCALE)
            g_img = cv2.imread(str(g_path), cv2.IMREAD_GRAYSCALE)
            if p_img.shape != g_img.shape:
                g_img = cv2.resize(g_img, (p_img.shape[1], p_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            _, p_bin = cv2.threshold(p_img, 127, 255, cv2.THRESH_BINARY)
            _, g_bin = cv2.threshold(g_img, 127, 255, cv2.THRESH_BINARY)
            b, s, ar, sh = shape_sanity_metrics(p_bin, g_bin)
        else:
            b, s, ar, sh = np.nan, np.nan, np.nan, np.nan

        blobs_list.append(b); sol_list.append(s); ar_list.append(ar); shift_list.append(sh)

    df["num_blobs"] = blobs_list
    df["solidity"] = sol_list
    df["pred_aspect_ratio"] = ar_list
    df["centroid_shift_px"] = shift_list
    all_rows.append(df)

merged = pd.concat(all_rows, ignore_index=True)
merged.to_csv(OUT_DIR / "all_results_with_shape_metrics.csv", index=False, encoding="utf-8-sig")
print("已輸出合併總表：", OUT_DIR / "all_results_with_shape_metrics.csv")

# 步驟 B：挑出 Mean IoU 前 8 名版本，針對每台車的代表幀＋最差幀產出拼圖
top_versions = merged.groupby("version")["iou"].mean().sort_values(ascending=False).head(8).index.tolist()
frame_mean = merged[merged["version"].isin(top_versions)].groupby(["car_folder", "pred_file", "gt_file"])["iou"].mean().reset_index()

# 每台車各挑 3 幀：最差(抓變形)、中位數(看常態)、最佳(看上限)
selected = []
for car, grp in frame_mean.groupby("car_folder"):
    grp_s = grp.sort_values("iou")
    picks = [grp_s.iloc[0], grp_s.iloc[len(grp_s)//2], grp_s.iloc[-1]]
    tags = ["Worst", "Median", "Best"]
    for r, tag in zip(picks, tags):
        selected.append((car, tag, r["pred_file"], r["gt_file"]))

# 依車型各存 1 張對照大圖（3 車 = 3 張 PNG）
for car in sorted(frame_mean["car_folder"].unique()):
    car_picks = [s for s in selected if s[0] == car]
    n_rows = len(car_picks)
    n_cols = len(top_versions)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.8, n_rows * 2.2), dpi=160)
    if n_rows == 1: axes = np.expand_dims(axes, 0)

    for r_idx, (_, tag, p_name, g_name) in enumerate(car_picks):
        for c_idx, ver in enumerate(top_versions):
            ax = axes[r_idx, c_idx]
            pair = pred_lookup.get((ver, p_name))
            sub = merged[(merged["version"] == ver) & (merged["pred_file"] == p_name)].iloc[0]
            if pair:
                p_img = cv2.imread(str(pair[0]), cv2.IMREAD_GRAYSCALE)
                g_img = cv2.imread(str(pair[1]), cv2.IMREAD_GRAYSCALE)
                if p_img.shape != g_img.shape:
                    g_img = cv2.resize(g_img, (p_img.shape[1], p_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                ov = make_overlay((p_img > 127).astype(np.uint8)*255, (g_img > 127).astype(np.uint8)*255)
                ax.imshow(ov)
            ax.set_title(f"{ver}\nIoU={sub['iou']:.2f} | B={int(sub['num_blobs']) if pd.notna(sub['num_blobs']) else '-'}", fontsize=8)
            if c_idx == 0:
                ax.set_ylabel(f"{tag}\n{p_name.replace('_pred.png','')}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"{car} Multi-Version Overlay (Green=TP, Red=FP, Blue=FN)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_png = OUT_DIR / f"compare_{car}_top{n_cols}.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    print("已輸出對照圖：", out_png)