#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radar 3D-to-2D Benchmark Analyzer & Auto-Charting Pipeline
==========================================================
一鍵將推論輸出之測試結果 CSV（單一合併檔，或整個 prediction/ 資料夾）自動轉換為：
  1. 9 張論文級高解析度 PNG 圖表（嚴格依版本順序、AoA 順序與模型順序排列）
  2. 完整量化與統計檢定報告（analysis_report.md，含配對 Wilcoxon 檢定與二因子變異數歸因）
  3. 動態公式化 Excel 儀表板活頁簿（radar_benchmark_analysis.xlsx，內建公式與圖表）

使用範例
--------
1) 直接讀取已合併的 CSV：
   python radar_benchmark_analyzer.py --csv all_results_with_shape_metrics.csv --out ./analysis_out

2) 直接掃描 prediction/ 資料夾（自動合併所有 test_result_*.csv）＋ test_img/ 計算形狀偏移指標：
   python radar_benchmark_analyzer.py --pred-dir ./prediction --gt-dir ./test_img --out ./analysis_out

3) 未來新增版本或新模型時，只需修改下方的 EXPERIMENT_MAPPING（或提供外部 --config mapping.csv）：
   python radar_benchmark_analyzer.py --csv new_merged.csv --config my_mapping.csv --out ./analysis_out

套件需求
--------
pip install pandas numpy matplotlib seaborn scipy openpyxl opencv-python
（註：若只讀已含形狀指標的 CSV，不需要安裝 opencv-python；若省略 Excel 輸出，可加 --no-excel）
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# 1. 實驗版本設定區（未來新增實驗時，只需在此擴充或改用 --config mapping.csv）
# ============================================================================
# AoA 訊號處理顯示順序
AOA_ORDER: List[str] = ["Capon", "SOMP", "MUSIC", "Bartlett"]

# 神經網路模型顯示順序（未來若加入 Model 4.1 SegFormer、U-Net 等，直接加在後方即可）
MODEL_ORDER: List[str] = ["Model 1", "Model 2", "Model 3", "Model 3.1", "Model 3.11", "Model 4"]

# 版本名稱 -> (AoA 演算法, 神經網路模型) 對應表；鍵的排列順序即為嚴格版本顯示順序
EXPERIMENT_MAPPING: Dict[str, Tuple[str, str]] = {
    "v7_41": ("Capon",    "Model 1"),
    "v7_42": ("Capon",    "Model 2"),
    "v7_43": ("Capon",    "Model 3"),
    "v7_44": ("Capon",    "Model 3.1"),
    "v8_1":  ("SOMP",     "Model 1"),
    "v8_2":  ("SOMP",     "Model 2"),
    "v8_3":  ("SOMP",     "Model 3"),
    "v8_4":  ("SOMP",     "Model 3.1"),
    "v9_1":  ("MUSIC",    "Model 1"),
    "v9_2":  ("MUSIC",    "Model 2"),
    "v9_3":  ("MUSIC",    "Model 3"),
    "v9_4":  ("MUSIC",    "Model 3.1"),
    "v10_1": ("Bartlett", "Model 1"),
    "v10_2": ("Bartlett", "Model 2"),
    "v10_3": ("Bartlett", "Model 3"),
    "v10_4": ("Bartlett", "Model 3.1"),
    "v11_1": ("Capon",    "Model 4"),
    "v11_2": ("SOMP",     "Model 4"),
    "v11_3": ("MUSIC",    "Model 4"),
    "v11_4": ("Bartlett", "Model 4"),
    "v12_1": ("Capon",    "Model 3.11"),
    "v12_2": ("SOMP",     "Model 3.11"),
    "v12_3": ("MUSIC",    "Model 3.11"),
    "v12_4": ("Bartlett", "Model 3.11"),
}

# 預設調色盤與標記（若未來新增超過預設數量的 AoA 或 Model，會自動補色與補形狀）
BASE_AOA_COLORS = {
    "Capon":    "#F28E2B",
    "SOMP":     "#2E8B57",
    "MUSIC":    "#E15759",
    "Bartlett": "#4E79A7",
}
BASE_AOA_MARKERS = {"Capon": "s", "SOMP": "o", "MUSIC": "^", "Bartlett": "D"}

BASE_MODEL_COLORS = {
    "Model 1":    "#7F7F7F",
    "Model 2":    "#1F77B4",
    "Model 3":    "#2CA02C",
    "Model 3.1":  "#FF7F0E",
    "Model 3.11": "#D62728",
    "Model 4":    "#9467BD",
}
BASE_MODEL_MARKERS = {
    "Model 1": "o", "Model 2": "s", "Model 3": "^",
    "Model 3.1": "v", "Model 3.11": "X", "Model 4": "P",
}
FALLBACK_COLORS = ["#17BECF", "#BCBD22", "#E377C2", "#8C564B", "#393B79", "#637939"]
FALLBACK_MARKERS = ["h", "*", "d", "p", "<", ">"]


# ============================================================================
# 2. 檔名正規化、自然排序與外部設定檔讀取
# ============================================================================
def norm_key(name: str) -> str:
    """將 test_result_v12.1 / test_result_v12_1 統一轉為 v12_1。"""
    s = str(name).lower().strip()
    s = re.sub(r"^test[.\-_\s]*result[.\-_\s]*", "", s)
    s = re.sub(r"[.\-_\s]+", "_", s)
    return s


def compact_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", norm_key(name))


def natural_version_sort_key(ver: str) -> Tuple:
    """自然排序鍵：確保 v7_41 < v8_1 < v9_1 < v10_1 < v11_1 < v12_1 < v13_1。"""
    parts = re.split(r"(\d+)", str(ver))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def load_mapping_config(
    config_csv: Optional[Path],
) -> Tuple[Dict[str, Tuple[str, str]], List[str], List[str], List[str]]:
    """載入版本對應表。若提供外部 config.csv (欄位: version, aoa, model)，將擴充或覆寫預設設定。"""
    mapping = dict(EXPERIMENT_MAPPING)
    aoa_order = list(AOA_ORDER)
    model_order = list(MODEL_ORDER)
    version_order = list(EXPERIMENT_MAPPING.keys())

    if config_csv is not None and config_csv.is_file():
        cfg = pd.read_csv(config_csv, encoding="utf-8-sig")
        cfg.columns = [c.strip().lower() for c in cfg.columns]
        if not {"version", "aoa", "model"}.issubset(cfg.columns):
            raise ValueError("外部 --config CSV 必須包含欄位：version, aoa, model")
        if "display_order" in cfg.columns:
            cfg = cfg.sort_values("display_order")
        elif "order" in cfg.columns:
            cfg = cfg.sort_values("order")

        # 外部設定檔優先作為順序依據
        new_ver_order, new_aoa_order, new_model_order = [], [], []
        for _, r in cfg.iterrows():
            v = norm_key(r["version"])
            a = str(r["aoa"]).strip()
            m = str(r["model"]).strip()
            if not v:
                continue
            mapping[v] = (a, m)
            if v not in new_ver_order:
                new_ver_order.append(v)
            if a and a not in new_aoa_order:
                new_aoa_order.append(a)
            if m and m not in new_model_order:
                new_model_order.append(m)
        # 若外部 config 涵蓋完整版本清單則依其順序；若僅補充新版本則接續排在既有版本後方
        if len(new_ver_order) >= len(version_order):
            version_order = new_ver_order + [v for v in version_order if v not in new_ver_order]
            aoa_order = new_aoa_order + [a for a in aoa_order if a not in new_aoa_order]
            model_order = new_model_order + [m for m in model_order if m not in new_model_order]
        else:
            version_order = version_order + [v for v in new_ver_order if v not in version_order]
            aoa_order = aoa_order + [a for a in new_aoa_order if a not in aoa_order]
            model_order = model_order + [m for m in new_model_order if m not in model_order]

    return mapping, version_order, aoa_order, model_order


def get_palette_and_markers(items: List[str], base_colors: dict, base_markers: dict):
    colors, markers = {}, {}
    fi = 0
    for it in items:
        if it in base_colors:
            colors[it] = base_colors[it]
            markers[it] = base_markers[it]
        else:
            colors[it] = FALLBACK_COLORS[fi % len(FALLBACK_COLORS)]
            markers[it] = FALLBACK_MARKERS[fi % len(FALLBACK_MARKERS)]
            fi += 1
    return colors, markers


# ============================================================================
# 3. 資料讀取模組（支援單一合併 CSV 或直接掃描 prediction/ + test_img/）
# ============================================================================
def _calc_image_shape_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    import cv2

    p_m, g_m = pred_bin > 0, gt_bin > 0
    inter = int(np.logical_and(p_m, g_m).sum())
    union = int(np.logical_or(p_m, g_m).sum())
    recalc_iou = (inter / union) if union > 0 else 0.0

    num_labels, _, _, _ = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)
    blobs = num_labels - 1
    contours, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return recalc_iou, blobs, 0.0, 0.0, np.nan

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    solidity = area / hull_area if hull_area > 0 else 0.0
    _, _, w, h = cv2.boundingRect(largest)
    pred_ar = w / max(h, 1)

    py, px = np.where(p_m)
    gy, gx = np.where(g_m)
    shift_px = float(np.hypot(px.mean() - gx.mean(), py.mean() - gy.mean())) if (len(px) > 0 and len(gx) > 0) else np.nan
    return recalc_iou, blobs, round(solidity, 3), round(pred_ar, 3), round(shift_px, 1)


def load_from_prediction_dir(pred_dir: Path, gt_dir: Optional[Path], out_dir: Path) -> pd.DataFrame:
    """掃描 prediction/ 資料夾內所有結果 CSV，並選擇性配對 test_img/ 計算形狀合理性與偏移指標。"""
    required_cols = {"car_folder", "pred_file", "iou"}
    csv_files = [p for p in sorted(pred_dir.glob("*.csv")) if p.is_file()]
    if not csv_files:
        # 若根目錄無 CSV，改為遞迴搜尋
        csv_files = [p for p in sorted(pred_dir.rglob("*.csv")) if p.is_file()]

    use_images = gt_dir is not None and gt_dir.is_dir()
    gt_map: Dict[str, Path] = {}
    dir_by_norm: Dict[str, Path] = {}
    dir_by_compact: Dict[str, Path] = {}

    if use_images:
        import cv2  # noqa: F401
        gt_map = {
            p.name: p for p in gt_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
        }
        sub_dirs = [d for d in sorted(pred_dir.iterdir()) if d.is_dir() and d.resolve() != out_dir.resolve()]
        dir_by_norm = {norm_key(d.name): d for d in sub_dirs}
        dir_by_compact = {compact_key(d.name): d for d in sub_dirs}
        print(f"[掃描] 載入 GT 遮罩 {len(gt_map)} 張，偵測到圖片子資料夾 {len(sub_dirs)} 個")

    all_rows, audit_logs = [], []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except Exception as e:
            print(f"[略過] 無法讀取 {csv_path.name}: {e}")
            continue
        if not required_cols.issubset(df.columns):
            continue

        ver = norm_key(csv_path.stem)
        df = df[df["car_folder"].astype(str) != "SUMMARY"].copy()
        for col in ["num_points", "white_ratio_pct", "elapsed_ms", "iou", "dice", "precision", "recall", "pixel_acc"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df.insert(0, "version", ver)

        folder_name = "-"
        pred_hit, gt_hit = 0, 0
        iou_diffs: List[float] = []

        if use_images:
            import cv2
            img_dir = dir_by_norm.get(ver) or dir_by_compact.get(compact_key(csv_path.stem))
            if img_dir is None and csv_path.parent != pred_dir:
                img_dir = csv_path.parent
            if img_dir is not None:
                folder_name = img_dir.name
                img_map = {p.name: p for p in img_dir.rglob("*.png") if not p.name.endswith("_compare.png")}
            else:
                folder_name = "NOT_FOUND"
                img_map = {}

            blobs_l, sol_l, ar_l, shift_l = [], [], [], []
            for _, row in df.iterrows():
                pp = img_map.get(str(row["pred_file"]))
                gp = gt_map.get(str(row.get("gt_file", "")))
                if pp:
                    pred_hit += 1
                if gp:
                    gt_hit += 1
                if pp and gp:
                    pi = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
                    gi = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
                    if pi is not None and gi is not None:
                        if pi.shape != gi.shape:
                            gi = cv2.resize(gi, (pi.shape[1], pi.shape[0]), interpolation=cv2.INTER_NEAREST)
                        _, pb = cv2.threshold(pi, 127, 255, cv2.THRESH_BINARY)
                        _, gb = cv2.threshold(gi, 127, 255, cv2.THRESH_BINARY)
                        r_iou, b, s, ar, sh = _calc_image_shape_metrics(pb, gb)
                        if pd.notna(row["iou"]):
                            iou_diffs.append(abs(r_iou - float(row["iou"])))
                    else:
                        b, s, ar, sh = np.nan, np.nan, np.nan, np.nan
                else:
                    b, s, ar, sh = np.nan, np.nan, np.nan, np.nan
                blobs_l.append(b); sol_l.append(s); ar_l.append(ar); shift_l.append(sh)

            df["num_blobs"] = blobs_l
            df["solidity"] = sol_l
            df["pred_aspect_ratio"] = ar_l
            df["centroid_shift_px"] = shift_l

        all_rows.append(df)
        audit_logs.append({
            "version": ver,
            "csv_file": csv_path.name,
            "matched_folder": folder_name,
            "frames": len(df),
            "pred_ok": pred_hit if use_images else "-",
            "gt_ok": gt_hit if use_images else "-",
            "mean_iou": round(float(df["iou"].mean()), 4),
            "mean_iou_diff": round(float(np.mean(iou_diffs)), 4) if iou_diffs else np.nan,
        })

    if not all_rows:
        raise RuntimeError(f"在 {pred_dir} 找不到任何包含 {required_cols} 欄位的測試 CSV。")

    merged = pd.concat(all_rows, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "all_results_with_shape_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit_logs).sort_values("mean_iou", ascending=False).to_csv(
        out_dir / "scan_audit_summary.csv", index=False, encoding="utf-8-sig"
    )
    print(f"[合併] 已匯出 {len(audit_logs)} 組版本、共 {len(merged)} 筆影格至 {out_dir / 'all_results_with_shape_metrics.csv'}")
    return merged


def load_merged_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "version" not in df.columns and "source_file" in df.columns:
        df = df.rename(columns={"source_file": "version"})
    if "version" not in df.columns:
        df.insert(0, "version", norm_key(csv_path.stem))
    else:
        df["version"] = df["version"].apply(norm_key)
    df = df[df["car_folder"].astype(str) != "SUMMARY"].copy()
    num_cols = [
        "num_points", "white_ratio_pct", "elapsed_ms", "iou", "dice",
        "precision", "recall", "pixel_acc", "num_blobs", "solidity",
        "pred_aspect_ratio", "centroid_shift_px",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


# ============================================================================
# 4. 彙總統計與統計檢定引擎
# ============================================================================
def prepare_dataset(
    df: pd.DataFrame,
    mapping: Dict[str, Tuple[str, str]],
    pref_ver_order: List[str],
    pref_aoa_order: List[str],
    pref_model_order: List[str],
):
    present_versions = list(df["version"].unique())
    # 嚴格版本順序：先照設定表順序，未列出的新版本則依自然編號順序附在後方
    ver_order = [v for v in pref_ver_order if v in present_versions]
    extra_vers = sorted([v for v in present_versions if v not in ver_order], key=natural_version_sort_key)
    ver_order.extend(extra_vers)

    if extra_vers:
        print(f"[提醒] 偵測到未定義於 EXPERIMENT_MAPPING 的新版本：{extra_vers}，將自動排在版本軸最後方。")

    df = df.copy()
    df["aoa"] = df["version"].map(lambda v: mapping[v][0] if v in mapping else "Unmapped")
    df["model"] = df["version"].map(lambda v: mapping[v][1] if v in mapping else "Unmapped")

    # 依實際出現的 AoA 與 Model 建立有序清單（排除 Unmapped 進入二因子矩陣）
    present_aoas = [a for a in df["aoa"].unique() if a != "Unmapped"]
    aoa_order = [a for a in pref_aoa_order if a in present_aoas] + sorted([a for a in present_aoas if a not in pref_aoa_order])

    present_models = [m for m in df["model"].unique() if m != "Unmapped"]
    model_order = [m for m in pref_model_order if m in present_models] + sorted([m for m in present_models if m not in pref_model_order])

    cars = sorted(df["car_folder"].dropna().astype(str).unique().tolist())
    has_shape = all(c in df.columns and df[c].notna().any() for c in ["centroid_shift_px", "solidity", "num_blobs"])

    # 確保 Raw Data 嚴格依 ver_order 排列
    ver_rank_map = {v: i for i, v in enumerate(ver_order)}
    df["_v_ord"] = df["version"].map(ver_rank_map)
    df = df.sort_values(["_v_ord", "car_folder", "pred_file"]).drop(columns=["_v_ord"]).reset_index(drop=True)

    run_rows = []
    for ver in ver_order:
        g = df[df["version"] == ver].reset_index(drop=True)
        n_f = len(g)
        ms_steady = float(g.iloc[1:]["elapsed_ms"].mean()) if n_f > 1 else float(g["elapsed_ms"].mean())
        row = {
            "version": ver,
            "series": ver.split("_")[0],
            "aoa": g["aoa"].iloc[0],
            "model": g["model"].iloc[0],
            "frames": n_f,
            "mean_pts": float(g["num_points"].mean()) if "num_points" in g.columns else np.nan,
            "mean_iou": float(g["iou"].mean()),
            "median_iou": float(g["iou"].median()),
            "std_iou": float(g["iou"].std()),
            "min_iou": float(g["iou"].min()),
            "max_iou": float(g["iou"].max()),
            "mean_dice": float(g["dice"].mean()) if "dice" in g.columns else np.nan,
            "mean_prec": float(g["precision"].mean()) if "precision" in g.columns else np.nan,
            "mean_rec": float(g["recall"].mean()) if "recall" in g.columns else np.nan,
            "mean_acc": float(g["pixel_acc"].mean()) if "pixel_acc" in g.columns else np.nan,
            "ge_07": int((g["iou"] >= 0.7).sum()),
            "b_50_70": int(((g["iou"] >= 0.5) & (g["iou"] < 0.7)).sum()),
            "b_30_50": int(((g["iou"] >= 0.3) & (g["iou"] < 0.5)).sum()),
            "ge_05": int((g["iou"] >= 0.5).sum()),
            "pass_pct": float((g["iou"] >= 0.5).mean() * 100.0),
            "lt_03": int((g["iou"] < 0.3).sum()),
            "fail_pct": float((g["iou"] < 0.3).mean() * 100.0),
            "mean_shift": float(g["centroid_shift_px"].mean()) if has_shape else np.nan,
            "max_shift": float(g["centroid_shift_px"].max()) if has_shape else np.nan,
            "mean_sol": float(g["solidity"].mean()) if has_shape else np.nan,
            "min_sol": float(g["solidity"].min()) if has_shape else np.nan,
            "bad_blobs": int((g["num_blobs"] != 1).sum()) if has_shape else 0,
            "ms_steady": ms_steady,
            "fps": 1000.0 / ms_steady if ms_steady > 0 else np.nan,
        }
        car_means = []
        for car in cars:
            cm = float(g.loc[g["car_folder"] == car, "iou"].mean())
            row[f"{car}_iou"] = cm
            car_means.append(cm)
        row["macro_iou"] = float(np.nanmean(car_means)) if car_means else np.nan
        run_rows.append(row)

    runs = pd.DataFrame(run_rows)

    # 自動找出帕累托前緣（準確率 Mean IoU vs 穩定度 -Std IoU；不預設寫死版本名稱）
    pareto_vers = set()
    for _, r in runs.iterrows():
        dominated = runs[
            (runs["mean_iou"] >= r["mean_iou"]) &
            (runs["std_iou"] <= r["std_iou"]) &
            ((runs["mean_iou"] > r["mean_iou"]) | (runs["std_iou"] < r["std_iou"]))
        ]
        if dominated.empty:
            pareto_vers.add(r["version"])
    # 額外確保 Mean IoU 前 2 名與 0 失敗最高分若接近前緣亦保留合理標註
    top_highlight = set(runs.nlargest(min(6, len(runs)), "mean_iou")["version"].tolist()) | pareto_vers

    return df, runs, ver_order, aoa_order, model_order, cars, has_shape, pareto_vers, top_highlight


def compute_group_agg(df: pd.DataFrame, runs: pd.DataFrame, group_col: str, order: List[str], cars: List[str], has_shape: bool) -> pd.DataFrame:
    rows = []
    for key in order:
        rsub = runs[runs[group_col] == key]
        fsub = df[df[group_col] == key]
        if rsub.empty:
            continue
        best_r = rsub.loc[rsub["mean_iou"].idxmax()]
        worst_r = rsub.loc[rsub["mean_iou"].idxmin()]
        other_col = "model" if group_col == "aoa" else "aoa"
        rec = {
            group_col: key,
            "num_runs": len(rsub),
            "total_frames": len(fsub),
            "mean_pts": float(rsub["mean_pts"].mean()),
            "mean_iou": float(rsub["mean_iou"].mean()),
            "std_across": float(rsub["mean_iou"].std()) if len(rsub) > 1 else 0.0,
            "frame_std": float(fsub["iou"].std()),
            "best_iou": float(best_r["mean_iou"]),
            "best_partner": str(best_r[other_col]),
            "worst_iou": float(worst_r["mean_iou"]),
            "worst_partner": str(worst_r[other_col]),
            "mean_dice": float(rsub["mean_dice"].mean()),
            "mean_prec": float(rsub["mean_prec"].mean()),
            "mean_rec": float(rsub["mean_rec"].mean()),
            "mean_shift": float(rsub["mean_shift"].mean()) if has_shape else np.nan,
            "pass_pct": float((fsub["iou"] >= 0.5).mean() * 100.0),
            "fail_pct": float((fsub["iou"] < 0.3).mean() * 100.0),
            "fail_cnt": int((fsub["iou"] < 0.3).sum()),
            "mean_sol": float(rsub["mean_sol"].mean()) if has_shape else np.nan,
            "min_sol": float(rsub["min_sol"].min()) if has_shape else np.nan,
            "bad_blobs": int(rsub["bad_blobs"].sum()) if has_shape else 0,
            "ms_steady": float(rsub["ms_steady"].mean()),
            "fps": 1000.0 / float(rsub["ms_steady"].mean()) if rsub["ms_steady"].mean() > 0 else np.nan,
        }
        for car in cars:
            rec[f"{car}_iou"] = float(rsub[f"{car}_iou"].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_paired_wilcoxon(df: pd.DataFrame, factor_col: str, pair_col: str, order: List[str]) -> pd.DataFrame:
    """在完全相同 (pair_col, pred_file) 配對下計算兩兩 Wilcoxon 檢定。"""
    sub = df[df[factor_col].isin(order) & df[pair_col].ne("Unmapped")]
    piv = sub.pivot_table(index=[pair_col, "pred_file"], columns=factor_col, values="iou", aggfunc="mean")
    rows = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = order[i], order[j]
            if a not in piv.columns or b not in piv.columns:
                continue
            valid = piv[[a, b]].dropna()
            if len(valid) < 5:
                continue
            diff = valid[a] - valid[b]
            try:
                _, p_w = stats.wilcoxon(valid[a], valid[b])
            except Exception:
                p_w = np.nan
            _, p_t = stats.ttest_rel(valid[a], valid[b])
            rows.append({
                "Group_A": a,
                "Group_B": b,
                "N_Pairs": len(valid),
                "Mean_Diff_A_minus_B": float(diff.mean()),
                "A_Wins": int((diff > 0).sum()),
                "Wilcoxon_p": float(p_w),
                "Paired_t_p": float(p_t),
            })
    return pd.DataFrame(rows)


def compute_variance_decomp(runs: pd.DataFrame, metrics: List[Tuple[str, str]]) -> pd.DataFrame:
    sub = runs[(runs["aoa"] != "Unmapped") & (runs["model"] != "Unmapped")].copy()
    rows = []
    for label, col in metrics:
        if col not in sub.columns or sub[col].isna().all():
            continue
        s = sub.dropna(subset=[col])
        grand = s[col].mean()
        ss_tot = float(((s[col] - grand) ** 2).sum())
        if ss_tot <= 1e-12:
            continue
        ss_aoa = float(((s.groupby("aoa")[col].transform("mean") - grand) ** 2).sum())
        ss_mdl = float(((s.groupby("model")[col].transform("mean") - grand) ** 2).sum())
        ss_int = max(0.0, ss_tot - ss_aoa - ss_mdl)
        rows.append({
            "Metric": label,
            "AoA_pct": ss_aoa / ss_tot * 100.0,
            "Model_pct": ss_mdl / ss_tot * 100.0,
            "Interaction_pct": ss_int / ss_tot * 100.0,
        })
    return pd.DataFrame(rows)


# ============================================================================
# 5. 自動化繪圖套件（產出全部 9 張高解析度 PNG）
# ============================================================================
def _series_boundaries(ver_order: List[str]):
    series_list = [v.split("_")[0] for v in ver_order]
    dividers, centers = [], []
    start = 0
    for i in range(1, len(series_list) + 1):
        if i == len(series_list) or series_list[i] != series_list[start]:
            centers.append(((start + i - 1) / 2.0, f"{series_list[start]} Series"))
            if i < len(series_list):
                dividers.append(i - 0.5)
            start = i
    return dividers, centers


def generate_all_charts(
    df: pd.DataFrame,
    runs: pd.DataFrame,
    aoa_agg: pd.DataFrame,
    mdl_agg: pd.DataFrame,
    aoa_tests: pd.DataFrame,
    vd_df: pd.DataFrame,
    ver_order: List[str],
    aoa_order: List[str],
    model_order: List[str],
    cars: List[str],
    has_shape: bool,
    pareto_vers: set,
    top_highlight: set,
    out_dir: Path,
) -> List[Path]:
    sns.set_theme(style="whitegrid", font_scale=1.0)
    saved: List[Path] = []

    aoa_colors, aoa_markers = get_palette_and_markers(aoa_order + ["Unmapped"], BASE_AOA_COLORS, BASE_AOA_MARKERS)
    mdl_colors, mdl_markers = get_palette_and_markers(model_order + ["Unmapped"], BASE_MODEL_COLORS, BASE_MODEL_MARKERS)
    car_palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
    car_colors = {c: car_palette[i % len(car_palette)] for i, c in enumerate(cars)}

    dividers, group_centers = _series_boundaries(ver_order)
    x = np.arange(len(ver_order))
    ver_to_x = {v: i for i, v in enumerate(ver_order)}
    fig_w = max(14.5, min(22.0, 0.74 * len(ver_order)))

    # ------------------------------------------------------------------
    # FIG 01: Strictly Version-Ordered Frame-Level Scatter (IoU & Shift)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    df_p = df.copy()
    df_p["vx"] = df_p["version"].map(ver_to_x)
    car_offs = np.linspace(-0.20, 0.20, max(1, len(cars)))
    car_off_map = {c: car_offs[i] for i, c in enumerate(cars)}
    df_p["jx"] = df_p["vx"] + df_p["car_folder"].map(car_off_map).fillna(0.0) + rng.uniform(-0.05, 0.05, len(df_p))

    n_panels = 2 if has_shape else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(fig_w, 5.4 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    ax1 = axes[0]

    for c in cars:
        sub = df_p[df_p["car_folder"] == c]
        ax1.scatter(sub["jx"], sub["iou"], c=car_colors[c], alpha=0.62, s=20, edgecolor="white", linewidth=0.3,
                    label=f"{c} (n={int(len(sub) / max(1, len(ver_order)))})", zorder=3)
    ax1.plot(x, runs["mean_iou"], color="#222222", linewidth=1.2, alpha=0.55, zorder=4)
    ax1.scatter(x, runs["mean_iou"], color="#FFD700", edgecolor="#111111", marker="D", s=55, linewidth=1.1, zorder=5, label="Version Mean IoU")
    ax1.axhline(0.50, color="#2CA02C", linestyle="--", linewidth=1.1, alpha=0.75, label="IoU = 0.50")
    ax1.axhline(0.30, color="#D62728", linestyle=":", linewidth=1.3, alpha=0.85, label="Failure (0.30)")

    for pv in pareto_vers:
        ix = ver_to_x[pv]
        for ax_i in axes:
            ax_i.axvspan(ix - 0.42, ix + 0.42, color="#FFF3B0", alpha=0.38, zorder=0)
    for d in dividers:
        for ax_i in axes:
            ax_i.axvline(d, color="#888888", linestyle=":", linewidth=1.2, alpha=0.8)
    for cx, glbl in group_centers:
        ax1.text(cx, 0.965, glbl, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#333333")
    for i, r in runs.iterrows():
        if r["version"] in pareto_vers:
            ax1.text(i, 0.922, f"★ {r['mean_iou']:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B22222")

    ax1.set_ylim(-0.04, 1.035)
    ax1.set_ylabel("Frame IoU (Higher = Better)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(6, len(cars) + 3), fontsize=8.8, frameon=True)

    if has_shape:
        ax2 = axes[1]
        vp = df_p.dropna(subset=["centroid_shift_px"])
        for c in cars:
            sub = vp[vp["car_folder"] == c]
            ax2.scatter(sub["jx"], sub["centroid_shift_px"], c=car_colors[c], alpha=0.62, s=20, edgecolor="white", linewidth=0.3, zorder=3)
        ax2.plot(x, runs["mean_shift"], color="#222222", linewidth=1.2, alpha=0.55, zorder=4)
        ax2.scatter(x, runs["mean_shift"], color="#FFD700", edgecolor="#111111", marker="D", s=55, linewidth=1.1, zorder=5, label="Version Mean Shift (px)")
        ax2.axhline(90, color="#2CA02C", linestyle="--", linewidth=1.1, alpha=0.8, label="90 px Reference")
        ax2.axhline(250, color="#D62728", linestyle=":", linewidth=1.2, alpha=0.8, label="Severe Drift (250 px)")
        max_sh = float(vp["centroid_shift_px"].max()) if len(vp) else 300.0
        for _, row in vp[vp["centroid_shift_px"] > max(400, 0.75 * max_sh)].iterrows():
            ax2.annotate(f"{row['centroid_shift_px']:.0f}px", (row["jx"], row["centroid_shift_px"]),
                         xytext=(5, -3), textcoords="offset points", fontsize=8, fontweight="bold", color="#B22222")
        ax2.set_ylim(-15, max(300, max_sh * 1.08))
        ax2.set_ylabel("Frame Centroid Shift in px (Lower = Better)", fontsize=11, fontweight="bold")
        ax2.legend(loc="upper left", ncol=3, fontsize=8.8, frameon=True)

    axes[-1].set_xlim(-0.7, len(ver_order) - 0.3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(ver_order, rotation=30, ha="right", fontsize=9.5, fontweight="bold")
    axes[-1].set_xlabel(f"Version (Strict Order | Yellow Band = Pareto Top: {', '.join(sorted(pareto_vers, key=natural_version_sort_key))})",
                        fontsize=10.8, fontweight="bold")
    fig.suptitle(f"All {len(ver_order)} Versions in Strict Version Order: Frame-Level Scatter Plots", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p01 = out_dir / "01_version_frame_scatter.png"
    plt.savefig(p01, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p01)

    # ------------------------------------------------------------------
    # FIG 02: 2x2 Multi-Metric Scatter Dashboard
    # ------------------------------------------------------------------
    fig, axes2 = plt.subplots(2, 2, figsize=(16.8, 12.4))
    (ax_a, ax_b), (ax_c, ax_d) = axes2

    def _scatter_ver(ax, xcol, ycol, invert_x=False):
        for idx_r, r in runs.iterrows():
            ver = r["version"]
            col = aoa_colors.get(r["aoa"], "#888888")
            mk = mdl_markers.get(r["model"], "o")
            is_p = ver in pareto_vers
            is_t = ver in top_highlight
            sz = 190 if is_p else (120 if is_t else 78)
            ax.scatter(r[xcol], r[ycol], c=col, marker=mk, s=sz, alpha=0.95 if is_t else 0.72,
                       edgecolor="#111111" if is_t else "#444444", linewidth=1.7 if is_p else (1.1 if is_t else 0.7),
                       zorder=5 if is_p else (4 if is_t else 3))
            dy = 5 if (idx_r % 2 == 0) else -10
            ax.annotate(ver, (r[xcol], r[ycol]), xytext=(6, dy), textcoords="offset points",
                        fontsize=8.2 if is_t else 7.3,
                        fontweight="bold" if is_p else ("semibold" if is_t else "normal"),
                        color="#111111" if is_t else "#444444", zorder=6)
        if invert_x:
            ax.invert_xaxis()

    _scatter_ver(ax_a, "std_iou", "mean_iou", invert_x=True)
    ax_a.axhline(0.60, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_a.set_xlabel("Std of IoU (Right = More Stable)", fontsize=10.5, fontweight="bold")
    ax_a.set_ylabel("Mean IoU (Top = More Accurate)", fontsize=10.5, fontweight="bold")
    ax_a.set_title("(A) Accuracy vs. Stability (Top-Right = Best)", fontsize=12, fontweight="bold")

    # (B) Precision vs Recall
    p_min, p_max = max(0.4, runs["mean_prec"].min() - 0.02), min(0.95, runs["mean_prec"].max() + 0.03)
    r_min, r_max = max(0.4, runs["mean_rec"].min() - 0.02), min(0.95, runs["mean_rec"].max() + 0.03)
    pg = np.linspace(p_min, p_max, 200)
    for d_val in [0.60, 0.65, 0.70, 0.75, 0.80]:
        rg = (d_val * pg) / np.maximum(2 * pg - d_val, 1e-6)
        m = (rg >= r_min) & (rg <= r_max)
        if m.any():
            ax_b.plot(pg[m], rg[m], "--", color="#CCCCCC", linewidth=1.0, zorder=1)
    ax_b.plot([min(p_min, r_min), max(p_max, r_max)], [min(p_min, r_min), max(p_max, r_max)], ":", color="#888888", linewidth=1.1)
    _scatter_ver(ax_b, "mean_prec", "mean_rec", invert_x=False)
    ax_b.set_xlim(p_min, p_max); ax_b.set_ylim(r_min, r_max)
    ax_b.set_xlabel("Mean Precision (Right = Less Over-Prediction)", fontsize=10.5, fontweight="bold")
    ax_b.set_ylabel("Mean Recall (Top = Less Missed Area)", fontsize=10.5, fontweight="bold")
    ax_b.set_title("(B) Precision vs. Recall Trade-off (Top-Right = Best)", fontsize=12, fontweight="bold")

    # (C) IoU vs Shift (or IoU vs Latency if no shape metrics)
    if has_shape:
        _scatter_ver(ax_c, "mean_shift", "mean_iou", invert_x=True)
        ax_c.axvline(90, color="#2CA02C", linestyle="--", linewidth=0.9, alpha=0.7)
        ax_c.axhline(0.60, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
        ax_c.set_xlabel("Mean Centroid Shift in px (Right = Lower Drift)", fontsize=10.5, fontweight="bold")
        ax_c.set_title("(C) Overlap Accuracy vs. Spatial Shift (Top-Right = Best)", fontsize=12, fontweight="bold")
    else:
        _scatter_ver(ax_c, "ms_steady", "mean_iou", invert_x=True)
        ax_c.axvline(33.33, color="#2CA02C", linestyle="--", linewidth=0.9, alpha=0.7)
        ax_c.set_xlabel("Steady Latency in ms (Right = Faster)", fontsize=10.5, fontweight="bold")
        ax_c.set_title("(C) Overlap Accuracy vs. Latency (Top-Right = Best)", fontsize=12, fontweight="bold")
    ax_c.set_ylabel("Mean IoU (Top = Higher Overlap)", fontsize=10.5, fontweight="bold")

    # (D) Hardest two vehicles scatter
    car_avg_scores = sorted([(c, runs[f"{c}_iou"].mean()) for c in cars], key=lambda t: t[1])
    if len(car_avg_scores) >= 2:
        c_y, c_x = car_avg_scores[0][0], car_avg_scores[1][0]
        _scatter_ver(ax_d, f"{c_x}_iou", f"{c_y}_iou", invert_x=False)
        ax_d.axvline(0.50, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
        ax_d.axhline(0.50, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
        ax_d.set_xlabel(f"{c_x} Mean IoU", fontsize=10.5, fontweight="bold")
        ax_d.set_ylabel(f"{c_y} Mean IoU (Hardest Target)", fontsize=10.5, fontweight="bold")
        ax_d.set_title(f"(D) Generalization on Hardest Vehicles: {c_x} vs. {c_y} (Top-Right = Best)", fontsize=12, fontweight="bold")
    else:
        _scatter_ver(ax_d, "fps", "mean_iou", invert_x=False)
        ax_d.set_xlabel("Steady FPS", fontsize=10.5, fontweight="bold")
        ax_d.set_ylabel("Mean IoU", fontsize=10.5, fontweight="bold")
        ax_d.set_title("(D) Efficiency vs. Accuracy", fontsize=12, fontweight="bold")

    leg_h = [mpatches.Patch(facecolor=aoa_colors[a], edgecolor="#333333", label=a) for a in aoa_order]
    leg_h += [
        plt.Line2D([0], [0], marker=mdl_markers[m], color="w", markerfacecolor="#777777",
                   markeredgecolor="#222222", markersize=8, label=m)
        for m in model_order
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=min(10, len(leg_h)), fontsize=8.8, frameon=True)
    fig.suptitle(f"Multi-Dimensional Scatter Dashboard Across All {len(ver_order)} Versions (Color = AoA, Shape = Model)",
                 fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    p02 = out_dir / "02_multi_metric_scatter.png"
    plt.savefig(p02, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p02)

    # ------------------------------------------------------------------
    # FIG 03: Strictly Version-Ordered Mean IoU, Mean Dice & Fail Count
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_w, 9.4), sharex=True, gridspec_kw={"height_ratios": [1.15, 0.95]})
    w = 0.36
    b1 = ax1.bar(x - w / 2, runs["mean_iou"], width=w, color="#4E79A7", edgecolor="#222222", linewidth=0.6, label="Mean IoU")
    b2 = ax1.bar(x + w / 2, runs["mean_dice"], width=w, color="#59A14F", edgecolor="#222222", linewidth=0.6, label="Mean Dice")
    for idx, ver in enumerate(ver_order):
        if ver in pareto_vers:
            b1[idx].set_linewidth(2.0); b2[idx].set_linewidth(2.0)
            ax1.axvspan(idx - 0.45, idx + 0.45, color="#FFF3B0", alpha=0.38, zorder=0)
            ax2.axvspan(idx - 0.45, idx + 0.45, color="#FFF3B0", alpha=0.38, zorder=0)
    for i, r in runs.iterrows():
        is_p = r["version"] in pareto_vers
        ax1.text(i - w / 2, r["mean_iou"] + 0.008, f"{r['mean_iou']:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if is_p else "normal")
        ax1.text(i + w / 2, r["mean_dice"] + 0.008, f"{r['mean_dice']:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if is_p else "normal")
    for d in dividers:
        ax1.axvline(d, color="#888888", linestyle=":", linewidth=1.2, alpha=0.8)
        ax2.axvline(d, color="#888888", linestyle=":", linewidth=1.2, alpha=0.8)
    for cx, glbl in group_centers:
        ax1.text(cx, 0.825, glbl, ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#333333")
    ax1.axhline(0.60, color="#4E79A7", linestyle="--", linewidth=1.0, alpha=0.65, label="IoU = 0.60")
    ax1.axhline(0.75, color="#59A14F", linestyle="--", linewidth=1.0, alpha=0.65, label="Dice = 0.75")
    ax1.set_ylim(max(0.0, runs["mean_iou"].min() - 0.08), min(1.0, max(0.865, runs["mean_dice"].max() + 0.11)))
    ax1.set_ylabel("Score (Higher = Better)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=9, frameon=True)

    fcols = ["#2CA02C" if c == 0 else ("#F28E2B" if c <= 2 else "#E15759") for c in runs["lt_03"]]
    ax2.bar(x, runs["lt_03"], width=0.62, color=fcols, edgecolor="#222222", linewidth=0.7, alpha=0.9)
    for i, r in runs.iterrows():
        lbl = "0 ★" if r["lt_03"] == 0 else str(r["lt_03"])
        ax2.text(i, r["lt_03"] + 0.25, lbl, ha="center", va="bottom", fontsize=8.4,
                 fontweight="bold" if r["lt_03"] <= 1 else "normal",
                 color="#006400" if r["lt_03"] == 0 else "#111111")
    h_fail = [
        mpatches.Patch(facecolor="#2CA02C", edgecolor="#222222", label="0 Failures (Ideal)"),
        mpatches.Patch(facecolor="#F28E2B", edgecolor="#222222", label="1–2 Failures"),
        mpatches.Patch(facecolor="#E15759", edgecolor="#222222", label="≥3 Failures"),
    ]
    ax2.legend(handles=h_fail, loc="upper left", ncol=3, fontsize=8.8, frameon=True)
    ax2.set_ylim(0, max(5, int(runs["lt_03"].max()) + 2.2))
    ax2.set_ylabel("Severe Failures: IoU < 0.30\n(Lower = Better)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Version (Strict Order)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(ver_order, rotation=30, ha="right", fontsize=9.5, fontweight="bold")
    fig.suptitle(f"All {len(ver_order)} Versions in Strict Version Order: Mean IoU, Mean Dice & Failure Count", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p03 = out_dir / "03_version_iou_dice_fail_bars.png"
    plt.savefig(p03, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p03)

    # ------------------------------------------------------------------
    # FIG 04: Strictly Version-Ordered Per-Car Bars & IoU Boxplot
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_w, 9.8), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.1]})
    n_c = max(1, len(cars))
    wc = 0.78 / n_c
    for ci, c in enumerate(cars):
        off = (ci - (n_c - 1) / 2.0) * wc
        ax1.bar(x + off, runs[f"{c}_iou"], width=wc, color=car_colors[c], edgecolor="white", linewidth=0.4, label=c)
    ax1.axhline(0.50, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    for pv in pareto_vers:
        ix = ver_to_x[pv]
        ax1.axvspan(ix - 0.44, ix + 0.44, color="#FFF3B0", alpha=0.35, zorder=0)
        ax2.axvspan(ix - 0.44, ix + 0.44, color="#FFF3B0", alpha=0.35, zorder=0)
    for d in dividers:
        ax1.axvline(d, color="#888888", linestyle=":", linewidth=1.2, alpha=0.8)
        ax2.axvline(d, color="#888888", linestyle=":", linewidth=1.2, alpha=0.8)
    for cx, glbl in group_centers:
        ax1.text(cx, 0.875, glbl, ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#333333")
    ax1.set_ylim(0, 0.945)
    ax1.set_ylabel("Per-Car Mean IoU", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(6, len(cars)), fontsize=9, frameon=True)

    bp_pal = {v: aoa_colors.get(runs.loc[runs["version"] == v, "aoa"].iloc[0], "#888888") for v in ver_order}
    sns.boxplot(data=df, x="version", y="iou", order=ver_order, palette=bp_pal,
                width=0.58, showfliers=False, boxprops=dict(alpha=0.72), ax=ax2)
    sns.stripplot(data=df, x="version", y="iou", order=ver_order,
                  color="#222222", alpha=0.32, size=2.5, jitter=0.18, ax=ax2)
    ax2.scatter(x, runs["mean_iou"], color="#FFD700", edgecolor="#111111", marker="D", s=45, zorder=5, label="Mean IoU")
    ax2.axhline(0.50, color="#2CA02C", linestyle="--", linewidth=1.0, alpha=0.8, label="IoU = 0.50")
    ax2.axhline(0.30, color="#D62728", linestyle=":", linewidth=1.3, alpha=0.85, label="Failure (0.30)")
    ax2.set_ylim(-0.04, 0.98)
    ax2.set_ylabel("Frame-Level IoU Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Version (Strict Order | Box Color = AoA Method)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(ver_order, rotation=30, ha="right", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="lower left", ncol=3, fontsize=9, frameon=True)
    fig.suptitle(f"All {len(ver_order)} Versions in Strict Version Order: Per-Car Generalization & IoU Distribution", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p04 = out_dir / "04_version_per_car_boxplot.png"
    plt.savefig(p04, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p04)

    # ------------------------------------------------------------------
    # FIG 05: Quality Tier Stack (Strict Version Order) & Real-Time FPS
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_w, 10.4), gridspec_kw={"height_ratios": [1.05, 1.0]})
    p_exc  = runs["ge_07"] / runs["frames"] * 100
    p_pass = runs["b_50_70"] / runs["frames"] * 100
    p_weak = runs["b_30_50"] / runs["frames"] * 100
    p_fail = runs["lt_03"] / runs["frames"] * 100

    ax1.bar(x, p_exc,  width=0.68, color="#2E7D32", edgecolor="white", linewidth=0.5, label="Excellent (IoU ≥ 0.70)")
    ax1.bar(x, p_pass, width=0.68, bottom=p_exc, color="#81C784", edgecolor="white", linewidth=0.5, label="Good (0.50 ≤ IoU < 0.70)")
    ax1.bar(x, p_weak, width=0.68, bottom=p_exc + p_pass, color="#FFB74D", edgecolor="white", linewidth=0.5, label="Weak (0.30 ≤ IoU < 0.50)")
    ax1.bar(x, p_fail, width=0.68, bottom=p_exc + p_pass + p_weak, color="#E53935", edgecolor="white", linewidth=0.5, label="Failure (IoU < 0.30)")

    for i, r in runs.iterrows():
        ax1.text(i, 101.5, f"{r['pass_pct']:.0f}%", ha="center", va="bottom", fontsize=8.0,
                 fontweight="bold" if r["version"] in pareto_vers else "normal",
                 color="#1B5E20" if r["pass_pct"] >= 70 else "#333333")
        if r["ge_07"] >= 8:
            ax1.text(i, p_exc.iloc[i] / 2, f"{r['ge_07']}", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        if r["lt_03"] >= 3:
            ax1.text(i, 100 - p_fail.iloc[i] / 2, f"{r['lt_03']}", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    for d in dividers:
        ax1.axvline(d, color="#222222", linestyle=":", linewidth=1.3, alpha=0.8)
    for cx, glbl in group_centers:
        ax1.text(cx, 108.5, glbl, ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#333333")
    ax1.set_ylim(0, 115); ax1.set_xlim(-0.7, len(ver_order) - 0.3)
    ax1.set_xticks(x); ax1.set_xticklabels(ver_order, rotation=30, ha="right", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Share of Test Frames (%)", fontsize=11, fontweight="bold")
    ax1.set_title("(A) Frame Quality Tier Breakdown in Strict Version Order (Top % = Pass Rate IoU ≥ 0.50)", fontsize=12.2, fontweight="bold", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=9, frameon=True)

    for idx_r, r in runs.iterrows():
        ver = r["version"]
        is_p = ver in pareto_vers
        is_t = ver in top_highlight
        ax2.scatter(r["ms_steady"], r["mean_iou"], c=aoa_colors.get(r["aoa"], "#888888"),
                    marker=mdl_markers.get(r["model"], "o"), s=190 if is_p else (120 if is_t else 80),
                    alpha=0.92 if is_t else 0.78, edgecolor="#111111" if is_t else "#444444",
                    linewidth=1.8 if is_p else (1.1 if is_t else 0.7), zorder=5 if is_p else 3)
        dy = 5 if (idx_r % 2 == 0) else -10
        ax2.annotate(ver, (r["ms_steady"], r["mean_iou"]), xytext=(7, dy), textcoords="offset points",
                     fontsize=8.2 if is_t else 7.3, fontweight="bold" if is_p else "normal", zorder=6)
    ax2.axvline(33.33, color="#2CA02C", linestyle="--", linewidth=1.3, alpha=0.8)
    ax2.axhline(0.60, color="#666666", linestyle=":", linewidth=1.1, alpha=0.75)
    ax2.invert_xaxis()
    ax2.set_xlabel("Steady-State Inference Latency per Frame in ms (Right = Faster; 33.3 ms = 30 FPS)", fontsize=10.8, fontweight="bold")
    ax2.set_ylabel("Mean IoU (Top = More Accurate)", fontsize=10.8, fontweight="bold")
    ax2.set_title("(B) Real-Time Efficiency vs. Accuracy Trade-off (Top-Right = Fast & Accurate)", fontsize=12.2, fontweight="bold", pad=26)
    eff_h = [plt.Line2D([0], [0], color="#2CA02C", linestyle="--", lw=1.3, label="30 FPS (33.3 ms)")] + [
        mpatches.Patch(facecolor=aoa_colors[a], edgecolor="#333333", label=a) for a in aoa_order
    ]
    ax2.legend(handles=eff_h, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(6, len(eff_h)), fontsize=8.6, frameon=True)
    fig.suptitle(f"Quality Tier Pass-Rates & Real-Time Inference Efficiency (All {len(ver_order)} Versions)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    p05 = out_dir / "05_version_quality_tiers_fps.png"
    plt.savefig(p05, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p05)

    # 若無有效的 AoA / Model 映射，則後續 4 張因子比較圖自動略過
    if len(aoa_agg) < 2 or len(mdl_agg) < 2:
        print("[提醒] 有效 AoA 或 Model 類別不足 2 類，略過 AoA × Model 進階比較圖。")
        return saved

    # ------------------------------------------------------------------
    # FIG 06: Signal Processing (AoA) Detailed Comparison (2x2)
    # ------------------------------------------------------------------
    xa = np.arange(len(aoa_order))
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.4))
    (ax1, ax2), (ax3, ax4) = axes

    b1 = ax1.bar(xa, aoa_agg["mean_iou"], width=0.52,
                 color=[aoa_colors[a] for a in aoa_order], edgecolor="#222222", linewidth=1.0, alpha=0.82, zorder=2)
    best_a_idx = int(aoa_agg["mean_iou"].idxmax())
    b1[best_a_idx].set_linewidth(2.3)

    for i, a in enumerate(aoa_order):
        sub = runs[runs["aoa"] == a]
        offs = np.linspace(-0.16, 0.16, max(1, len(model_order)))
        for k, m in enumerate(model_order):
            msub = sub[sub["model"] == m]
            if not msub.empty:
                ax1.scatter(i + offs[k], msub["mean_iou"].iloc[0], c=mdl_colors[m], marker=mdl_markers[m],
                            s=66, edgecolor="#111111", linewidth=0.7, zorder=4)
        ax1.text(i, max(0.48, runs["mean_iou"].min() - 0.01), f"Avg\n{aoa_agg.loc[i, 'mean_iou']:.4f}",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#111111", alpha=0.45, edgecolor="none"), zorder=5)

    # 自動標記最佳 AoA 與其他 AoA 的統計顯著差異括號
    best_a_name = aoa_agg.loc[best_a_idx, "aoa"]
    y_br = float(runs["mean_iou"].max()) + 0.010
    for i_other, a_other in enumerate(aoa_order):
        if i_other == best_a_idx or aoa_tests.empty:
            continue
        m_row = aoa_tests[
            ((aoa_tests["Group_A"] == best_a_name) & (aoa_tests["Group_B"] == a_other)) |
            ((aoa_tests["Group_A"] == a_other) & (aoa_tests["Group_B"] == best_a_name))
        ]
        if not m_row.empty:
            r_t = m_row.iloc[0]
            pval = r_t["Wilcoxon_p"]
            diff_v = abs(r_t["Mean_Diff_A_minus_B"])
            stars = "***" if pval < 1e-3 else ("**" if pval < 1e-2 else ("*" if pval < 0.05 else "n.s."))
            ax1.plot([min(best_a_idx, i_other), min(best_a_idx, i_other), max(best_a_idx, i_other), max(best_a_idx, i_other)],
                     [y_br, y_br + 0.005, y_br + 0.005, y_br], color="#222222", linewidth=1.0)
            ax1.text((best_a_idx + i_other) / 2.0, y_br + 0.006, f"+{diff_v:.3f} (p={pval:.1e}) {stars}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B22222" if pval < 0.05 else "#555555")
            y_br += 0.018

    ax1.set_xticks(xa); ax1.set_xticklabels(aoa_order, fontsize=10.6, fontweight="bold")
    ax1.set_ylim(max(0.45, runs["mean_iou"].min() - 0.03), max(y_br + 0.015, 0.70))
    ax1.set_ylabel("Mean IoU (Pooled Across Models)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(A) Overall IoU by AoA Method (Dots = Models)", fontsize=12, fontweight="bold", pad=10)
    f6_handles = [
        plt.Line2D([0], [0], marker=mdl_markers[m], color="w", markerfacecolor=mdl_colors[m],
                   markeredgecolor="#111111", markersize=7.5, label=m)
        for m in model_order
    ]
    ax1.legend(handles=f6_handles, loc="lower right", ncol=3, fontsize=7.9, frameon=True)

    # (B) Per-Car Breakdown
    w3 = 0.72 / max(1, len(cars))
    for ci, c in enumerate(cars):
        off = (ci - (len(cars) - 1) / 2.0) * w3
        ax2.bar(xa + off, aoa_agg[f"{c}_iou"], width=w3, color=car_colors[c], edgecolor="#222222", linewidth=0.5, label=c)
        for i, val in enumerate(aoa_agg[f"{c}_iou"]):
            ax2.text(i + off, val + 0.013, f"{val:.3f}", ha="center", fontsize=8.1)
    ax2.set_xticks(xa); ax2.set_xticklabels(aoa_order, fontsize=10.6, fontweight="bold")
    ax2.set_ylim(0, 0.94)
    ax2.set_ylabel("Per-Car Mean IoU", fontsize=10.2, fontweight="bold")
    ax2.set_title("(B) Generalization Across Vehicle Sizes by AoA", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=min(4, len(cars)), fontsize=8.4, frameon=True)

    # (C) Spatial Shift & Failure Rate
    ax3_r = ax3.twinx()
    w2 = 0.34
    if has_shape:
        ax3.bar(xa - w2 / 2, aoa_agg["mean_shift"], width=w2, color="#4E79A7", edgecolor="#222222", linewidth=0.7, alpha=0.88)
        for i, r in aoa_agg.iterrows():
            ax3.text(i - w2 / 2, r["mean_shift"] + 2.0, f"{r['mean_shift']:.1f}px", ha="center", va="bottom", fontsize=8.4)
        ax3.set_ylim(0, max(120, aoa_agg["mean_shift"].max() * 1.25))
        ax3.set_ylabel("Mean Centroid Shift in px (Lower = Better)", fontsize=10.2, fontweight="bold", color="#2B4C7E")
        l_lbl = "Mean Centroid Shift (px)"
    else:
        ax3.bar(xa - w2 / 2, aoa_agg["pass_pct"], width=w2, color="#4E79A7", edgecolor="#222222", linewidth=0.7, alpha=0.88)
        ax3.set_ylim(0, 105); ax3.set_ylabel("Pass Rate IoU ≥ 0.5 (%)", fontsize=10.2, fontweight="bold", color="#2B4C7E")
        l_lbl = "Pass Rate (%)"
    ax3_r.bar(xa + w2 / 2, aoa_agg["fail_pct"], width=w2, color="#E15759", edgecolor="#222222", linewidth=0.7, alpha=0.88)
    for i, r in aoa_agg.iterrows():
        ax3_r.text(i + w2 / 2, r["fail_pct"] + 0.4, f"{r['fail_pct']:.1f}%\n({int(r['fail_cnt'])}/{int(r['total_frames'])})",
                   ha="center", va="bottom", fontsize=8.0, fontweight="bold" if r["fail_pct"] < 5 else "normal")
    ax3.set_xticks(xa); ax3.set_xticklabels(aoa_order, fontsize=10.6, fontweight="bold")
    ax3_r.set_ylim(0, max(10, aoa_agg["fail_pct"].max() * 1.35))
    ax3_r.set_ylabel("Failure Rate: IoU < 0.30 (%)", fontsize=10.2, fontweight="bold", color="#A52A2A")
    ax3_r.grid(False)
    ax3.set_title("(C) Spatial Drift & Severe Failure Rate by AoA", fontsize=12, fontweight="bold", pad=10)
    ax3.legend(handles=[mpatches.Patch(facecolor="#4E79A7", edgecolor="#222222", label=l_lbl),
                        mpatches.Patch(facecolor="#E15759", edgecolor="#222222", label="Failure Rate: IoU < 0.30 (%)")],
               loc="upper left", fontsize=8.5, frameon=True)

    # (D) Point Cloud Sparsity vs Accuracy
    ax4_r = ax4.twinx()
    ax4.bar(xa, aoa_agg["mean_pts"], width=0.46, color="#B0BEC5", edgecolor="#37474F", linewidth=0.9, alpha=0.82)
    ax4_r.plot(xa, aoa_agg["mean_iou"], color="#2E8B57", marker="D", markersize=9, linewidth=2.5, markeredgecolor="#111111")
    for i, r in aoa_agg.iterrows():
        ax4.text(i, r["mean_pts"] + 7, f"{r['mean_pts']:.1f} pts", ha="center", va="bottom", fontsize=8.8, color="#263238")
        ax4_r.text(i, r["mean_iou"] + 0.005, f"IoU={r['mean_iou']:.4f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1B5E20")
    ax4.set_xticks(xa); ax4.set_xticklabels(aoa_order, fontsize=10.6, fontweight="bold")
    ax4.set_ylim(0, max(100, aoa_agg["mean_pts"].max() * 1.22))
    ax4_r.set_ylim(max(0.4, aoa_agg["mean_iou"].min() - 0.04), aoa_agg["mean_iou"].max() + 0.03)
    ax4.set_ylabel("Mean Extracted 3D Points / Frame", fontsize=10.2, fontweight="bold", color="#37474F")
    ax4_r.set_ylabel("Mean IoU (Across Models)", fontsize=10.2, fontweight="bold", color="#1B5E20")
    ax4_r.grid(False)
    ax4.set_title("(D) Point Cloud Sparsity vs. Accuracy (SNR Effect)", fontsize=12, fontweight="bold", pad=10)
    ax4.legend(handles=[mpatches.Patch(facecolor="#B0BEC5", edgecolor="#37474F", label="Mean Points / Frame"),
                        plt.Line2D([0], [0], color="#2E8B57", marker="D", markeredgecolor="#111111", lw=2.5, label="Mean IoU")],
               loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(f"Signal Processing (AoA) Comparison: {' vs. '.join(aoa_order)}", fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    p06 = out_dir / "06_aoa_comparison.png"
    plt.savefig(p06, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p06)

    # ------------------------------------------------------------------
    # FIG 07: Neural Network Model Comparison (2x2)
    # ------------------------------------------------------------------
    xm = np.arange(len(model_order))
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.6))
    (ax1, ax2), (ax3, ax4) = axes

    bm = ax1.bar(xm, mdl_agg["mean_iou"], width=0.55,
                 color=[mdl_colors[m] for m in model_order], edgecolor="#222222", linewidth=0.9, alpha=0.80, zorder=2)
    bm[int(mdl_agg["mean_iou"].idxmax())].set_linewidth(2.3)
    for i, m in enumerate(model_order):
        sub = runs[runs["model"] == m]
        offs = np.linspace(-0.15, 0.15, max(1, len(aoa_order)))
        for k, a in enumerate(aoa_order):
            asub = sub[sub["aoa"] == a]
            if not asub.empty:
                ax1.scatter(i + offs[k], asub["mean_iou"].iloc[0], c=aoa_colors[a], marker=aoa_markers[a],
                            s=70, edgecolor="#111111", linewidth=0.8, zorder=4)
        ax1.text(i, max(0.48, runs["mean_iou"].min() - 0.01),
                 f"{mdl_agg.loc[i, 'mean_iou']:.4f}\n(±{mdl_agg.loc[i, 'std_across']:.3f})",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#111111", alpha=0.45, edgecolor="none"), zorder=5)
    m_rot = 18 if any(len(m) > 10 for m in model_order) else 0
    m_ha = "right" if m_rot else "center"
    ax1.set_xticks(xm); ax1.set_xticklabels(model_order, fontsize=9.8, fontweight="bold", rotation=m_rot, ha=m_ha)
    ax1.set_ylim(max(0.45, runs["mean_iou"].min() - 0.03), runs["mean_iou"].max() + 0.045)
    ax1.set_ylabel("Mean IoU (Across AoA Methods)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(A) Overall IoU & AoA Sensitivity by Model (Dots = AoAs)", fontsize=12, fontweight="bold", pad=10)
    f7_handles = [
        plt.Line2D([0], [0], marker=aoa_markers[a], color="w", markerfacecolor=aoa_colors[a],
                   markeredgecolor="#111111", markersize=8.0, label=a)
        for a in aoa_order
    ]
    ax1.legend(handles=f7_handles, loc="upper left", ncol=min(4, len(aoa_order)), fontsize=8.2, frameon=True)

    w3 = 0.72 / max(1, len(cars))
    for ci, c in enumerate(cars):
        off = (ci - (len(cars) - 1) / 2.0) * w3
        ax2.bar(xm + off, mdl_agg[f"{c}_iou"], width=w3, color=car_colors[c], edgecolor="#222222", linewidth=0.5, label=c)
        for i, val in enumerate(mdl_agg[f"{c}_iou"]):
            ax2.text(i + off, val + 0.013, f"{val:.2f}", ha="center", fontsize=7.8)
    ax2.axhline(0.50, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(xm); ax2.set_xticklabels(model_order, fontsize=9.8, fontweight="bold", rotation=m_rot, ha=m_ha)
    ax2.set_ylim(0, 0.94)
    ax2.set_ylabel("Per-Car Mean IoU", fontsize=10.2, fontweight="bold")
    ax2.set_title("(B) Per-Car Generalization by Neural Network Model", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=min(4, len(cars)), fontsize=8.4, frameon=True)

    ax3_r = ax3.twinx()
    w2 = 0.35
    if has_shape:
        ax3.bar(xm - w2 / 2, mdl_agg["mean_shift"], width=w2, color="#4E79A7", edgecolor="#222222", linewidth=0.7, alpha=0.88)
        for i, r in mdl_agg.iterrows():
            ax3.text(i - w2 / 2, r["mean_shift"] + 2.0, f"{r['mean_shift']:.1f}", ha="center", va="bottom", fontsize=8.1)
        ax3.set_ylim(0, max(120, mdl_agg["mean_shift"].max() * 1.25))
        ax3.set_ylabel("Mean Centroid Shift in px (Lower = Better)", fontsize=10.2, fontweight="bold", color="#2B4C7E")
        m_lbl = "Mean Centroid Shift (px)"
    else:
        ax3.bar(xm - w2 / 2, mdl_agg["pass_pct"], width=w2, color="#4E79A7", edgecolor="#222222", linewidth=0.7, alpha=0.88)
        ax3.set_ylim(0, 105); ax3.set_ylabel("Pass Rate (%)", fontsize=10.2, fontweight="bold", color="#2B4C7E")
        m_lbl = "Pass Rate (%)"
    ax3_r.bar(xm + w2 / 2, mdl_agg["fail_pct"], width=w2, color="#E15759", edgecolor="#222222", linewidth=0.7, alpha=0.88)
    for i, r in mdl_agg.iterrows():
        ax3_r.text(i + w2 / 2, r["fail_pct"] + 0.4, f"{r['fail_pct']:.1f}%\n({int(r['fail_cnt'])})", ha="center", va="bottom", fontsize=7.8)
    ax3.set_xticks(xm); ax3.set_xticklabels(model_order, fontsize=9.8, fontweight="bold", rotation=m_rot, ha=m_ha)
    ax3_r.set_ylim(0, max(10, mdl_agg["fail_pct"].max() * 1.35))
    ax3_r.set_ylabel("Failure Rate: IoU < 0.30 (%)", fontsize=10.2, fontweight="bold", color="#A52A2A")
    ax3_r.grid(False)
    ax3.set_title("(C) Spatial Drift & Failure Rate by Model", fontsize=12, fontweight="bold", pad=10)
    ax3.legend(handles=[mpatches.Patch(facecolor="#4E79A7", edgecolor="#222222", label=m_lbl),
                        mpatches.Patch(facecolor="#E15759", edgecolor="#222222", label="Failure Rate: IoU < 0.30 (%) [count]")],
               loc="upper left", fontsize=8.4, frameon=True)

    for idx_m, r in mdl_agg.iterrows():
        m = r["model"]
        sz = max(120, (0.30 - r["frame_std"]) * 3800)
        ax4.scatter(r["fps"], r["mean_iou"], s=sz, c=mdl_colors[m], edgecolor="#111111", linewidth=1.4, alpha=0.86, zorder=4)
        dy = 10 if idx_m % 2 == 0 else -24
        ax4.annotate(f"{m}\nIoU={r['mean_iou']:.3f} | {r['fps']:.1f} FPS\nStd={r['frame_std']:.3f}",
                     (r["fps"], r["mean_iou"]), xytext=(10, dy), textcoords="offset points", fontsize=8.0, zorder=6)
    ax4.axvline(30.0, color="#2CA02C", linestyle="--", linewidth=1.3, alpha=0.8, label="30 FPS Real-Time Line")
    ax4.set_xlim(max(1, mdl_agg["fps"].min() - 1.5), mdl_agg["fps"].max() + 3.5)
    ax4.set_ylim(mdl_agg["mean_iou"].min() - 0.025, mdl_agg["mean_iou"].max() + 0.025)
    ax4.set_xlabel("Steady-State Inference Speed (FPS, Right = Faster)", fontsize=10.2, fontweight="bold")
    ax4.set_ylabel("Mean IoU Across AoAs (Top = Higher)", fontsize=10.2, fontweight="bold")
    ax4.set_title("(D) Accuracy vs. Speed vs. Stability (Larger Circle = Lower Frame Std)", fontsize=12, fontweight="bold", pad=10)
    ax4.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(f"Neural Network Architecture Comparison: {' -> '.join(model_order)}", fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    p07 = out_dir / "07_model_comparison.png"
    plt.savefig(p07, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p07)

    # ------------------------------------------------------------------
    # FIG 08: Joint AoA x Model Factorial Analysis (2x2)
    # ------------------------------------------------------------------
    valid_runs = runs[(runs["aoa"].isin(aoa_order)) & (runs["model"].isin(model_order))]
    piv_iou = valid_runs.pivot_table(index="aoa", columns="model", values="mean_iou", aggfunc="mean").reindex(index=aoa_order, columns=model_order)
    piv_ver = valid_runs.pivot_table(index="aoa", columns="model", values="version", aggfunc="first").reindex(index=aoa_order, columns=model_order)
    piv_fail = valid_runs.pivot_table(index="aoa", columns="model", values="lt_03", aggfunc="mean").reindex(index=aoa_order, columns=model_order)
    piv_iou_m = piv_iou.copy()
    piv_iou_m["AoA Avg"] = piv_iou.mean(axis=1)
    piv_iou_m.loc["Model Avg"] = piv_iou_m.mean(axis=0)

    annot_iou = np.empty(piv_iou_m.shape, dtype=object)
    for i in range(piv_iou_m.shape[0]):
        for j in range(piv_iou_m.shape[1]):
            val = piv_iou_m.iloc[i, j]
            if pd.isna(val):
                annot_iou[i, j] = "N/A"
            elif i < len(aoa_order) and j < len(model_order):
                vn = piv_ver.iloc[i, j]
                fc = piv_fail.iloc[i, j]
                annot_iou[i, j] = f"{val:.4f}\n({vn} | f:{int(fc)})"
            else:
                annot_iou[i, j] = f"Avg\n{val:.4f}"

    fig = plt.figure(figsize=(18.0, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], width_ratios=[1.1, 1.0], hspace=0.32, wspace=0.18)
    ax1, ax2, ax3, ax4 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    sns.heatmap(piv_iou_m, annot=annot_iou, fmt="", cmap="YlGnBu",
                linewidths=1.2, linecolor="white", cbar_kws={"label": "Mean IoU"},
                annot_kws={"size": 8.2, "weight": "bold"}, ax=ax1)
    ax1.axhline(len(aoa_order), color="#111111", linewidth=2.3)
    ax1.axvline(len(model_order), color="#111111", linewidth=2.3)
    ax1.set_title("(A) AoA × Model Matrix: Mean IoU (with Version & Fail Count)", fontsize=12, fontweight="bold", pad=8)
    ax1.set_xlabel(""); ax1.set_ylabel("AoA Signal Processing", fontsize=10.5, fontweight="bold")
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=18, ha="right", fontweight="bold")
    ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0, fontweight="bold")

    sec_col = "mean_shift" if has_shape else "mean_dice"
    piv_sec = valid_runs.pivot_table(index="aoa", columns="model", values=sec_col, aggfunc="mean").reindex(index=aoa_order, columns=model_order)
    piv_sec_m = piv_sec.copy()
    piv_sec_m["AoA Avg"] = piv_sec.mean(axis=1)
    piv_sec_m.loc["Model Avg"] = piv_sec_m.mean(axis=0)
    annot_sec = np.empty(piv_sec_m.shape, dtype=object)
    for i in range(piv_sec_m.shape[0]):
        for j in range(piv_sec_m.shape[1]):
            val = piv_sec_m.iloc[i, j]
            if pd.isna(val):
                annot_sec[i, j] = "N/A"
            elif i < len(aoa_order) and j < len(model_order):
                vn = piv_ver.iloc[i, j]
                annot_sec[i, j] = f"{val:.1f} px\n({vn})" if has_shape else f"{val:.4f}\n({vn})"
            else:
                annot_sec[i, j] = f"Avg\n{val:.1f} px" if has_shape else f"Avg\n{val:.4f}"

    sns.heatmap(piv_sec_m, annot=annot_sec, fmt="", cmap="YlOrRd" if has_shape else "YlGn",
                linewidths=1.2, linecolor="white", cbar_kws={"label": "Mean Shift (px)" if has_shape else "Mean Dice"},
                annot_kws={"size": 8.2, "weight": "bold"}, ax=ax2)
    ax2.axhline(len(aoa_order), color="#111111", linewidth=2.3)
    ax2.axvline(len(model_order), color="#111111", linewidth=2.3)
    ax2.set_title("(B) AoA × Model Matrix: Spatial Shift (Lower = Better)" if has_shape else "(B) AoA × Model Matrix: Mean Dice",
                  fontsize=12, fontweight="bold", pad=8)
    ax2.set_xlabel(""); ax2.set_ylabel("")
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=18, ha="right", fontweight="bold")
    ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0, fontweight="bold")

    # (C) Interaction Line Profile
    best_a = aoa_agg.loc[aoa_agg["mean_iou"].idxmax(), "aoa"]
    for a in aoa_order:
        vals = [piv_iou.loc[a, m] for m in model_order]
        ax3.plot(xm, vals, color=aoa_colors[a], marker=aoa_markers[a], markersize=8.5,
                 linewidth=2.8 if a == best_a else 1.8, markeredgecolor="#111111",
                 label=f"{a} (Avg={piv_iou.loc[a].mean():.3f})")
    ax3.axhline(0.60, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    ax3.set_xticks(xm); ax3.set_xticklabels(model_order, fontsize=10.0, fontweight="bold")
    ax3.set_ylabel("Mean IoU", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Neural Network Model Architecture", fontsize=10.5, fontweight="bold")
    ax3.set_title("(C) AoA × Model Interaction Profile (Synergy & Sensitivity)", fontsize=12, fontweight="bold", pad=8)
    ax3.legend(loc="lower left", ncol=2, fontsize=8.5, frameon=True)

    # (D) Variance Attribution
    if not vd_df.empty:
        yv = np.arange(len(vd_df))
        ax4.barh(yv, vd_df["AoA_pct"], color="#2E8B57", edgecolor="white", height=0.55, label="Signal Processing (AoA)")
        ax4.barh(yv, vd_df["Model_pct"], left=vd_df["AoA_pct"], color="#1F77B4", edgecolor="white", height=0.55, label="Neural Network (Model)")
        ax4.barh(yv, vd_df["Interaction_pct"], left=vd_df["AoA_pct"] + vd_df["Model_pct"], color="#F28E2B", edgecolor="white", height=0.55, label="AoA × Model Interaction")
        for i, r in vd_df.iterrows():
            if r["AoA_pct"] >= 8:
                ax4.text(r["AoA_pct"] / 2, i, f"{r['AoA_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
            if r["Model_pct"] >= 8:
                ax4.text(r["AoA_pct"] + r["Model_pct"] / 2, i, f"{r['Model_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
            if r["Interaction_pct"] >= 8:
                ax4.text(r["AoA_pct"] + r["Model_pct"] + r["Interaction_pct"] / 2, i, f"{r['Interaction_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        ax4.set_yticks(yv); ax4.set_yticklabels(vd_df["Metric"], fontsize=10.0, fontweight="bold")
        ax4.invert_yaxis(); ax4.set_xlim(0, 100)
        ax4.set_xlabel("Share of Performance Variance Explained (%)", fontsize=10.5, fontweight="bold")
        ax4.set_title("(D) Variance Attribution: Signal Processing vs. Neural Network", fontsize=12, fontweight="bold", pad=8)
        ax4.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8.6, frameon=True)

    fig.suptitle(f"Joint Factorial Analysis: {len(aoa_order)} AoA Algorithms × {len(model_order)} Neural Network Models",
                 fontsize=14.2, fontweight="bold", y=0.985)
    p08 = out_dir / "08_aoa_x_model_interaction.png"
    plt.savefig(p08, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p08)

    # ------------------------------------------------------------------
    # FIG 09: 6-Axis Model Radar + Pooled Distributions
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(17.2, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], hspace=0.34, wspace=0.22)
    ax_rad = fig.add_subplot(gs[:, 0], polar=True)
    ax_bp1 = fig.add_subplot(gs[0, 1])
    ax_bp2 = fig.add_subplot(gs[1, 1])

    hardest_car = car_avg_scores[0][0] if car_avg_scores else cars[0]
    radar_cols = [
        ("Mean IoU\n(Accuracy)", mdl_agg["mean_iou"].values),
        ("Low Drift\n(Inv. Shift)" if has_shape else "Pass Rate\n(IoU≥0.5)", -mdl_agg["mean_shift"].values if has_shape else mdl_agg["pass_pct"].values),
        ("Stability\n(Inv. Std)", -mdl_agg["frame_std"].values),
        (f"Hard Target\n({hardest_car} IoU)", mdl_agg[f"{hardest_car}_iou"].values),
        ("Shape Quality\n(Solidity)" if has_shape else "Mean Dice", mdl_agg["mean_sol"].values if has_shape else mdl_agg["mean_dice"].values),
        ("Speed\n(FPS)", mdl_agg["fps"].values),
    ]
    axes_names = [rc[0] for rc in radar_cols]
    raw_rad = pd.DataFrame({rc[0]: rc[1] for rc in radar_cols}, index=model_order)
    norm_rad = pd.DataFrame(index=model_order)
    for c in raw_rad.columns:
        mn, mx = raw_rad[c].min(), raw_rad[c].max()
        norm_rad[c] = 0.25 + 0.75 * (raw_rad[c] - mn) / max(mx - mn, 1e-9)

    angles = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False).tolist()
    angles += angles[:1]
    top3_models = set(mdl_agg.nlargest(min(3, len(mdl_agg)), "mean_iou")["model"].tolist())
    for m in model_order:
        vals = norm_rad.loc[m].tolist() + [norm_rad.loc[m].iloc[0]]
        is_k = m in top3_models
        ax_rad.plot(angles, vals, color=mdl_colors[m], lw=2.5 if is_k else 1.4, ls="-" if is_k else "--", label=m, zorder=4 if is_k else 2)
        if is_k:
            ax_rad.fill(angles, vals, color=mdl_colors[m], alpha=0.10)
    ax_rad.set_theta_offset(np.pi / 2); ax_rad.set_theta_direction(-1)
    ax_rad.set_xticks(angles[:-1]); ax_rad.set_xticklabels(axes_names, fontsize=9.6, fontweight="bold")
    ax_rad.set_ylim(0, 1.08); ax_rad.set_yticks([0.25, 0.50, 0.75, 1.00]); ax_rad.set_yticklabels(["Min", "", "", "Best"], fontsize=8.2, color="#666666")
    ax_rad.set_title("(A) 6-Axis Normalized Capability Profile by Model", fontsize=12.0, fontweight="bold", pad=22)
    ax_rad.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.8, frameon=True)

    df_aoa_v = df[df["aoa"].isin(aoa_order)]
    sns.boxplot(data=df_aoa_v, x="aoa", y="iou", order=aoa_order, palette=aoa_colors,
                width=0.52, showfliers=False, boxprops=dict(alpha=0.78), ax=ax_bp1)
    sns.stripplot(data=df_aoa_v, x="aoa", y="iou", order=aoa_order, color="#222222", alpha=0.18, size=2.3, jitter=0.22, ax=ax_bp1)
    ax_bp1.scatter(xa, aoa_agg["mean_iou"], color="#FFD700", edgecolor="#111111", marker="D", s=55, zorder=5)
    ax_bp1.axhline(0.50, color="#2CA02C", linestyle="--", lw=1.0, alpha=0.8)
    ax_bp1.axhline(0.30, color="#D62728", linestyle=":", lw=1.2, alpha=0.85)
    for i, r in aoa_agg.iterrows():
        ax_bp1.text(i, 0.94, f"Mean={r['mean_iou']:.3f} | Fail={r['fail_pct']:.1f}%", ha="center", fontsize=8.3,
                    fontweight="bold" if r["aoa"] == best_a else "normal")
    ax_bp1.set_ylim(-0.04, 1.03); ax_bp1.set_xlabel(""); ax_bp1.set_ylabel("Frame IoU", fontsize=10.5, fontweight="bold")
    ax_bp1.set_title("(B) Pooled Frame IoU Distribution by AoA", fontsize=11.8, fontweight="bold", pad=8)
    for lbl in ax_bp1.get_xticklabels():
        lbl.set_fontweight("bold")

    df_mdl_v = df[df["model"].isin(model_order)]
    sns.boxplot(data=df_mdl_v, x="model", y="iou", order=model_order, palette=mdl_colors,
                width=0.55, showfliers=False, boxprops=dict(alpha=0.78), ax=ax_bp2)
    sns.stripplot(data=df_mdl_v, x="model", y="iou", order=model_order, color="#222222", alpha=0.20, size=2.3, jitter=0.22, ax=ax_bp2)
    ax_bp2.scatter(xm, mdl_agg["mean_iou"], color="#FFD700", edgecolor="#111111", marker="D", s=55, zorder=5, label="Mean IoU")
    ax_bp2.axhline(0.50, color="#2CA02C", linestyle="--", lw=1.0, alpha=0.8, label="IoU = 0.50")
    ax_bp2.axhline(0.30, color="#D62728", linestyle=":", lw=1.2, alpha=0.85, label="Failure (0.30)")
    for i, r in mdl_agg.iterrows():
        ax_bp2.text(i, 0.94, f"{r['mean_iou']:.3f}\n({r['fail_pct']:.1f}%)", ha="center", fontsize=7.9,
                    fontweight="bold" if r["model"] in top3_models else "normal")
    ax_bp2.set_ylim(-0.04, 1.05); ax_bp2.set_xlabel(""); ax_bp2.set_ylabel("Frame IoU", fontsize=10.5, fontweight="bold")
    ax_bp2.set_title("(C) Pooled Frame IoU Distribution by Model (Top = Mean & Fail %)", fontsize=11.8, fontweight="bold", pad=8)
    for lbl in ax_bp2.get_xticklabels():
        lbl.set_fontweight("bold")
    ax_bp2.legend(loc="lower left", ncol=3, fontsize=8.5, frameon=True)

    fig.suptitle("Multi-Dimensional Capability Profile & Pooled Frame-Level Distributions (AoA vs. Neural Network)",
                 fontsize=14, fontweight="bold", y=0.985)
    p09 = out_dir / "09_model_radar_and_distributions.png"
    plt.savefig(p09, dpi=180, bbox_inches="tight")
    plt.close()
    saved.append(p09)

    return saved


# ============================================================================
# 6. 自動產出文字／Markdown 統計分析報告
# ============================================================================
def write_markdown_report(
    runs: pd.DataFrame,
    aoa_agg: pd.DataFrame,
    mdl_agg: pd.DataFrame,
    aoa_tests: pd.DataFrame,
    mdl_tests: pd.DataFrame,
    vd_df: pd.DataFrame,
    cars: List[str],
    has_shape: bool,
    pareto_vers: set,
    out_path: Path,
):
    best_run = runs.loc[runs["mean_iou"].idxmax()]
    lines = [
        "# Radar 3D-to-2D 實驗自動量化分析報告",
        "",
        f"- **總版本數**：{len(runs)} 組",
        f"- **每組影格數**：{runs['frames'].min()} ~ {runs['frames'].max()} 幀（車型：{', '.join(cars)}）",
        f"- **最高 Mean IoU 單一組合**：`{best_run['version']}`（{best_run['aoa']} + {best_run['model']}，Mean IoU = **{best_run['mean_iou']:.4f}**，Mean Dice = **{best_run['mean_dice']:.4f}**）",
        f"- **帕累托最前緣組合（準確率 vs 穩定度）**：{', '.join(f'`{v}`' for v in sorted(pareto_vers, key=natural_version_sort_key))}",
        "",
        "## 一、全部版本彙總（嚴格版本順序）",
        "",
    ]

    cols_disp = ["version", "aoa", "model", "mean_pts", "mean_iou", "std_iou", "min_iou", "mean_dice"]
    cols_disp += [f"{c}_iou" for c in cars] + ["pass_pct", "lt_03"]
    if has_shape:
        cols_disp += ["mean_shift", "mean_sol", "min_sol", "bad_blobs"]
    cols_disp += ["ms_steady", "fps"]

    def _df_to_md(d: pd.DataFrame) -> str:
        header = "| " + " | ".join(d.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(d.columns)) + " |"
        body = []
        for _, r in d.iterrows():
            vals = []
            for v in r:
                if isinstance(v, (float, np.floating)):
                    vals.append("-" if np.isnan(v) else (f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"))
                else:
                    vals.append(str(v))
            body.append("| " + " | ".join(vals) + " |")
        return "\n".join([header, sep] + body)

    lines.append(_df_to_md(runs[cols_disp]))
    lines.append("")

    if not aoa_agg.empty:
        lines += ["## 二、前端訊號處理（AoA）比較", "", _df_to_md(aoa_agg), ""]
    if not aoa_tests.empty:
        lines += ["### AoA 配對統計檢定（Wilcoxon & Paired t-test）", "", _df_to_md(aoa_tests), ""]
    if not mdl_agg.empty:
        lines += ["## 三、後端神經網路模型（Model）比較", "", _df_to_md(mdl_agg), ""]
    if not mdl_tests.empty:
        lines += ["### 神經網路配對統計檢定（Wilcoxon & Paired t-test）", "", _df_to_md(mdl_tests), ""]
    if not vd_df.empty:
        lines += ["## 四、二因子變異數歸因（AoA vs. Model vs. Interaction）", "", _df_to_md(vd_df), ""]

    out_path.write_text("\n".join(lines), encoding="utf-8-sig")


# ============================================================================
# 7. 自動產出動態公式化 Excel 儀表板活頁簿 (.xlsx)
# ============================================================================
def build_excel_workbook(
    df: pd.DataFrame,
    ver_order: List[str],
    aoa_order: List[str],
    model_order: List[str],
    cars: List[str],
    mapping: Dict[str, Tuple[str, str]],
    out_xlsx: Path,
):
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.formatting.rule import ColorScaleRule, DataBarRule
    from openpyxl.chart import BarChart, ScatterChart, Reference, Series
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = openpyxl.Workbook()

    # 統一樣式（沉穩藍灰學術報告配色）
    NAVY = "1B365D"
    SLATE = "334E68"
    SUBHDR = "D9E2EC"
    ZEBRA = "F7F9FC"
    ACCENT_BG = "EBF4FF"
    BORDER_CLR = "CBD5E1"
    DARK_TEXT = "102A43"

    thin_side = Side(style="thin", color=BORDER_CLR)
    med_navy = Side(style="medium", color=NAVY)
    grid_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    hdr_border = Border(left=thin_side, right=thin_side, top=med_navy, bottom=med_navy)

    f_title = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
    f_sub = Font(name="Calibri", size=10, italic=True, color="E2E8F0")
    f_sec = Font(name="Calibri", size=11, bold=True, color=NAVY)
    f_hdr = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    f_data = Font(name="Calibri", size=10, color=DARK_TEXT)
    f_bold = Font(name="Calibri", size=10, bold=True, color=DARK_TEXT)
    f_kpi_lbl = Font(name="Calibri", size=9, bold=True, color=SLATE)
    f_kpi_val = Font(name="Calibri", size=14, bold=True, color=NAVY)

    fill_navy = PatternFill("solid", fgColor=NAVY)
    fill_slate = PatternFill("solid", fgColor=SLATE)
    fill_sub = PatternFill("solid", fgColor=SUBHDR)
    fill_zebra = PatternFill("solid", fgColor=ZEBRA)
    fill_white = PatternFill("solid", fgColor="FFFFFF")
    fill_kpi = PatternFill("solid", fgColor=ACCENT_BG)
    fill_note = PatternFill("solid", fgColor="FFFBEB")

    align_c = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_l = Alignment(horizontal="left", vertical="center", wrap_text=True)
    align_r = Alignment(horizontal="right", vertical="center")

    def style_banner(ws, title: str, subtitle: str, max_col: int):
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
        c1 = ws.cell(1, 1, title)
        c2 = ws.cell(2, 1, subtitle)
        c1.font = f_title; c1.fill = fill_navy; c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        c2.font = f_sub;   c2.fill = fill_slate; c2.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[1].height = 30
        ws.row_dimensions[2].height = 20

    # 建立六張工作表
    ws_dash  = wb.active
    ws_dash.title = "Dashboard"
    ws_ver   = wb.create_sheet("Version_Summary")
    ws_aoa   = wb.create_sheet("AoA_Comparison")
    ws_mdl   = wb.create_sheet("Model_Comparison")
    ws_map   = wb.create_sheet("Mapping_Config")
    ws_raw   = wb.create_sheet("Raw_Data")

    # 預留未來貼上新資料的最大公式列上限（支援超過 120 組實驗 × 41 幀）
    RAW_MAX_ROW = max(5000, len(df) + 2000)
    MAP_MAX_ROW = max(120, len(ver_order) + 60)

    # 確保 Raw_Data 固定 17 個標準欄位（即使輸入缺少形狀欄也保留位置，讓公式不位移）
    raw_base_cols = [
        "version", "car_folder", "mat_file", "pred_file", "gt_file",
        "num_points", "white_ratio_pct", "elapsed_ms", "iou", "dice",
        "precision", "recall", "pixel_acc", "num_blobs", "solidity",
        "pred_aspect_ratio", "centroid_shift_px",
    ]
    helper_cols = ["AoA", "Model", "Pass_05", "Fail_03", "Bad_Blob", "Is_Steady"]
    # 欄位索引對應：
    # A=version, B=car_folder, F=num_points, H=elapsed_ms, I=iou, J=dice, K=precision,
    # L=recall, M=pixel_acc, N=num_blobs, O=solidity, P=pred_aspect_ratio, Q=centroid_shift_px
    # R=AoA, S=Model, T=Pass_05, U=Fail_03, V=Bad_Blob, W=Is_Steady

    # ------------------------------------------------------------------
    # TAB 6: Raw_Data
    # ------------------------------------------------------------------
    for ci, col_name in enumerate(raw_base_cols + helper_cols, start=1):
        cell = ws_raw.cell(1, ci, col_name)
        cell.font = f_hdr
        cell.fill = fill_navy if ci <= 17 else fill_slate
        cell.alignment = align_c
        cell.border = hdr_border
    ws_raw.row_dimensions[1].height = 24

    for idx_r, row in df.iterrows():
        er = idx_r + 2
        for ci, cname in enumerate(raw_base_cols, start=1):
            val = row[cname] if cname in df.columns else None
            if pd.isna(val):
                val = None
            elif isinstance(val, (np.floating, np.integer)):
                val = val.item()
            ws_raw.cell(er, ci, val)

        # 6 個動態公式輔助欄（未來貼上新數據時直接向下拉滿即可自動更新所有活頁簿）
        ws_raw.cell(er, 18, f'=IF(A{er}="","",IFERROR(INDEX(Mapping_Config!$B$2:$B${MAP_MAX_ROW},MATCH(A{er},Mapping_Config!$A$2:$A${MAP_MAX_ROW},0)),"Unmapped"))')
        ws_raw.cell(er, 19, f'=IF(A{er}="","",IFERROR(INDEX(Mapping_Config!$C$2:$C${MAP_MAX_ROW},MATCH(A{er},Mapping_Config!$A$2:$A${MAP_MAX_ROW},0)),"Unmapped"))')
        ws_raw.cell(er, 20, f'=IF(ISNUMBER(I{er}),IF(I{er}>=0.5,1,0),"")')
        ws_raw.cell(er, 21, f'=IF(ISNUMBER(I{er}),IF(I{er}<0.3,1,0),"")')
        ws_raw.cell(er, 22, f'=IF(ISNUMBER(N{er}),IF(N{er}<>1,1,0),"")')
        ws_raw.cell(er, 23, f'=IF(A{er}="","",IF(COUNTIF($A$2:A{er},A{er})>1,1,0))')

    ws_raw.freeze_panes = "A2"
    ws_raw.auto_filter.ref = f"A1:W{len(df) + 1}"
    raw_widths = [11, 10, 20, 22, 14, 11, 12, 11, 10, 10, 10, 10, 10, 10, 10, 12, 13, 11, 12, 9, 9, 10, 10]
    for ci, wv in enumerate(raw_widths, start=1):
        ws_raw.column_dimensions[get_column_letter(ci)].width = wv

    # ------------------------------------------------------------------
    # TAB 5: Mapping_Config
    # ------------------------------------------------------------------
    style_banner(ws_map, "Experiment Version Mapping Configuration",
                 "未來新增實驗版本時，請於此表新增「version / AoA / Model」，再將新 CSV 貼入 Raw_Data，所有分析表與圖表會自動更新。", 5)
    map_hdrs = ["version", "AoA", "Model", "Display_Order", "Notes"]
    for ci, h in enumerate(map_hdrs, start=1):
        c = ws_map.cell(4, ci, h)
        c.font = f_hdr; c.fill = fill_navy; c.alignment = align_c; c.border = hdr_border
    ws_map.row_dimensions[4].height = 24

    for idx_v, ver in enumerate(ver_order):
        er = 5 + idx_v
        aoa_v, mdl_v = mapping.get(ver, ("Unmapped", "Unmapped"))
        vals = [ver, aoa_v, mdl_v, idx_v + 1, ""]
        fill = fill_zebra if idx_v % 2 == 1 else fill_white
        for ci, v in enumerate(vals, start=1):
            c = ws_map.cell(er, ci, v)
            c.font = f_bold if ci == 1 else f_data
            c.fill = fill; c.border = grid_border
            c.alignment = align_c if ci <= 4 else align_l
    # 額外預留 15 個空白格式化列方便新增未來版本
    for extra_i in range(15):
        er = 5 + len(ver_order) + extra_i
        for ci in range(1, 6):
            c = ws_map.cell(er, ci, None)
            c.font = f_data; c.border = grid_border; c.alignment = align_c if ci <= 4 else align_l

    # 修正 Raw_Data 的 MATCH 範圍指向 Mapping_Config 第 5 列開始
    for idx_r in range(len(df)):
        er = idx_r + 2
        ws_raw.cell(er, 18, f'=IF(A{er}="","",IFERROR(INDEX(Mapping_Config!$B$5:$B${MAP_MAX_ROW},MATCH(A{er},Mapping_Config!$A$5:$A${MAP_MAX_ROW},0)),"Unmapped"))')
        ws_raw.cell(er, 19, f'=IF(A{er}="","",IFERROR(INDEX(Mapping_Config!$C$5:$C${MAP_MAX_ROW},MATCH(A{er},Mapping_Config!$A$5:$A${MAP_MAX_ROW},0)),"Unmapped"))')

    # 加入非強制性下拉清單（允許使用者日後鍵入新 AoA / Model 名稱）
    dv_aoa = DataValidation(type="list", formula1=f'"{",".join(aoa_order)}"', allow_blank=True)
    dv_aoa.errorStyle = "information"
    ws_map.add_data_validation(dv_aoa)
    dv_aoa.add(f"B5:B{5 + len(ver_order) + 14}")

    dv_mdl = DataValidation(type="list", formula1=f'"{",".join(model_order)}"', allow_blank=True)
    dv_mdl.errorStyle = "information"
    ws_map.add_data_validation(dv_mdl)
    dv_mdl.add(f"C5:C{5 + len(ver_order) + 14}")

    ws_map.freeze_panes = "A5"
    for ci, wv in enumerate([16, 14, 16, 15, 34], start=1):
        ws_map.column_dimensions[get_column_letter(ci)].width = wv

    # ------------------------------------------------------------------
    # TAB 2: Version_Summary (嚴格版本順序 + 10 列預留空白槽)
    # ------------------------------------------------------------------
    ver_extra_slots = 10
    ver_end_row = 4 + len(ver_order) + ver_extra_slots
    car_cols_hdr = [f"{c} IoU" for c in cars]
    ver_hdrs = [
        "Version", "AoA", "Model", "Frames", "Mean Pts",
        "Mean IoU", "Mean Dice", "Precision", "Recall", "Pixel Acc",
    ] + car_cols_hdr + [
        "Pass ≥0.5 (%)", "Fail <0.3 (Cnt)", "Fail <0.3 (%)",
        "Mean Shift (px)", "Mean Solidity", "Bad Blobs",
        "Steady (ms)", "Steady FPS", "IoU Rank",
    ]
    n_ver_cols = len(ver_hdrs)
    style_banner(ws_ver, "Version-Level Performance Summary (Strict Version Order)",
                 "所有指標皆由 Raw_Data 動態公式自動彙總；下方已預留空白列，於 Mapping_Config 與此欄填入新版本名稱即可自動計算。", n_ver_cols)

    for ci, h in enumerate(ver_hdrs, start=1):
        c = ws_ver.cell(4, ci, h)
        c.font = f_hdr; c.fill = fill_navy; c.alignment = align_c; c.border = hdr_border
    ws_ver.row_dimensions[4].height = 28

    col_iou_letter = "F"
    col_pass_idx = 11 + len(cars)
    col_fail_cnt_idx = col_pass_idx + 1
    col_fail_pct_idx = col_pass_idx + 2
    col_shift_idx = col_pass_idx + 3
    col_sol_idx = col_pass_idx + 4
    col_blob_idx = col_pass_idx + 5
    col_ms_idx = col_pass_idx + 6
    col_fps_idx = col_pass_idx + 7
    col_rank_idx = col_pass_idx + 8

    for idx_v in range(len(ver_order) + ver_extra_slots):
        er = 5 + idx_v
        ver_val = ver_order[idx_v] if idx_v < len(ver_order) else None
        fill = fill_zebra if idx_v % 2 == 1 else fill_white

        ws_ver.cell(er, 1, ver_val)
        ws_ver.cell(er, 2, f'=IF(A{er}="","",IFERROR(INDEX(Mapping_Config!$B$5:$B${MAP_MAX_ROW},MATCH(A{er},Mapping_Config!$A$5:$A${MAP_MAX_ROW},0)),"Unmapped"))')
        ws_ver.cell(er, 3, f'=IF(A{er}="","",IFERROR(INDEX(Mapping_Config!$C$5:$C${MAP_MAX_ROW},MATCH(A{er},Mapping_Config!$A$5:$A${MAP_MAX_ROW},0)),"Unmapped"))')
        ws_ver.cell(er, 4, f'=IF(A{er}="","",COUNTIF(Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}))')
        ws_ver.cell(er, 5, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$F$2:$F${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, 6, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$I$2:$I${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, 7, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$J$2:$J${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, 8, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$K$2:$K${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, 9, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$L$2:$L${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, 10, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$M$2:$M${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')

        for ci_c, car in enumerate(cars):
            ws_ver.cell(er, 11 + ci_c, f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$I$2:$I${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er},Raw_Data!$B$2:$B${RAW_MAX_ROW},"{car}"),""))')

        fc_let = get_column_letter(col_fail_cnt_idx)
        ms_let = get_column_letter(col_ms_idx)
        ws_ver.cell(er, col_pass_idx,     f'=IF(OR(A{er}="",D{er}=0),"",COUNTIFS(Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er},Raw_Data!$T$2:$T${RAW_MAX_ROW},1)/D{er})')
        ws_ver.cell(er, col_fail_cnt_idx, f'=IF(OR(A{er}="",D{er}=0),"",COUNTIFS(Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er},Raw_Data!$U$2:$U${RAW_MAX_ROW},1))')
        ws_ver.cell(er, col_fail_pct_idx, f'=IF(OR(A{er}="",D{er}=0),"",{fc_let}{er}/D{er})')
        ws_ver.cell(er, col_shift_idx,    f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$Q$2:$Q${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, col_sol_idx,      f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$O$2:$O${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er}),""))')
        ws_ver.cell(er, col_blob_idx,     f'=IF(OR(A{er}="",D{er}=0),"",COUNTIFS(Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er},Raw_Data!$V$2:$V${RAW_MAX_ROW},1))')
        ws_ver.cell(er, col_ms_idx,       f'=IF(OR(A{er}="",D{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$H$2:$H${RAW_MAX_ROW},Raw_Data!$A$2:$A${RAW_MAX_ROW},A{er},Raw_Data!$W$2:$W${RAW_MAX_ROW},1),""))')
        ws_ver.cell(er, col_fps_idx,      f'=IF({ms_let}{er}="","",IFERROR(1000/{ms_let}{er},""))')
        ws_ver.cell(er, col_rank_idx,     f'=IF(F{er}="","",RANK(F{er},$F$5:$F${ver_end_row}))')

        for ci in range(1, n_ver_cols + 1):
            c = ws_ver.cell(er, ci)
            c.font = f_bold if ci in (1, 6) else f_data
            c.fill = fill; c.border = grid_border
            c.alignment = align_c if ci <= 4 or ci in (col_fail_cnt_idx, col_blob_idx, col_rank_idx) else align_r
            if ci in (6, 7, 8, 9, 10, col_sol_idx) or (11 <= ci < col_pass_idx):
                c.number_format = "0.0000"
            elif ci in (col_pass_idx, col_fail_pct_idx):
                c.number_format = "0.0%"
            elif ci in (5, col_shift_idx, col_ms_idx, col_fps_idx):
                c.number_format = "0.0"
            elif ci in (4, col_fail_cnt_idx, col_blob_idx, col_rank_idx):
                c.number_format = "0"

    # 條件格式：Mean IoU（綠高紅低）、Mean Shift（綠低紅高）、Fail Count（資料橫條）
    ws_ver.conditional_formatting.add(
        f"F5:F{ver_end_row}",
        ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B")
    )
    sh_let = get_column_letter(col_shift_idx)
    ws_ver.conditional_formatting.add(
        f"{sh_let}5:{sh_let}{ver_end_row}",
        ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B")
    )
    fc_let = get_column_letter(col_fail_cnt_idx)
    ws_ver.conditional_formatting.add(
        f"{fc_let}5:{fc_let}{ver_end_row}",
        DataBarRule(start_type="num", start_value=0, end_type="max", color="E15759")
    )
    ws_ver.freeze_panes = "D5"
    ws_ver.auto_filter.ref = f"A4:{get_column_letter(n_ver_cols)}{ver_end_row}"
    for ci in range(1, n_ver_cols + 1):
        ws_ver.column_dimensions[get_column_letter(ci)].width = 12.5 if ci >= 5 else (11 if ci <= 2 else 13)

    # ------------------------------------------------------------------
    # Helper to build AoA_Comparison & Model_Comparison sheets
    # ------------------------------------------------------------------
    def _build_factor_sheet(ws, title, subtitle, factor_name, raw_factor_col_letter, items, extra_slots):
        hdrs = [
            factor_name, "Frames", "Mean Pts", "Mean IoU", "Mean Dice",
            "Precision", "Recall",
        ] + [f"{c} IoU" for c in cars] + [
            "Pass ≥0.5 (%)", "Fail <0.3 (Cnt)", "Fail <0.3 (%)",
            "Mean Shift (px)", "Mean Solidity", "Steady (ms)", "Steady FPS", "IoU Rank",
        ]
        nc = len(hdrs)
        style_banner(ws, title, subtitle, nc)
        for ci, h in enumerate(hdrs, start=1):
            c = ws.cell(4, ci, h)
            c.font = f_hdr; c.fill = fill_navy; c.alignment = align_c; c.border = hdr_border
        ws.row_dimensions[4].height = 28

        end_r = 4 + len(items) + extra_slots
        p_idx = 8 + len(cars)
        fc_idx, fp_idx, sh_idx, so_idx, ms_idx, fps_idx, rk_idx = (
            p_idx + 1, p_idx + 2, p_idx + 3, p_idx + 4, p_idx + 5, p_idx + 6, p_idx + 7
        )
        fc_l, ms_l = get_column_letter(fc_idx), get_column_letter(ms_idx)

        for idx_i in range(len(items) + extra_slots):
            er = 5 + idx_i
            key_val = items[idx_i] if idx_i < len(items) else None
            fill = fill_zebra if idx_i % 2 == 1 else fill_white

            ws.cell(er, 1, key_val)
            ws.cell(er, 2, f'=IF(A{er}="","",COUNTIF(Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}))')
            ws.cell(er, 3, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$F$2:$F${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            ws.cell(er, 4, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$I$2:$I${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            ws.cell(er, 5, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$J$2:$J${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            ws.cell(er, 6, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$K$2:$K${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            ws.cell(er, 7, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$L$2:$L${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            for ci_c, car in enumerate(cars):
                ws.cell(er, 8 + ci_c, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$I$2:$I${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er},Raw_Data!$B$2:$B${RAW_MAX_ROW},"{car}"),""))')
            ws.cell(er, p_idx,  f'=IF(OR(A{er}="",B{er}=0),"",COUNTIFS(Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er},Raw_Data!$T$2:$T${RAW_MAX_ROW},1)/B{er})')
            ws.cell(er, fc_idx, f'=IF(OR(A{er}="",B{er}=0),"",COUNTIFS(Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er},Raw_Data!$U$2:$U${RAW_MAX_ROW},1))')
            ws.cell(er, fp_idx, f'=IF(OR(A{er}="",B{er}=0),"",{fc_l}{er}/B{er})')
            ws.cell(er, sh_idx, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$Q$2:$Q${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            ws.cell(er, so_idx, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$O$2:$O${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er}),""))')
            ws.cell(er, ms_idx, f'=IF(OR(A{er}="",B{er}=0),"",IFERROR(AVERAGEIFS(Raw_Data!$H$2:$H${RAW_MAX_ROW},Raw_Data!${raw_factor_col_letter}$2:${raw_factor_col_letter}${RAW_MAX_ROW},A{er},Raw_Data!$W$2:$W${RAW_MAX_ROW},1),""))')
            ws.cell(er, fps_idx, f'=IF({ms_l}{er}="","",IFERROR(1000/{ms_l}{er},""))')
            ws.cell(er, rk_idx,  f'=IF(D{er}="","",RANK(D{er},$D$5:$D${end_r}))')

            for ci in range(1, nc + 1):
                c = ws.cell(er, ci)
                c.font = f_bold if ci in (1, 4) else f_data
                c.fill = fill; c.border = grid_border
                c.alignment = align_c if ci in (1, 2, fc_idx, rk_idx) else align_r
                if ci in (4, 5, 6, 7, so_idx) or (8 <= ci < p_idx):
                    c.number_format = "0.0000"
                elif ci in (p_idx, fp_idx):
                    c.number_format = "0.0%"
                elif ci in (3, sh_idx, ms_idx, fps_idx):
                    c.number_format = "0.0"
                elif ci in (2, fc_idx, rk_idx):
                    c.number_format = "0"

        ws.conditional_formatting.add(
            f"D5:D{end_r}",
            ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B")
        )
        ws.freeze_panes = "B5"
        for ci in range(1, nc + 1):
            ws.column_dimensions[get_column_letter(ci)].width = 13.5 if ci > 1 else 14

        # 內嵌兩張原生 Excel 圖表於下方（列 end_r + 3）
        chart_row = end_r + 3
        active_last = 4 + len(items)

        # 圖表 1: Overall IoU & Per-Car IoU
        ch1 = BarChart()
        ch1.type = "col"; ch1.grouping = "clustered"; ch1.style = 10
        ch1.title = f"{factor_name}: Overall & Per-Car Mean IoU"
        ch1.y_axis.title = "Mean IoU"; ch1.y_axis.scaling.min = 0.0; ch1.y_axis.scaling.max = 0.90
        cats = Reference(ws, min_col=1, min_row=5, max_row=active_last)
        # Overall IoU (col 4) + Per-Car cols (8 .. 8+len(cars)-1)
        ch1.add_data(Reference(ws, min_col=4, min_row=4, max_row=active_last), titles_from_data=True)
        ch1.add_data(Reference(ws, min_col=8, max_col=7 + len(cars), min_row=4, max_row=active_last), titles_from_data=True)
        ch1.set_categories(cats)
        ch1.width = 18; ch1.height = 10.5
        ws.add_chart(ch1, f"A{chart_row}")

        # 圖表 2: Spatial Shift (col sh_idx) 或 FPS vs IoU Scatter
        if factor_name == "Model":
            ch2 = ScatterChart()
            ch2.title = "Model Efficiency: Steady FPS vs. Mean IoU"
            ch2.style = 13
            ch2.x_axis.title = "Steady FPS (Higher = Faster)"
            ch2.y_axis.title = "Mean IoU (Higher = Better)"
            xvals = Reference(ws, min_col=fps_idx, min_row=5, max_row=active_last)
            yvals = Reference(ws, min_col=4, min_row=5, max_row=active_last)
            s = Series(yvals, xvals, title="Models")
            s.graphicalProperties.line.noFill = True
            s.marker.symbol = "circle"; s.marker.size = 10
            ch2.series.append(s)
            ch2.legend = None
            ch2.width = 16; ch2.height = 10.5
            ws.add_chart(ch2, f"I{chart_row}")
        else:
            ch2 = BarChart()
            ch2.type = "col"; ch2.grouping = "clustered"; ch2.style = 10
            ch2.title = f"{factor_name}: Mean Centroid Shift (px, Lower = Better)"
            ch2.y_axis.title = "Centroid Shift (px)"
            ch2.add_data(Reference(ws, min_col=sh_idx, min_row=4, max_row=active_last), titles_from_data=True)
            ch2.set_categories(cats)
            ch2.legend = None
            ch2.width = 16; ch2.height = 10.5
            ws.add_chart(ch2, f"I{chart_row}")

        return active_last, sh_idx, fp_idx

    aoa_last, aoa_sh_idx, aoa_fp_idx = _build_factor_sheet(
        ws_aoa, "Signal Processing (AoA) Comparison",
        "跨所有神經網路彙總各 AoA 演算法表現（Capon / SOMP / MUSIC / Bartlett）；下方預留 3 列可供新增 AoA。",
        "AoA", "R", aoa_order, extra_slots=3
    )
    mdl_last, mdl_sh_idx, mdl_fp_idx = _build_factor_sheet(
        ws_mdl, "Neural Network Architecture (Model) Comparison",
        "跨所有 AoA 訊號處理彙總各神經網路架構表現；下方預留 4 列可供新增 SegFormer / U-Net 等新模型。",
        "Model", "S", model_order, extra_slots=4
    )

    # ------------------------------------------------------------------
    # TAB 1: Dashboard (KPI Cards + Dynamic AoA×Model Matrices + 4 Charts)
    # ------------------------------------------------------------------
    dash_max_col = max(10, len(model_order) + 3)
    style_banner(ws_dash, "Radar 3D-to-2D Benchmark Executive Dashboard",
                 "動態儀表板：新增數據只需於 Mapping_Config 補上對應並將 CSV 貼入 Raw_Data（拉齊公式欄 R~W），本頁 KPI、矩陣與圖表自動更新。",
                 dash_max_col)

    # 使用說明提示條（Row 3）
    ws_dash.merge_cells(start_row=3, start_column=1, end_row=3, end_column=dash_max_col)
    note_c = ws_dash.cell(3, 1, "套用新數據 3 步驟：① Mapping_Config 新增版本對應 → ② Raw_Data 最下方貼上新測試列並下拉 R~W 公式 → ③ Version_Summary 新增版本名稱，全活頁簿即時更新。")
    note_c.font = Font(name="Calibri", size=9.5, bold=True, color="92400E")
    note_c.fill = fill_note; note_c.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_dash.row_dimensions[3].height = 20

    # KPI 卡片（Row 5–6）
    kpis = [
        ("Active Experiments", f'=COUNTIF(Version_Summary!D5:D{ver_end_row},">0")', "0"),
        ("Total Test Frames",  f'=COUNT(Raw_Data!I2:I{RAW_MAX_ROW})', "#,##0"),
        ("Overall Mean IoU",   f'=IFERROR(AVERAGE(Raw_Data!I2:I{RAW_MAX_ROW}),0)', "0.0000"),
        ("Best Single Run",    f'=IFERROR(INDEX(Version_Summary!A5:A{ver_end_row},MATCH(MAX(Version_Summary!F5:F{ver_end_row}),Version_Summary!F5:F{ver_end_row},0)),"-")', "@"),
        ("Best Run Mean IoU",  f'=IFERROR(MAX(Version_Summary!F5:F{ver_end_row}),0)', "0.0000"),
        ("Best AoA Method",    f'=IFERROR(INDEX(AoA_Comparison!A5:A{aoa_last+3},MATCH(MAX(AoA_Comparison!D5:D{aoa_last+3}),AoA_Comparison!D5:D{aoa_last+3},0)),"-")', "@"),
        ("Best Model Arch",    f'=IFERROR(INDEX(Model_Comparison!A5:A{mdl_last+4},MATCH(MAX(Model_Comparison!D5:D{mdl_last+4}),Model_Comparison!D5:D{mdl_last+4},0)),"-")', "@"),
    ]
    ws_dash.row_dimensions[5].height = 18
    ws_dash.row_dimensions[6].height = 28
    for idx_k, (klbl, kform, kfmt) in enumerate(kpis, start=1):
        cl = ws_dash.cell(5, idx_k, klbl)
        cv = ws_dash.cell(6, idx_k, kform)
        cl.font = f_kpi_lbl; cl.fill = fill_sub; cl.alignment = align_c; cl.border = grid_border
        cv.font = f_kpi_val; cv.fill = fill_kpi; cv.alignment = align_c; cv.border = grid_border
        cv.number_format = kfmt

    # Matrix A: AoA x Model Mean IoU (Row 8..8+len(aoa_order)+2)
    m_start = 8
    ws_dash.cell(m_start, 1, "Matrix A: AoA × Model Mean IoU (Dynamic Formula Matrix)").font = f_sec
    ws_dash.row_dimensions[m_start].height = 22
    mh_row = m_start + 1
    ws_dash.cell(mh_row, 1, "AoA \\ Model").font = f_hdr
    ws_dash.cell(mh_row, 1).fill = fill_navy; ws_dash.cell(mh_row, 1).alignment = align_c; ws_dash.cell(mh_row, 1).border = hdr_border
    for j, m in enumerate(model_order, start=2):
        c = ws_dash.cell(mh_row, j, m)
        c.font = f_hdr; c.fill = fill_navy; c.alignment = align_c; c.border = hdr_border
    avg_col = len(model_order) + 2
    c_avg = ws_dash.cell(mh_row, avg_col, "AoA Avg")
    c_avg.font = f_hdr; c_avg.fill = fill_slate; c_avg.alignment = align_c; c_avg.border = hdr_border
    ws_dash.row_dimensions[mh_row].height = 24

    m_data_start = mh_row + 1
    for i, a in enumerate(aoa_order):
        rr = m_data_start + i
        ca = ws_dash.cell(rr, 1, a)
        ca.font = f_bold; ca.fill = fill_sub; ca.alignment = align_c; ca.border = grid_border
        for j, m in enumerate(model_order, start=2):
            m_let = get_column_letter(j)
            cell = ws_dash.cell(rr, j, f'=IFERROR(AVERAGEIFS(Raw_Data!$I$2:$I${RAW_MAX_ROW},Raw_Data!$R$2:$R${RAW_MAX_ROW},$A{rr},Raw_Data!$S$2:$S${RAW_MAX_ROW},{m_let}${mh_row}),"")')
            cell.font = f_data; cell.alignment = align_c; cell.border = grid_border; cell.number_format = "0.0000"
        last_m_let = get_column_letter(len(model_order) + 1)
        cr = ws_dash.cell(rr, avg_col, f'=IFERROR(AVERAGE(B{rr}:{last_m_let}{rr}),"")')
        cr.font = f_bold; cr.fill = fill_kpi; cr.alignment = align_c; cr.border = grid_border; cr.number_format = "0.0000"

    m_avg_row = m_data_start + len(aoa_order)
    cm = ws_dash.cell(m_avg_row, 1, "Model Avg")
    cm.font = f_bold; cm.fill = fill_slate; cm.font = f_hdr; cm.alignment = align_c; cm.border = grid_border
    for j in range(2, avg_col + 1):
        jl = get_column_letter(j)
        c = ws_dash.cell(m_avg_row, j, f'=IFERROR(AVERAGE({jl}{m_data_start}:{jl}{m_avg_row-1}),"")')
        c.font = f_bold; c.fill = fill_kpi; c.alignment = align_c; c.border = grid_border; c.number_format = "0.0000"

    ws_dash.conditional_formatting.add(
        f"B{m_data_start}:{get_column_letter(len(model_order)+1)}{m_avg_row-1}",
        ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B")
    )

    # Matrix B: AoA x Model Mean Centroid Shift (px)
    m2_start = m_avg_row + 2
    ws_dash.cell(m2_start, 1, "Matrix B: AoA × Model Mean Centroid Shift in px (Lower = Better)").font = f_sec
    ws_dash.row_dimensions[m2_start].height = 22
    m2h = m2_start + 1
    ws_dash.cell(m2h, 1, "AoA \\ Model").font = f_hdr
    ws_dash.cell(m2h, 1).fill = fill_navy; ws_dash.cell(m2h, 1).alignment = align_c; ws_dash.cell(m2h, 1).border = hdr_border
    for j, m in enumerate(model_order, start=2):
        c = ws_dash.cell(m2h, j, m)
        c.font = f_hdr; c.fill = fill_navy; c.alignment = align_c; c.border = hdr_border
    c_avg2 = ws_dash.cell(m2h, avg_col, "AoA Avg")
    c_avg2.font = f_hdr; c_avg2.fill = fill_slate; c_avg2.alignment = align_c; c_avg2.border = hdr_border
    ws_dash.row_dimensions[m2h].height = 24

    m2_data_start = m2h + 1
    for i, a in enumerate(aoa_order):
        rr = m2_data_start + i
        ca = ws_dash.cell(rr, 1, a)
        ca.font = f_bold; ca.fill = fill_sub; ca.alignment = align_c; ca.border = grid_border
        for j, m in enumerate(model_order, start=2):
            m_let = get_column_letter(j)
            cell = ws_dash.cell(rr, j, f'=IFERROR(AVERAGEIFS(Raw_Data!$Q$2:$Q${RAW_MAX_ROW},Raw_Data!$R$2:$R${RAW_MAX_ROW},$A{rr},Raw_Data!$S$2:$S${RAW_MAX_ROW},{m_let}${m2h}),"")')
            cell.font = f_data; cell.alignment = align_c; cell.border = grid_border; cell.number_format = "0.0"
        last_m_let = get_column_letter(len(model_order) + 1)
        cr = ws_dash.cell(rr, avg_col, f'=IFERROR(AVERAGE(B{rr}:{last_m_let}{rr}),"")')
        cr.font = f_bold; cr.fill = fill_kpi; cr.alignment = align_c; cr.border = grid_border; cr.number_format = "0.0"

    m2_avg_row = m2_data_start + len(aoa_order)
    cm2 = ws_dash.cell(m2_avg_row, 1, "Model Avg")
    cm2.font = f_hdr; cm2.fill = fill_slate; cm2.alignment = align_c; cm2.border = grid_border
    for j in range(2, avg_col + 1):
        jl = get_column_letter(j)
        c = ws_dash.cell(m2_avg_row, j, f'=IFERROR(AVERAGE({jl}{m2_data_start}:{jl}{m2_avg_row-1}),"")')
        c.font = f_bold; c.fill = fill_kpi; c.alignment = align_c; c.border = grid_border; c.number_format = "0.0"

    ws_dash.conditional_formatting.add(
        f"B{m2_data_start}:{get_column_letter(len(model_order)+1)}{m2_avg_row-1}",
        ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B")
    )

    # Dashboard 內嵌 4 張原生動態 Excel 圖表（整齊 2×2 排列於矩陣下方，完全不重疊）
    ver_active_last = 4 + len(ver_order)
    ch_top_row = m2_avg_row + 2

    # Chart D1: Strict Version Order Mean IoU & Dice
    d1 = BarChart()
    d1.type = "col"; d1.grouping = "clustered"; d1.style = 10
    d1.title = "All Versions (Strict Order): Mean IoU & Mean Dice"
    d1.y_axis.title = "Score"; d1.y_axis.scaling.min = 0.40; d1.y_axis.scaling.max = 0.85
    d1.add_data(Reference(ws_ver, min_col=6, max_col=7, min_row=4, max_row=ver_active_last), titles_from_data=True)
    d1.set_categories(Reference(ws_ver, min_col=1, min_row=5, max_row=ver_active_last))
    d1.width = 22; d1.height = 11
    ws_dash.add_chart(d1, f"A{ch_top_row}")

    # Chart D2: Scatter Plot — Mean Centroid Shift vs Mean IoU across all versions
    d2 = ScatterChart()
    d2.title = "Spatial Shift (px) vs. Mean IoU Across All Versions"
    d2.style = 13
    d2.x_axis.title = "Mean Centroid Shift (px, Lower = Better)"
    d2.y_axis.title = "Mean IoU (Higher = Better)"
    sx = Reference(ws_ver, min_col=col_shift_idx, min_row=5, max_row=ver_active_last)
    sy = Reference(ws_ver, min_col=6, min_row=5, max_row=ver_active_last)
    s_d2 = Series(sy, sx, title="Versions")
    s_d2.graphicalProperties.line.noFill = True
    s_d2.marker.symbol = "diamond"; s_d2.marker.size = 8
    d2.series.append(s_d2); d2.legend = None
    d2.width = 18; d2.height = 11
    ws_dash.add_chart(d2, f"G{ch_top_row}")

    # Chart D3: AoA Comparison (Mean IoU & Mean Dice)
    d3 = BarChart()
    d3.type = "col"; d3.grouping = "clustered"; d3.style = 10
    d3.title = "AoA Signal Processing Comparison (Pooled Across Models)"
    d3.y_axis.title = "Score"; d3.y_axis.scaling.min = 0.45; d3.y_axis.scaling.max = 0.80
    d3.add_data(Reference(ws_aoa, min_col=4, max_col=5, min_row=4, max_row=aoa_last), titles_from_data=True)
    d3.set_categories(Reference(ws_aoa, min_col=1, min_row=5, max_row=aoa_last))
    d3.width = 22; d3.height = 10.5
    ws_dash.add_chart(d3, f"A{ch_top_row + 22}")

    # Chart D4: Model Comparison (Mean IoU & Mean Dice)
    d4 = BarChart()
    d4.type = "col"; d4.grouping = "clustered"; d4.style = 10
    d4.title = "Neural Network Architecture Comparison (Pooled Across AoAs)"
    d4.y_axis.title = "Score"; d4.y_axis.scaling.min = 0.45; d4.y_axis.scaling.max = 0.80
    d4.add_data(Reference(ws_mdl, min_col=4, max_col=5, min_row=4, max_row=mdl_last), titles_from_data=True)
    d4.set_categories(Reference(ws_mdl, min_col=1, min_row=5, max_row=mdl_last))
    d4.width = 18; d4.height = 10.5
    ws_dash.add_chart(d4, f"G{ch_top_row + 22}")

    for ci in range(1, dash_max_col + 2):
        ws_dash.column_dimensions[get_column_letter(ci)].width = 16.5 if ci <= 8 else 14
    ws_dash.views.sheetView[0].showGridLines = True

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)


# ============================================================================
# 8. 主程式入口
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="雷達 3D-to-2D 實驗結果自動化分析與繪圖管線（支援新數據重複套用）"
    )
    parser.add_argument("--csv", type=Path, default=None, help="已合併的結果 CSV（如 all_results_with_shape_metrics.csv）")
    parser.add_argument("--pred-dir", type=Path, default=None, help="存放多份 test_result_*.csv（及預測圖子資料夾）的目錄")
    parser.add_argument("--gt-dir", type=Path, default=None, help="（選用）Ground Truth 遮罩資料夾（如 test_img/），用於自動計算偏移與形狀指標")
    parser.add_argument("--config", type=Path, default=None, help="（選用）外部版本對應表 CSV（欄位：version, aoa, model）")
    parser.add_argument("--out", type=Path, default=Path("./radar_analysis_output"), help="圖表、報告與 Excel 輸出資料夾")
    parser.add_argument("--no-excel", action="store_true", help="跳過輸出 Excel 活頁簿")
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # 若未帶任何參數，優先自動尋找當前目錄下的合併 CSV
    if args.csv is None and args.pred_dir is None:
        default_csv = Path("all_results_with_shape_metrics.csv")
        if default_csv.is_file():
            args.csv = default_csv
            print(f"[自動偵測] 使用當前目錄之 {default_csv}")
        else:
            raise SystemExit("請指定 --csv <合併檔.csv> 或 --pred-dir <prediction資料夾>！加上 -h 查看完整說明。")

    mapping, pref_ver, pref_aoa, pref_mdl = load_mapping_config(args.config)

    if args.pred_dir is not None:
        raw_df = load_from_prediction_dir(args.pred_dir, args.gt_dir, out_dir)
    else:
        raw_df = load_merged_csv(args.csv)

    df, runs, ver_order, aoa_order, model_order, cars, has_shape, pareto_vers, top_highlight = prepare_dataset(
        raw_df, mapping, pref_ver, pref_aoa, pref_mdl
    )

    aoa_agg = compute_group_agg(df, runs, "aoa", aoa_order, cars, has_shape)
    mdl_agg = compute_group_agg(df, runs, "model", model_order, cars, has_shape)
    aoa_tests = compute_paired_wilcoxon(df, "aoa", "model", aoa_order) if len(aoa_order) >= 2 else pd.DataFrame()
    mdl_tests = compute_paired_wilcoxon(df, "model", "aoa", model_order) if len(model_order) >= 2 else pd.DataFrame()

    vd_metrics = [("Mean IoU", "mean_iou")]
    if has_shape:
        vd_metrics.append(("Spatial Shift", "mean_shift"))
    for c in cars:
        vd_metrics.append((f"{c} IoU", f"{c}_iou"))
    vd_df = compute_variance_decomp(runs, vd_metrics)

    # 1) 輸出 9 張高解析度圖表
    saved_figs = generate_all_charts(
        df, runs, aoa_agg, mdl_agg, aoa_tests, vd_df,
        ver_order, aoa_order, model_order, cars, has_shape,
        pareto_vers, top_highlight, out_dir,
    )
    print(f"[繪圖完成] 共輸出 {len(saved_figs)} 張高解析度 PNG 至 {out_dir}")

    # 2) 輸出統計摘要 CSV 與 Markdown 報告
    runs.to_csv(out_dir / "summary_by_version.csv", index=False, encoding="utf-8-sig")
    if not aoa_agg.empty:
        aoa_agg.to_csv(out_dir / "summary_by_aoa.csv", index=False, encoding="utf-8-sig")
    if not mdl_agg.empty:
        mdl_agg.to_csv(out_dir / "summary_by_model.csv", index=False, encoding="utf-8-sig")

    report_path = out_dir / "analysis_report.md"
    write_markdown_report(runs, aoa_agg, mdl_agg, aoa_tests, mdl_tests, vd_df, cars, has_shape, pareto_vers, report_path)
    print(f"[報告完成] 量化與統計檢定報告 -> {report_path}")

    # 3) 輸出動態公式化 Excel 活頁簿
    if not args.no_excel:
        try:
            xlsx_path = out_dir / "radar_benchmark_analysis.xlsx"
            build_excel_workbook(df, ver_order, aoa_order, model_order, cars, mapping, xlsx_path)
            print(f"[Excel 完成] 動態公式儀表板 -> {xlsx_path}")
        except ImportError:
            print("[提醒] 未安裝 openpyxl，略過 Excel 輸出。安裝指令：pip install openpyxl")

    print("\n=== 分析完成摘要 ===")
    best_r = runs.loc[runs["mean_iou"].idxmax()]
    print(f"最高 Mean IoU：{best_r['version']} ({best_r['aoa']} + {best_r['model']}) = {best_r['mean_iou']:.4f}")
    if not aoa_agg.empty:
        ba = aoa_agg.loc[aoa_agg["mean_iou"].idxmax()]
        print(f"最佳 AoA 演算法：{ba['aoa']} (跨模型均分 IoU = {ba['mean_iou']:.4f})")
    if not mdl_agg.empty:
        bm = mdl_agg.loc[mdl_agg["mean_iou"].idxmax()]
        print(f"最佳通用模型：{bm['model']} (跨 AoA 均分 IoU = {bm['mean_iou']:.4f})")


if __name__ == "__main__":
    main()
