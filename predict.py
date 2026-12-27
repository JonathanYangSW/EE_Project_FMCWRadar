import time
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import csv
from pathlib import Path
from model_v1 import (
    DEFAULT_CONFIG,
    Radar3Dto2DNet as RadarNetV1,
    load_mat_file,
    find_matching_mask,
    voxelize_points,
)
import timm
from model_v2 import Radar3Dto2DNet as RadarNetV2
from model_v3 import Radar3Dto2DNet as RadarNetV3
from model_v3_1 import Radar3Dto2DNet as RadarNetV31
from model_v3_11 import Radar3Dto2DNet as RadarNetV311
from model_v4 import Radar3Dto2DNet as RadarNetV4
from model_v5 import RadarViT2CNNNet as RadarNetV5
from model_v6 import RadarSegFormerNet as RadarNetV6

RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST


def load_trained_model(ckpt_path: Path, device: torch.device):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到模型權重檔：{ckpt_path}，請先執行 train.py 完成訓練。")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get("config", DEFAULT_CONFIG)
    model_ver = ckpt.get("config", {}).get("model_ver", "v1")
    if model_ver == "v3":
        model = RadarNetV3(dropout=0.2).to(device)
    elif model_ver == "v3_1":
        model = RadarNetV31(dropout=0.2).to(device)
    elif model_ver == "v3_11":
        model = RadarNetV311(dropout=0.2).to(device)
    elif model_ver == "v2":
        model = RadarNetV2(dropout=0.2).to(device)
    elif model_ver == "v4":
        model = RadarNetV4(dropout=0.2).to(device)
    elif model_ver == "v5_2d":
    # 推論時權重會直接由 best_model.pth 覆寫，設 pretrained=False 可免聯網且載入更快
       model = RadarNetV5(encoder_type="2d_proj_vit", pretrained=False, freeze_blocks=0, dropout=0.15).to(device)
    elif model_ver == "v5_3d":
        model = RadarNetV5(encoder_type="3d_vit", dropout=0.2).to(device)
    elif model_ver == "v6":
        model = RadarNetV6(
            pretrained=False,      # 權重由 checkpoint 載入，免聯網且啟動快
            freeze_stages=0,
            dropout=0.15,
            voxel_shape=config["voxel_shape"],
            x_range=config["x_range"],
            y_range=config["y_range"],
            z_range=config["z_range"],
        ).to(device)
    else:
        model = RadarNetV1(latent_dim=2048, dropout=0.3).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"[資訊] 已載入模型版本: {model_ver}")
    model.eval()
    return model, config, ckpt


def predict_single_mat(
    mat_path: Path,
    model: torch.nn.Module,
    config: dict,
    device: torch.device,
    out_dir: Path,
    threshold: float,
    keep_native_size: bool = False,
    img_dir: Path = None,
    save_compare: bool = False,
):
    t0 = time.time()
    points, meta = load_mat_file(mat_path)
    voxel = voxelize_points(points, config, augment=False)
    tensor_in = torch.from_numpy(voxel).unsqueeze(0).to(device)  # (1, 1, 128, 48, 64)

    with torch.no_grad():
        logits = model(tensor_in)
        prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()  # (256, 512)

    binary_mask = (prob_map >= threshold).astype(np.uint8) * 255
    mask_img = Image.fromarray(binary_mask, mode="L")

    if not keep_native_size and "orig_img_size" in config:
        orig_h, orig_w = config["orig_img_size"]
        mask_img = mask_img.resize((orig_w, orig_h), resample=RESAMPLE_NEAREST)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_mask_path = out_dir / f"{mat_path.stem}_pred.png"
    mask_img.save(out_mask_path)
    elapsed_ms = (time.time() - t0) * 1000.0

    white_ratio = float((binary_mask > 0).mean() * 100.0)
    info_str = (
        f"[完成] {mat_path.name} -> {out_mask_path.name} | "
        f"點數: {len(points):4d} | 車輛面積佔比: {white_ratio:5.2f}% | 耗時: {elapsed_ms:5.1f} ms"
    )

    # 預設單筆 CSV 紀錄
    record = {
        "car_folder": mat_path.parent.name,
        "mat_file": mat_path.name,
        "pred_file": out_mask_path.name,
        "gt_file": "",
        "num_points": len(points),
        "white_ratio_pct": round(white_ratio, 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "iou": "",
        "dice": "",
        "precision": "",
        "recall": "",
        "pixel_acc": "",
    }

    gt_path = None
    if img_dir and img_dir.exists():
        gt_path, _ = find_matching_mask(mat_path, img_dir, meta)

    if gt_path is not None:
        gt_img = Image.open(gt_path).convert("L").resize(mask_img.size, resample=RESAMPLE_NEAREST)
        gt_bin = np.asarray(gt_img) > 127
        pred_bin = np.asarray(mask_img) > 127

        tp = float(np.logical_and(gt_bin, pred_bin).sum())
        fp = float(np.logical_and(~gt_bin, pred_bin).sum())
        fn = float(np.logical_and(gt_bin, ~pred_bin).sum())
        tn = float(np.logical_and(~gt_bin, ~pred_bin).sum())
        eps = 1e-7

        iou = (tp + eps) / (tp + fp + fn + eps)
        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)
        pixel_acc = (tp + tn + eps) / (tp + fp + fn + tn + eps)

        record.update({
            "gt_file": gt_path.name,
            "iou": round(iou, 6),
            "dice": round(dice, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "pixel_acc": round(pixel_acc, 6),
        })
        info_str += f" | GT比對 IoU: {iou:.4f}, Dice: {dice:.4f}, Prec: {precision:.4f}, Rec: {recall:.4f}"

    print(info_str)

    if save_compare:
        cols = 3 if gt_path is not None else 2
        fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 4))
        if len(points) > 0:
            axes[0].scatter(points[:, 0], points[:, 1], c=points[:, 3], s=8, cmap="viridis", vmin=-40, vmax=0)
        axes[0].set_xlim(config["x_range"])
        axes[0].set_ylim(config["y_range"])
        axes[0].set_xlabel("X (m)")
        axes[0].set_ylabel("Y (m)")
        axes[0].set_title(f"Radar Point Cloud ({len(points)} pts)")
        axes[0].grid(True, alpha=0.3)

        axes[1].imshow(mask_img, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title("Predicted Car Mask")
        axes[1].axis("off")

        if gt_path is not None:
            axes[2].imshow(gt_img, cmap="gray", vmin=0, vmax=255)
            axes[2].set_title(f"Ground Truth ({gt_path.name})")
            axes[2].axis("off")

        plt.tight_layout()
        compare_path = out_dir / f"{mat_path.stem}_compare.png"
        plt.savefig(compare_path, dpi=150)
        plt.close(fig)

    return record

def main():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="輸入雷達 .mat 點雲檔，預測並輸出車輛黑白形狀圖")
    parser.add_argument("--input", "-i", type=Path, default=None, help="單一 .mat 檔案或包含 .mat 的資料夾路徑")
    parser.add_argument("--checkpoint", "-c", type=Path, default=project_root / "checkpoints" / "best_model.pth", help="模型權重路徑")
    parser.add_argument("--output-dir", "-o", type=Path, default=project_root / "predictions", help="預測圖片輸出資料夾")
    parser.add_argument("--img-dir", type=Path, default=project_root / "data" / "images", help="(選用) 真值遮罩資料夾，供計算單張 IoU")
    parser.add_argument("--threshold", type=float, default=None, help="二值化門檻 (預設使用訓練設定 0.5)")
    parser.add_argument("--native-size", action="store_true", help="維持模型原生 512x256 輸出，不縮放回原圖尺寸")
    parser.add_argument("--compare", action="store_true", help="額外儲存「點雲 + 預測圖 (+ 真值圖)」對照圖")
    parser.add_argument("--csv-path", type=Path, default=None, help="預測分數 CSV 輸出路徑 (預設存於 output-dir/prediction_scores.csv)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, ckpt = load_trained_model(args.checkpoint, device)
    threshold = args.threshold if args.threshold is not None else config.get("threshold", 0.5)

    print("=" * 80)
    print(f"已載入模型權重 : {args.checkpoint} (Epoch {ckpt.get('epoch')}, Val IoU={ckpt.get('best_val_iou', 0):.4f})")
    print(f"推論裝置       : {device}")
    print("=" * 80)

    # 若未透過命令列指定 --input，改由終端機互動輸入路徑
    target_path = args.input
    if target_path is None:
        user_str = input("請輸入要預測的 .mat 檔案或資料夾路徑 (直接按 Enter 預測整個 data/point_clouds): ").strip().strip('"')
        target_path = Path(user_str) if user_str else (project_root / "data" / "point_clouds")

    if not target_path.exists():
        raise FileNotFoundError(f"找不到指定路徑：{target_path}")

    mat_list = [target_path] if target_path.is_file() else sorted(target_path.rglob("*.mat"))
    if not mat_list:
        raise RuntimeError(f"在 {target_path} 中找不到任何 .mat 檔案。")

    print(f"共找到 {len(mat_list)} 個點雲檔案，開始預測並輸出至 {args.output_dir} ...\n")
    records = []
    for mat_path in mat_list:
        rec = predict_single_mat(
            mat_path=mat_path,
            model=model,
            config=config,
            device=device,
            out_dir=args.output_dir,
            threshold=threshold,
            keep_native_size=args.native_size,
            img_dir=args.img_dir,
            save_compare=args.compare,
        )
        records.append(rec)

    # 計算整體平均值並附於 CSV 最末列
    csv_path = args.csv_path if args.csv_path is not None else (args.output_dir / "prediction_scores.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    gt_records = [r for r in records if r["iou"] != ""]
    summary_row = {
        "car_folder": "SUMMARY",
        "mat_file": f"MEAN ({len(gt_records)}/{len(records)} with GT)",
        "pred_file": "",
        "gt_file": "",
        "num_points": round(float(np.mean([r["num_points"] for r in records])), 2),
        "white_ratio_pct": round(float(np.mean([r["white_ratio_pct"] for r in records])), 4),
        "elapsed_ms": round(float(np.mean([r["elapsed_ms"] for r in records])), 2),
        "iou": round(float(np.mean([r["iou"] for r in gt_records])), 6) if gt_records else "",
        "dice": round(float(np.mean([r["dice"] for r in gt_records])), 6) if gt_records else "",
        "precision": round(float(np.mean([r["precision"] for r in gt_records])), 6) if gt_records else "",
        "recall": round(float(np.mean([r["recall"] for r in gt_records])), 6) if gt_records else "",
        "pixel_acc": round(float(np.mean([r["pixel_acc"] for r in gt_records])), 6) if gt_records else "",
    }

    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        writer.writerow(summary_row)

    print("=" * 80)
    print(f"全部預測完成！圖片已存於：{args.output_dir}")
    print(f"預測分數 CSV 已存於      ：{csv_path}")
    if gt_records:
        avg_fps = 1000.0 / summary_row["elapsed_ms"] if summary_row["elapsed_ms"] > 0 else 0.0
        print(
            f"平均成績 ({len(gt_records)} 筆有 GT) -> "
            f"IoU: {summary_row['iou']:.4f} | Dice: {summary_row['dice']:.4f} | "
            f"Prec: {summary_row['precision']:.4f} | Rec: {summary_row['recall']:.4f} | "
            f"FPS: {avg_fps:.1f}"
        )
    print("=" * 80)

if __name__ == "__main__":
    main()