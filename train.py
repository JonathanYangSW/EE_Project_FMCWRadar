from email import parser
import os
import csv
import time
import random
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from dotenv import load_dotenv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
import timm
from model_v1 import (
    DEFAULT_CONFIG,
    Radar3Dto2DNet as RadarNetV1,
    BCEDiceLoss,
    load_mat_file,
    find_matching_mask,
    voxelize_points,
    compute_confusion_counts,
    summarize_metrics,
    count_parameters,
)
from model_v2 import Radar3Dto2DNet as RadarNetV2
from model_v3 import Radar3Dto2DNet as RadarNetV3
from model_v3_1 import Radar3Dto2DNet as RadarNetV31
from model_v3_11 import Radar3Dto2DNet as RadarNetV311
from model_v4 import Radar3Dto2DNet as RadarNetV4   
from model_v5 import RadarViT2CNNNet as RadarNetV5
from model_v6 import RadarSegFormerNet as RadarNetV6, WeightedBCEDiceLoss


# Pillow 跨版本插值常數相容
RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 1. 資料集掃描與 PyTorch Dataset
# ============================================================================
def scan_dataset_pairs(pc_root: Path, img_root: Path):
    """遞迴掃描 point_clouds/car** 下的 .mat 並自動配對 images 下的黑白遮罩。"""
    mat_files = sorted(pc_root.rglob("*.mat"))
    pairs = []
    unmatched = []

    for mat_path in mat_files:
        try:
            points, meta = load_mat_file(mat_path)
        except Exception as e:
            print(f"[警告] 無法讀取 {mat_path}: {e}")
            continue

        mask_path, car_tag = find_matching_mask(mat_path, img_root, meta)
        if mask_path is None:
            unmatched.append(mat_path)
            continue

        pairs.append({
            "mat_path": mat_path,
            "mask_path": mask_path,
            "car_tag": car_tag,
            "num_points": len(points),
            "xyz_min": points[:, :3].min(axis=0) if len(points) > 0 else None,
            "xyz_max": points[:, :3].max(axis=0) if len(points) > 0 else None,
        })

    return pairs, unmatched


class RadarMaskDataset(Dataset):
    def __init__(self, pairs: list, config: dict, augment: bool = False):
        self.pairs = pairs
        self.config = config
        self.augment = augment
        self.out_h, self.out_w = config["img_size"]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        item = self.pairs[idx]
        points, _ = load_mat_file(item["mat_path"])
        voxel = voxelize_points(points, self.config, augment=self.augment)

        # 讀取黑白遮罩 (純黑 0, 純白 255) -> 縮放至 (256, 512) -> 二值化 {0.0, 1.0}
        mask_img = Image.open(item["mask_path"]).convert("L")
        mask_img = mask_img.resize((self.out_w, self.out_h), resample=RESAMPLE_NEAREST)
        mask_np = (np.asarray(mask_img, dtype=np.float32) > 127.0).astype(np.float32)
        mask_np = mask_np[np.newaxis, ...]  # (1, H, W)

        return torch.from_numpy(voxel), torch.from_numpy(mask_np)


def split_pairs(pairs: list, val_ratio: float = 0.2, split_by_car: bool = False, seed: int = 42):
    rng = random.Random(seed)
    if split_by_car:
        by_car = defaultdict(list)
        for p in pairs:
            by_car[p["car_tag"]].append(p)
        car_ids = sorted(by_car.keys())
        if len(car_ids) < 2:
            print("[提示] 車輛資料夾少於 2 組，自動切換為影格隨機切分。")
        else:
            rng.shuffle(car_ids)
            n_val_cars = max(1, int(round(len(car_ids) * val_ratio)))
            val_cars = set(car_ids[:n_val_cars])
            train_list = [p for p in pairs if p["car_tag"] not in val_cars]
            val_list = [p for p in pairs if p["car_tag"] in val_cars]
            return train_list, val_list, f"By Car (Val Cars: {sorted(val_cars)})"

    shuffled = pairs.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    val_list = shuffled[:n_val]
    train_list = shuffled[n_val:]
    return train_list, val_list, f"Random Frame Split ({int((1-val_ratio)*100)}/{int(val_ratio*100)})"


# ============================================================================
# 2. 訓練與驗證主迴圈
# ============================================================================
def run_one_epoch(model, loader, criterion, device, optimizer=None, threshold=0.5,max_grad_norm: float = 5.0):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_bce = 0.0
    total_dice = 0.0
    tp_sum = fp_sum = fn_sum = tn_sum = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for voxels, masks in loader:
            voxels = voxels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(voxels)
            loss, bce_val, dice_val = criterion(logits, masks)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()

            total_loss += loss.item()
            total_bce += bce_val
            total_dice += dice_val
            tp, fp, fn, tn = compute_confusion_counts(logits.detach(), masks, threshold)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
            tn_sum += tn
            n_batches += 1

    avg_loss = total_loss / max(1, n_batches)
    avg_bce = total_bce / max(1, n_batches)
    avg_dice = total_dice / max(1, n_batches)
    metrics = summarize_metrics(tp_sum, fp_sum, fn_sum, tn_sum)
    metrics.update({"loss": avg_loss, "bce": avg_bce, "dice_loss": avg_dice})
    return metrics


def save_training_curves(history: list, save_path: Path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_title("Loss Curve (BCE + Dice)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_iou"] for h in history], label="Train IoU")
    axes[1].plot(epochs, [h["val_iou"] for h in history], label="Val IoU")
    axes[1].plot(epochs, [h["val_dice"] for h in history], label="Val Dice", linestyle="--")
    axes[1].set_title("Segmentation Metrics (IoU & Dice)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    load_dotenv()
    project_root = Path(__file__).resolve().parent

    # 預設對應你的 data/point_clouds、data/images、checkpoints 目錄
    default_pc = Path(os.getenv("MATLAB_PC_DIR") or os.getenv("MATLAB_DATA_DIR") or (project_root / "data" / "point_clouds"))
    default_img = Path(os.getenv("SCENE_IMG_DIR") or os.getenv("IMAGE_DIR") or (project_root / "data" / "images"))
    default_ckpt = Path(os.getenv("MODEL_SAVE_DIR") or (project_root / "checkpoints"))
    if not default_pc.exists():
        default_pc = project_root / "data" / "point_clouds"
    if not default_img.exists():
        default_img = project_root / "data" / "images"

    parser = argparse.ArgumentParser(description="訓練 3D 雷達點雲轉 2D 車輛黑白遮罩神經網路")
    parser.add_argument("--pc-dir", type=Path, default=default_pc, help="點雲根目錄 (內含 car** 子資料夾)")
    parser.add_argument("--img-dir", type=Path, default=default_img, help="X-AnyLabeling 黑白遮罩資料夾")
    parser.add_argument("--save-dir", type=Path, default=default_ckpt, help="模型權重輸出資料夾")
    parser.add_argument("--epochs", type=int, default=150, help="訓練總 Epoch 數")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch Size")
    parser.add_argument("--lr", type=float, default=1e-4, help="初始學習率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 權重衰減")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="驗證集比例")
    parser.add_argument("--split-by-car", action="store_true", help="依不同車輛資料夾切分訓練/驗證集")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子")
    parser.add_argument("--model-ver", type=str, choices=["v1", "v2", "v3", "v3_1","v3_11", "v4","v5_2d", "v5_3d", "v6"], default="v2", help="選擇模型版本 (v1 v2 v3 v3_1 v3_11 v4 v5_2d v5_3d v6)")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1,help="v5_2d 預訓練 ViT Encoder 的學習率倍率（預設 0.1 倍）")
    parser.add_argument("--freeze-blocks", type=int, default=4,help="v5_2d 凍結前幾層 ViT Block（預設 4；設 0 為全層微調）")
    parser.add_argument("--freeze-stages", type=int, default=1,help="v6 凍結 MiT-B0 前幾個 Stage（0~3，預設 1）")
    parser.add_argument("--pos-weight", type=float, default=0.0,help="前景 BCE 加權（0 表示自動：v6 預設 4.0，舊版維持原 BCEDiceLoss）")
    args = parser.parse_args()

    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 掃描並配對資料
    print("=" * 88)
    print("正在掃描資料集並配對 .mat 點雲與黑白遮罩圖...")
    pairs, unmatched = scan_dataset_pairs(args.pc_dir, args.img_dir)
    if len(pairs) < 2:
        raise RuntimeError(
            f"有效配對資料不足（目前僅找到 {len(pairs)} 筆）。\n"
            f"請確認點雲路徑: {args.pc_dir}\n遮罩路徑: {args.img_dir}"
        )

    # 取得原始遮罩圖片尺寸（供 predict.py 還原原始解析度）
    with Image.open(pairs[0]["mask_path"]) as sample_im:
        orig_w, orig_h = sample_im.size

    # 統計實測點雲座標範圍，方便核對是否超出體素邊界
    mins = np.vstack([p["xyz_min"] for p in pairs if p["xyz_min"] is not None])
    maxs = np.vstack([p["xyz_max"] for p in pairs if p["xyz_max"] is not None])
    data_xyz_min = mins.min(axis=0)
    data_xyz_max = maxs.max(axis=0)
    avg_pts = np.mean([p["num_points"] for p in pairs])

    config = DEFAULT_CONFIG.copy()
    config["orig_img_size"] = (orig_h, orig_w)

    train_pairs, val_pairs, split_desc = split_pairs(
        pairs, val_ratio=args.val_ratio, split_by_car=args.split_by_car, seed=args.seed
    )

    train_ds = RadarMaskDataset(train_pairs, config, augment=True)
    val_ds = RadarMaskDataset(val_pairs, config, augment=False)

    # 避免 BatchNorm1d 遇到最後一個 batch 只有 1 筆資料報錯
    drop_last_train = (len(train_ds) > args.batch_size) and (len(train_ds) % args.batch_size == 1)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=drop_last_train
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )

    # 2. 建立模型、損失函數與優化器
   
    config["model_ver"] = args.model_ver
    if args.model_ver == "v3":
        model = RadarNetV3(dropout=0.2).to(device)
        arch_name = "Radar3Dto2DNet v3 (Decoupled Location + Shape STN)"
    elif args.model_ver == "v3_1":
        model = RadarNetV31(dropout=0.2).to(device)
        arch_name = "Radar3Dto2DNet v3.1 (Full-Cap Decoupled RoI + DepthCollapse + Edge Refiner)"
    elif args.model_ver == "v3_11":
        model = RadarNetV311(dropout=0.2).to(device)
        arch_name = "Radar3Dto2DNet v3.11 (Full-Cap Decoupled RoI + DepthCollapse + Edge Refiner + Multi-Scale Fusion new version)"
    elif args.model_ver == "v4":
        model = RadarNetV4(dropout=0.2).to(device)
        arch_name = "Radar3Dto2DNet v4 (Hybrid 3D CNN + Bottleneck Transformer + 2D Cross-Attn)"
    elif args.model_ver == "v5_2d":
        model = RadarNetV5(
            encoder_type="2d_proj_vit",
            pretrained=True,
            freeze_blocks=args.freeze_blocks,
            dropout=0.15,
        ).to(device)
        arch_name = f"RadarViT2CNNNet v5_2d (Pretrained ViT-Tiny + CNN Decoder, freeze={args.freeze_blocks})"

    elif args.model_ver == "v5_3d":
        model = RadarNetV5(
            encoder_type="3d_vit",
            dropout=0.2,
        ).to(device)
        arch_name = "RadarViT2CNNNet v5_3d (3D Tubelet ViT + CNN Decoder)"
    elif args.model_ver == "v6":
        model = RadarNetV6(
            pretrained=True,
            freeze_stages=args.freeze_stages,
            dropout=0.15,
            voxel_shape=config["voxel_shape"],
            x_range=config["x_range"],
            y_range=config["y_range"],
            z_range=config["z_range"],
        ).to(device)
        arch_name = f"RadarSegFormerNet v6 (Pinhole + MiT-B0 + Refine, freeze={args.freeze_stages})"

    elif args.model_ver == "v2":
        model = RadarNetV2(dropout=0.2).to(device)
        arch_name = "Radar3Dto2DNet v2 (DSConv3d + DepthCollapse-Attn Bridge + 2D UpConv)"
    else:
        model = RadarNetV1(latent_dim=2048, dropout=0.3).to(device)
        arch_name = "Radar3Dto2DNet v1 (3D CNN Encoder + FC Bridge(2048) + 2D UpConv)"


    use_pos_w = args.pos_weight if args.pos_weight > 0 else (4.0 if args.model_ver == "v5_seg" else 1.0)
    if use_pos_w > 1.0:
        criterion = WeightedBCEDiceLoss(bce_weight=0.35, dice_weight=0.65, pos_weight=use_pos_w).to(device)
    else:
        criterion = BCEDiceLoss().to(device)

    if hasattr(model, "get_param_groups"):
    # v5_2d: ViT Encoder 用 args.lr * encoder_lr_scale，CNN Decoder 用 args.lr
    # v5_3d: 兩端皆用 args.lr，且自動對 bias / norm / pos 關閉 weight_decay
        param_groups = model.get_param_groups(
            base_lr=args.lr,
            encoder_lr_scale=args.encoder_lr_scale,
            weight_decay=args.weight_decay,
        )
        optimizer = torch.optim.AdamW(param_groups)
    else:
    # v1 ~ v4 維持原本行為，完全不受影響
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    total_params, trainable_params, model_mb = count_parameters(model)
    unique_cars = sorted({p["car_tag"] for p in pairs})

    # 3. 輸出完整神經網路訓練參數至 Console
    print("=" * 88)
    print("【神經網路與訓練參數總覽】")
    print(f"  運算裝置 (Device)      : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  點雲資料夾             : {args.pc_dir}")
    print(f"  遮罩資料夾             : {args.img_dir}")
    print(f"  權重儲存資料夾         : {args.save_dir}")
    print(f"  成功配對樣本數         : {len(pairs)} 筆 (未配對略過: {len(unmatched)} 筆) | 車輛組數: {len(unique_cars)} {unique_cars}")
    print(f"  資料集切分方式         : {split_desc} -> Train: {len(train_ds)} 筆 | Val: {len(val_ds)} 筆")
    print(f"  點雲平均點數           : {avg_pts:.1f} 點/張")
    print(f"  點雲實測座標範圍       : X[{data_xyz_min[0]:.2f}, {data_xyz_max[0]:.2f}], "
          f"Y[{data_xyz_min[1]:.2f}, {data_xyz_max[1]:.2f}], Z[{data_xyz_min[2]:.2f}, {data_xyz_max[2]:.2f}] m")
    print(f"  體素網格設定           : Shape={config['voxel_shape']}, "
          f"X={config['x_range']}, Y={config['y_range']}, Z={config['z_range']}")
    print(f"  原圖/訓練遮罩解析度    : 原圖 {orig_w}x{orig_h} -> 模型輸出 {config['img_size'][1]}x{config['img_size'][0]}")
    print("-" * 88)
    print(f"  模型架構               : {arch_name}")
    print(f"  模型參數量             : 總參數 {total_params:,} | 可訓練參數 {trainable_params:,} (約 {model_mb:.1f} MB)")
    print(f"  損失函數               : 0.5 * BCEWithLogitsLoss + 0.5 * DiceLoss")
    print(f"  優化器 / 排程器        : AdamW (lr={args.lr}, wd={args.weight_decay}) + CosineAnnealingLR")
    print(f"  訓練設定               : Epochs={args.epochs} | Batch Size={args.batch_size} | Seed={args.seed}")
    print("=" * 88)
    print(
        f"{'Epoch':>9} | {'TrLoss':>7} {'TrIoU':>6} {'TrDice':>6} | "
        f"{'VaLoss':>7} {'VaIoU':>6} {'VaDice':>6} {'Prec':>6} {'Rec':>6} {'Acc':>6} | "
        f"{'LR':>8} | {'Time':>5}"
    )
    print("-" * 88)

    best_val_iou = -1.0
    best_epoch = 0
    best_metrics = {}
    history = []

   #梯度裁切上限
    is_transformer = args.model_ver in ("v4", "v5_2d", "v5_3d", "v6")
    max_grad_norm = 1.0 if is_transformer else 5.0

    # Warmup + CosineAnnealingLR 條件
    if is_transformer and args.epochs > 10:
        warmup_epochs = 5



    # 4. 開始訓練迴圈
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = run_one_epoch(model, train_loader, criterion, device, optimizer=optimizer, threshold=config["threshold"],max_grad_norm=max_grad_norm)
        val_m = run_one_epoch(model, val_loader, criterion, device, optimizer=None, threshold=config["threshold"],max_grad_norm=max_grad_norm)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_bce": train_m["bce"],
            "train_dice_loss": train_m["dice_loss"],
            "train_iou": train_m["iou"],
            "train_dice": train_m["dice"],
            "val_loss": val_m["loss"],
            "val_bce": val_m["bce"],
            "val_dice_loss": val_m["dice_loss"],
            "val_iou": val_m["iou"],
            "val_dice": val_m["dice"],
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_pixel_acc": val_m["pixel_acc"],
            "lr": current_lr,
        }
        history.append(row)

        saved_flag = ""
        if val_m["iou"] > best_val_iou:
            best_val_iou = val_m["iou"]
            best_epoch = epoch
            best_metrics = val_m.copy()
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "config": config,
                "best_val_iou": best_val_iou,
                "val_metrics": best_metrics,
            }, args.save_dir / "best_model.pth")
            saved_flag = " *BEST"

        print(
            f"{epoch:4d}/{args.epochs:<4d} | "
            f"{train_m['loss']:7.4f} {train_m['iou']:6.4f} {train_m['dice']:6.4f} | "
            f"{val_m['loss']:7.4f} {val_m['iou']:6.4f} {val_m['dice']:6.4f} "
            f"{val_m['precision']:6.4f} {val_m['recall']:6.4f} {val_m['pixel_acc']:6.4f} | "
            f"{current_lr:8.2e} | {elapsed:4.1f}s{saved_flag}"
        )

    # 儲存最後一輪權重、歷史 CSV 與曲線圖
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "config": config,
        "best_val_iou": best_val_iou,
    }, args.save_dir / "last_model.pth")

    csv_path = args.save_dir / "training_history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    curve_path = args.save_dir / "training_curves.png"
    save_training_curves(history, curve_path)

    print("=" * 88)
    print("訓練完成！最佳驗證結果摘要：")
    print(f"  Best Epoch     : {best_epoch}")
    print(f"  Best Val IoU   : {best_metrics.get('iou', 0.0):.4f}")
    print(f"  Best Val Dice  : {best_metrics.get('dice', 0.0):.4f}")
    print(f"  Best Val Loss  : {best_metrics.get('loss', 0.0):.4f}")
    print(f"  最佳模型權重   : {args.save_dir / 'best_model.pth'}")
    print(f"  訓練數據紀錄   : {csv_path}")
    print(f"  訓練曲線圖     : {curve_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()