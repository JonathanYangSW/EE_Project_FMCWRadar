import re
from pathlib import Path
import numpy as np
import scipy.io as sio
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# 1. 預設座標範圍與體素規格 (訓練時會連同權重一起存進 checkpoint)
# ============================================================================
DEFAULT_CONFIG = {
    "voxel_shape": (128, 48, 64),   # (NX, NY, NZ) 對應 (X橫向, Y前向距離, Z高度)
    "x_range": (-8.0, 8.0),         # X 軸範圍 (公尺)
    "y_range": (0.0, 15.0),         # Y 軸範圍 (公尺)
    "z_range": (-3.2, 3.2),         # Z 軸範圍 (公尺)
    "power_range": (-40.0, 0.0),    # 相對反射強度範圍 (dB)
    "img_size": (256, 512),         # 模型輸出解析度 (H, W)
    "threshold": 0.5,               # 推論二值化門檻
}


# ============================================================================
# 2. MATLAB .mat 讀取與點雲前處理
# ============================================================================
def _extract_points_array(obj):
    """將數值陣列或 MATLAB struct(dict) 統一轉換為 (N, 4) float32 點雲矩陣。"""
    if obj is None:
        return None

    # 情況 1：storedata 本身是 struct（讀入後為 dict）
    if isinstance(obj, dict):
        for key in ("points", "storedata", "data", "pc", "xyz"):
            if key in obj:
                res = _extract_points_array(obj[key])
                if res is not None:
                    return res

        xyz_groups = [
            ("Xpc", "Ypc", "Zpc", ("pointPower_dB", "P_dB", "power", "P")),
            ("X", "Y", "Z", ("P_dB", "power", "P", "intensity")),
            ("x", "y", "z", ("p_db", "power", "p", "intensity")),
        ]
        for xk, yk, zk, p_cands in xyz_groups:
            if xk in obj and yk in obj and zk in obj:
                x = np.asarray(obj[xk], dtype=np.float32).reshape(-1)
                y = np.asarray(obj[yk], dtype=np.float32).reshape(-1)
                z = np.asarray(obj[zk], dtype=np.float32).reshape(-1)
                pk = next((c for c in p_cands if c in obj), None)
                p = np.asarray(obj[pk], dtype=np.float32).reshape(-1) if pk else np.zeros_like(x)
                return np.stack([x, y, z, p], axis=1)
        return None

    # 情況 2：一般數值矩陣 (N, 4) / (4, N) / (N, 3) / (3, N)
    arr = np.asarray(obj)
    if arr.dtype == object:
        if arr.size == 1:
            return _extract_points_array(arr.item())
        return None

    arr = arr.astype(np.float32)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    arr = np.atleast_2d(arr)
    if arr.shape[1] not in (3, 4) and arr.shape[0] in (3, 4):
        arr = arr.T

    if arr.shape[1] >= 4:
        return arr[:, :4]
    if arr.shape[1] == 3:
        return np.pad(arr, ((0, 0), (0, 1)), constant_values=0.0)
    return None


def load_mat_file(mat_path: Path):
    """讀取 .mat 檔，支援 points / storedata / Xpc,Ypc,Zpc，並相容 v7 與 v7.3。"""
    mat_path = Path(mat_path)
    raw = {}
    try:
        raw = sio.loadmat(mat_path, simplify_cells=True)
    except NotImplementedError:
        with h5py.File(mat_path, "r") as f:
            for k in f.keys():
                if not k.startswith("#"):
                    try:
                        raw[k] = np.array(f[k]).T
                    except Exception:
                        pass

    points = None
    for key in ("points", "storedata"):
        if key in raw:
            points = _extract_points_array(raw[key])
            if points is not None:
                break

    if points is None:
        points = _extract_points_array(raw)

    if points is None:
        available = [k for k in raw.keys() if not k.startswith("__")]
        detail = type(raw.get("storedata")).__name__
        if isinstance(raw.get("storedata"), dict):
            detail += f" keys={list(raw['storedata'].keys())}"
        elif "storedata" in raw:
            detail += f" shape={np.shape(raw['storedata'])}"
        raise KeyError(f"{mat_path.name} 無法解析點雲，現有變數: {available} (storedata={detail})")

    meta = raw.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    return points, meta

def find_matching_mask(mat_path: Path, images_dir: Path, meta: dict = None):
    """
    自動配對點雲 .mat 與 data/images 中的黑白遮罩 .png：
    支援 meta.img_name (如 car01-33.jpg -> car01-33.png) 以及由資料夾/檔名解析 (car01 + 33 -> car01-33.png)。
    """
    images_dir = Path(images_dir)
    car_folder = mat_path.parent.name  # 例如 'car01' 或 '20250827_car01'
    car_match = re.search(r"(car\d+)", car_folder, re.IGNORECASE)
    car_tag = car_match.group(1).lower() if car_match else car_folder

    candidate_stems = []

    # 1) 優先使用 .mat 內建的 meta.img_name
    if meta and "img_name" in meta and meta["img_name"]:
        img_name_str = str(meta["img_name"]).strip()
        candidate_stems.append(Path(img_name_str).stem)

    # 2) 從檔名中擷取最後一段數字 (相容 car01_000033.mat、adc_000033.mat、car01-33.mat)
    nums = re.findall(r"(\d+)", mat_path.stem)
    if nums:
        raw_num = nums[-1]
        int_num = int(raw_num)
        candidate_stems.extend([
            f"{car_tag}-{int_num}",
            f"{car_tag}_{int_num}",
            f"{car_tag}-{raw_num}",
            f"{car_tag}_{raw_num}",
        ])

    # 3) 直接比對相同主檔名
    candidate_stems.append(mat_path.stem)

    # 去重並依序搜尋 images/ 與 images/carXX/
    seen = set()
    search_dirs = [images_dir, images_dir / car_folder, images_dir / car_tag]
    for stem in candidate_stems:
        if stem in seen:
            continue
        seen.add(stem)
        for sdir in search_dirs:
            if not sdir.exists():
                continue
            for ext in (".png", ".jpg", ".jpeg", ".bmp"):
                cand = sdir / f"{stem}{ext}"
                if cand.is_file():
                    return cand, car_tag
    return None, car_tag


def voxelize_points(points: np.ndarray, config: dict, augment: bool = False) -> np.ndarray:
    """
    將 (N, 4) 點雲 [X, Y, Z, Power_dB] 量化為 (1, NX, NY, NZ) 3D 體素張量。
    augment=True 時於體素化前執行點雲資料增強（隨機丟點 + 高斯座標/強度擾動）。
    """
    nx, ny, nz = config["voxel_shape"]
    x_min, x_max = config["x_range"]
    y_min, y_max = config["y_range"]
    z_min, z_max = config["z_range"]
    p_min, p_max = config["power_range"]

    grid = np.zeros((nx, ny, nz), dtype=np.float32)
    if points is None or len(points) == 0:
        return grid[np.newaxis, ...]

    pts = points.copy()
    # 移除 NaN / Inf
    valid_num = np.isfinite(pts).all(axis=1)
    pts = pts[valid_num]
    if len(pts) == 0:
        return grid[np.newaxis, ...]

    # 訓練集點雲資料增強
    if augment:
        # 1) 隨機丟棄 15% 點雲（模擬雜訊或霧氣漏檢）
        if len(pts) > 10:
            keep_mask = np.random.rand(len(pts)) > 0.15
            if keep_mask.any():
                pts = pts[keep_mask]
        # 2) XYZ 加入標準差 0.05m 的高斯雜訊
        pts[:, 0:3] += np.random.normal(0.0, 0.05, size=(len(pts), 3)).astype(np.float32)
        # 3) 反射強度加入微幅波動
        pts[:, 3] += np.random.normal(0.0, 1.0, size=(len(pts),)).astype(np.float32)

    # 過濾超出範圍的點
    in_bounds = (
        (pts[:, 0] >= x_min) & (pts[:, 0] < x_max) &
        (pts[:, 1] >= y_min) & (pts[:, 1] < y_max) &
        (pts[:, 2] >= z_min) & (pts[:, 2] < z_max)
    )
    pts = pts[in_bounds]
    if len(pts) == 0:
        return grid[np.newaxis, ...]

    # 計算體素索引
    ix = np.clip(((pts[:, 0] - x_min) / (x_max - x_min) * nx).astype(np.int64), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_min) / (y_max - y_min) * ny).astype(np.int64), 0, ny - 1)
    iz = np.clip(((pts[:, 2] - z_min) / (z_max - z_min) * nz).astype(np.int64), 0, nz - 1)

    # 將反射強度線性映射至 [0.1, 1.0]，確保弱回波點仍與空白空間 (0.0) 明確區分
    norm_p = np.clip((pts[:, 3] - p_min) / (p_max - p_min), 0.0, 1.0)
    intensity = (0.1 + 0.9 * norm_p).astype(np.float32)

    # 同一體素若有多點，保留最強反射值
    np.maximum.at(grid, (ix, iy, iz), intensity)
    return grid[np.newaxis, ...]


# ============================================================================
# 3. 3D-to-2D Asymmetric Encoder-Decoder 神經網路
# ============================================================================
class UpConvBlock2D(nn.Module):
    """使用雙線性上採樣 + 3x3 卷積，避免反卷積棋盤格偽影。"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Radar3Dto2DNet(nn.Module):
    """
    Input : (B, 1, 128, 48, 64) 3D 雷達體素張量
    Output: (B, 1, 256, 512)    2D 車輛遮罩 Logits (推論時接 Sigmoid > 0.5)
    """
    def __init__(self, latent_dim: int = 2048, dropout: float = 0.3):
        super().__init__()

        # --- 3D CNN Encoder ---
        self.encoder3d = nn.Sequential(
            # (1, 128, 48, 64) -> (32, 64, 24, 32)
            nn.Conv3d(1, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),

            # (32, 64, 24, 32) -> (64, 32, 12, 16)
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # (64, 32, 12, 16) -> (128, 16, 6, 8)
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # (128, 16, 6, 8) -> (256, 8, 3, 4)
            nn.Conv3d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # --- 3D-to-2D Bridge (256*8*3*4 = 24576 -> 2048 -> 512*4*8) ---
        self.bridge = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 3 * 4, latent_dim, bias=False),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 512 * 4 * 8, bias=False),
            nn.BatchNorm1d(512 * 4 * 8),
            nn.ReLU(inplace=True),
        )

        # --- 2D CNN Decoder ---
        self.decoder2d = nn.Sequential(
            UpConvBlock2D(512, 256),   # (256,   8,  16)
            UpConvBlock2D(256, 128),   # (128,  16,  32)
            UpConvBlock2D(128,  64),   # ( 64,  32,  64)
            UpConvBlock2D( 64,  32),   # ( 32,  64, 128)
            UpConvBlock2D( 32,  16),   # ( 16, 128, 256)
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),  # (1, 256, 512)
        )

    def forward(self, x):
        feat3d = self.encoder3d(x)
        latent = self.bridge(feat3d)
        feat2d = latent.view(-1, 512, 4, 8)
        logits = self.decoder2d(feat2d)
        return logits


# ============================================================================
# 4. 損失函數 (BCE + Dice) 與分割評估指標
# ============================================================================
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (union + self.smooth)).mean()
        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        return total_loss, bce_loss.item(), dice_loss.item()


def compute_confusion_counts(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """計算整個 Batch 的 TP, FP, FN, TN，供 Epoch 層級彙總精準 IoU / Dice / Precision / Recall。"""
    preds = (torch.sigmoid(logits) >= threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1.0 - targets)).sum().item()
    fn = ((1.0 - preds) * targets).sum().item()
    tn = ((1.0 - preds) * (1.0 - targets)).sum().item()
    return tp, fp, fn, tn


def summarize_metrics(tp: float, fp: float, fn: float, tn: float, eps: float = 1e-7):
    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    pixel_acc = (tp + tn + eps) / (tp + fp + fn + tn + eps)
    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pixel_acc": pixel_acc,
    }


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = total * 4 / (1024 ** 2)  # float32 每參數 4 bytes
    return total, trainable, size_mb