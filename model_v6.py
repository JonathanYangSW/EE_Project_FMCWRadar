import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import SegformerConfig, SegformerModel
    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False


# ============================================================================
# 1. 共用模組：針孔透視投影 (X/Y, Z/Y) + 物理分流高斯光斑膨脹
#    (供 Model v5 SegFormer 與下一個 U-Net 完全共用，直接吃原本 3D 體素輸入)
# ============================================================================
class PinholeRadarProjector(nn.Module):
    """
    將現有 3D 雷達體素 (B, 1, NX=128, NY=48, NZ=64) 即時投影為
    符合針孔透視比例 (u = X/Y, v = Z/Y) 的 3 通道 2D 偽影像 (B, 3, H=128, W=256)：
      - Ch0: Max Power     (最強反射強度 + 峰值保留高斯膨脹)
      - Ch1: Proximity     (1 - Y/Y_max 近度，採歸一化高斯插值避免深度相加失真)
      - Ch2: Log Density   (沿射線對數點密度 + 峰值保留高斯膨脹)
    """

    def __init__(
        self,
        voxel_shape=(128, 48, 64),
        x_range=(-8.0, 8.0),
        y_range=(0.0, 15.0),
        z_range=(-3.2, 3.2),
        proj_size=(128, 256),
        u_range=(-1.5, 1.5),
        v_range=(-0.55, 0.55),
        min_depth: float = 1.0,
        gaussian_ks: int = 7,
        gaussian_sigma: float = 1.6,
        density_norm_count: float = 8.0,
    ):
        super().__init__()
        nx, ny, nz = voxel_shape
        ph, pw = proj_size
        self.proj_h, self.proj_w = ph, pw
        self.num_pixels = ph * pw
        self.density_denom = math.log(1.0 + density_norm_count)

        # 預計算每個體素中心的實體 3D 座標
        dx = (x_range[1] - x_range[0]) / nx
        dy = (y_range[1] - y_range[0]) / ny
        dz = (z_range[1] - z_range[0]) / nz
        xs = torch.linspace(x_range[0] + 0.5 * dx, x_range[1] - 0.5 * dx, nx)
        ys = torch.linspace(y_range[0] + 0.5 * dy, y_range[1] - 0.5 * dy, ny)
        zs = torch.linspace(z_range[0] + 0.5 * dz, z_range[1] - 0.5 * dz, nz)

        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")  # (NX, NY, NZ)
        y_safe = gy.clamp(min=min_depth)

        # 針孔透視座標：近大遠小
        u = gx / y_safe
        v = gz / y_safe

        u_norm = (u - u_range[0]) / (u_range[1] - u_range[0])
        v_norm = 1.0 - (v - v_range[0]) / (v_range[1] - v_range[0])  # Z 軸高處對齊影像上方

        in_fov = (
            (gy >= min_depth)
            & (u_norm >= 0.0) & (u_norm <= 1.0)
            & (v_norm >= 0.0) & (v_norm <= 1.0)
        )
        iw = (u_norm * (pw - 1)).round().long().clamp(0, pw - 1)
        ih = (v_norm * (ph - 1)).round().long().clamp(0, ph - 1)
        flat_pix = (ih * pw + iw).reshape(-1)

        valid_vox_idx = torch.nonzero(in_fov.reshape(-1), as_tuple=False).squeeze(1)
        valid_pix_idx = flat_pix[valid_vox_idx]

        depth_vals = ((gy.reshape(-1)[valid_vox_idx] - y_range[0]) / (y_range[1] - y_range[0])).clamp(0.0, 1.0)
        prox_vals = (1.0 - depth_vals).clamp(0.0, 1.0)

        self.register_buffer("valid_vox_idx", valid_vox_idx)
        self.register_buffer("valid_pix_idx", valid_pix_idx)
        self.register_buffer("prox_vals", prox_vals)

        # 固定 2D 高斯光斑核（峰值=1.0，保留單點能量不衰減）
        k = gaussian_ks
        ax = torch.arange(k, dtype=torch.float32) - (k - 1) / 2.0
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        kern = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * gaussian_sigma ** 2))
        kern = kern / kern.max()
        self.register_buffer("gauss_kern", kern.view(1, 1, k, k))
        self.pad = k // 2

    def forward(self, voxel: torch.Tensor) -> torch.Tensor:
        bsz = voxel.size(0)
        device = voxel.device
        dtype = voxel.dtype

        flat_v = voxel.reshape(bsz, -1)
        vals = flat_v[:, self.valid_vox_idx].clamp(min=0.0)
        non_empty = (vals > 0).to(dtype)

        pix_idx = self.valid_pix_idx.unsqueeze(0).expand(bsz, -1)

        # Ch0: 最強反射能量
        ch_pow = torch.zeros(bsz, self.num_pixels, device=device, dtype=dtype)
        ch_pow.scatter_reduce_(1, pix_idx, vals, reduce="amax", include_self=True)

        # Ch1: 最強近度 (1 - Y/Y_max)
        prox_masked = non_empty * self.prox_vals.to(dtype=dtype).unsqueeze(0)
        ch_prox = torch.zeros(bsz, self.num_pixels, device=device, dtype=dtype)
        ch_prox.scatter_reduce_(1, pix_idx, prox_masked, reduce="amax", include_self=True)

        # Ch2: 對數射線點密度
        ch_cnt = torch.zeros(bsz, self.num_pixels, device=device, dtype=dtype)
        ch_cnt.scatter_add_(1, pix_idx, non_empty)
        ch_dens = (torch.log1p(ch_cnt) / self.density_denom).clamp(0.0, 1.0)

        m_pow = ch_pow.view(bsz, 1, self.proj_h, self.proj_w)
        m_prox = ch_prox.view(bsz, 1, self.proj_h, self.proj_w)
        m_dens = ch_dens.view(bsz, 1, self.proj_h, self.proj_w)
        m_valid = (m_pow > 0).to(dtype)

        g = self.gauss_kern.to(dtype=dtype)

        # 能量與密度：3x3 膨脹 + 高斯光斑平滑連接斷裂點雲
        pow_splat = F.conv2d(m_pow, g, padding=self.pad).clamp(0.0, 1.0)
        out_pow = torch.maximum(F.max_pool2d(m_pow, 3, stride=1, padding=1), pow_splat)

        dens_splat = F.conv2d(m_dens, g, padding=self.pad).clamp(0.0, 1.0)
        out_dens = torch.maximum(F.max_pool2d(m_dens, 3, stride=1, padding=1), dens_splat)

        # 近度（深度）：歸一化高斯插值，維持精準物理距離不疊加失真
        weight_sum = F.conv2d(m_valid, g, padding=self.pad)
        prox_interp = F.conv2d(m_prox, g, padding=self.pad) / weight_sum.clamp(min=1e-6)
        out_prox = (prox_interp * weight_sum.clamp(0.0, 1.0)).clamp(0.0, 1.0)

        return torch.cat([out_pow, out_prox, out_dens], dim=1)  # (B, 3, 128, 256)


# ============================================================================
# 2. 共用防全黑損失函數：前景加權 BCE + 高權重 Dice
#    (回傳格式與原 BCEDiceLoss 100% 相同：total_loss, bce_val, dice_val)
# ============================================================================
class WeightedBCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.35,
        dice_weight: float = 0.65,
        pos_weight: float = 4.0,
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)]))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight.to(logits.device, dtype=logits.dtype)
        )
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (union + self.smooth)).mean()
        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        return total_loss, bce_loss.item(), dice_loss.item()


# ============================================================================
# 3. Model v5：針孔透視投影 + 預訓練 SegFormer (MiT-B0) + CoordConv 2D 精修解碼器
# ============================================================================
class UpRefineBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.act(self.conv(x_up) + self.skip(x_up))


class SegFormerDecodeRefineHead(nn.Module):
    """
    All-MLP 多尺度融合解碼頭 + CoordConv 空間校準 + 3 階 2D 殘差精修上採樣
    輸入 MiT-B0 四尺度特徵：[(B,32,32,64), (B,64,16,32), (B,160,8,16), (B,256,4,8)]
    輸出最終遮罩 Logits  ：(B, 1, 256, 512)
    """

    def __init__(self, in_channels=(32, 64, 160, 256), embed_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.proj_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, embed_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU(),
                )
                for ch in in_channels
            ]
        )
        # 融合 4 尺度 (4 * embed_dim) + 2 通道歸一化 2D 座標 (CoordConv)
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(in_channels) + 2, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.up1 = UpRefineBlock2D(embed_dim, 128)  # 32x64  -> 64x128
        self.up2 = UpRefineBlock2D(128, 64)         # 64x128 -> 128x256
        self.up3 = UpRefineBlock2D(64, 32)          # 128x256 -> 256x512
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, feats):
        c1, c2, c3, c4 = feats
        target_hw = c1.shape[-2:]
        bsz, _, h, w = c1.shape
        device, dtype = c1.device, c1.dtype

        upsampled = []
        for f, proj in zip((c1, c2, c3, c4), self.proj_layers):
            x = proj(f)
            if x.shape[-2:] != target_hw:
                x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
            upsampled.append(x)

        # CoordConv：協助吸收雷達與相機之間微幅固定外參偏角
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(bsz, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(bsz, 1, h, w)

        fused = self.fuse(torch.cat(upsampled + [xx, yy], dim=1))
        x = self.up1(fused)
        x = self.up2(x)
        x = self.up3(x)
        return self.head(x)


class RadarSegFormerNet(nn.Module):
    """
    Model v6 (SegFormer 版)：Pinhole 2D 透視投影 + 預訓練 SegFormer (MiT-B0) + 2D 精修解碼器
    --------------------------------------------------------------------------------------
    輸入: (B, 1, 128, 48, 64) 3D 雷達體素（與 train.py / predict.py 100% 直接相容）
    輸出: (B, 1, 256, 512)    2D 車輛遮罩 Logits
    """

    def __init__(
        self,
        backbone_name: str = "nvidia/mit-b0",
        pretrained: bool = True,
        freeze_stages: int = 1,
        dropout: float = 0.15,
        voxel_shape=(128, 48, 64),
        x_range=(-8.0, 8.0),
        y_range=(0.0, 15.0),
        z_range=(-3.2, 3.2),
        proj_size=(128, 256),
        out_size=(256, 512),
        **kwargs,
    ):
        super().__init__()
        if not HAS_TRANSFORMERS:
            raise ImportError("RadarSegFormerNet 需要 transformers 套件，請執行: pip install transformers")

        self.out_size = out_size
        self.projector = PinholeRadarProjector(
            voxel_shape=voxel_shape,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            proj_size=proj_size,
        )

        # ImageNet 標準化常數
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if pretrained:
            self.encoder = SegformerModel.from_pretrained(backbone_name)
        else:
            # 離線推論或自我測試時使用完全對應 nvidia/mit-b0 的結構設定（免聯網）
            cfg = SegformerConfig(
                num_channels=3,
                num_encoder_blocks=4,
                depths=[2, 2, 2, 2],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[32, 64, 160, 256],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                drop_path_rate=0.1,
                reshape_last_stage=True,
            )
            self.encoder = SegformerModel(cfg)

        hidden_sizes = tuple(self.encoder.config.hidden_sizes)

        # 依需求凍結前 N 個 Stage（MiT 共 4 階：0~3，預設凍結 Stage 0 防小資料集過擬合）
        # 依需求凍結前 N 個 Stage（相容新版 stages 與舊版 encoder 結構）
        if freeze_stages > 0:
            if hasattr(self.encoder, "stages"):
                # 新版 transformers (Colab)：每個 Stage 封裝在 stages[i] 內
                for stage in self.encoder.stages[:freeze_stages]:
                    for p in stage.parameters():
                        p.requires_grad = False
            elif hasattr(self.encoder, "encoder"):
                # 舊版 transformers (v4.x)
                enc_body = self.encoder.encoder
                for stage_idx in range(min(freeze_stages, len(enc_body.patch_embeddings))):
                    for p in enc_body.patch_embeddings[stage_idx].parameters():
                        p.requires_grad = False
                    for p in enc_body.block[stage_idx].parameters():
                        p.requires_grad = False
                    for p in enc_body.layer_norm[stage_idx].parameters():
                        p.requires_grad = False
        self.decoder = SegFormerDecodeRefineHead(
            in_channels=hidden_sizes,
            embed_dim=256,
            dropout=dropout,
        )

    def get_param_groups(self, base_lr: float = 3e-4, encoder_lr_scale: float = 0.2, weight_decay: float = 1e-3):
        """
        差異化學習率分組（與你現有 train.py 的 hasattr(model, 'get_param_groups') 直接相容）：
        預訓練 MiT-B0 Encoder 用較低學習率微調，解碼頭用完整學習率快速收斂。
        """
        enc_decay, enc_no_decay = [], []
        dec_decay, dec_no_decay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = param.ndim < 2 or "bias" in name or "norm" in name
            if name.startswith("encoder."):
                (enc_no_decay if is_no_decay else enc_decay).append(param)
            else:
                (dec_no_decay if is_no_decay else dec_decay).append(param)

        enc_lr = base_lr * encoder_lr_scale
        return [
            {"params": enc_decay, "lr": enc_lr, "weight_decay": weight_decay},
            {"params": enc_no_decay, "lr": enc_lr, "weight_decay": 0.0},
            {"params": dec_decay, "lr": base_lr, "weight_decay": weight_decay},
            {"params": dec_no_decay, "lr": base_lr, "weight_decay": 0.0},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj_2d = self.projector(x)  # (B, 3, 128, 256)
        x_norm = (proj_2d - self.img_mean) / self.img_std

        outputs = self.encoder(pixel_values=x_norm, output_hidden_states=True)
        feats = outputs.hidden_states  # Tuple of 4: (1/4, 1/8, 1/16, 1/32)

        logits = self.decoder(feats)   # (B, 1, 256, 512)
        if logits.shape[-2:] != self.out_size:
            logits = F.interpolate(logits, size=self.out_size, mode="bilinear", align_corners=False)
        return logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RadarSegFormerNet(pretrained=False, freeze_stages=1).to(device)
    criterion = WeightedBCEDiceLoss(bce_weight=0.35, dice_weight=0.65, pos_weight=4.0).to(device)

    dummy_voxel = torch.zeros(2, 1, 128, 48, 64, device=device)
    dummy_voxel[:, :, 50:78, 18:32, 26:40] = 0.85
    dummy_target = torch.zeros(2, 1, 256, 512, device=device)
    dummy_target[:, :, 110:175, 190:310] = 1.0

    logits = model(dummy_voxel)
    loss, bce_v, dice_v = criterion(logits, dummy_target)
    loss.backward()

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    enc_p = sum(p.numel() for p in model.encoder.parameters())
    dec_p = sum(p.numel() for p in model.decoder.parameters())

    print("=" * 72)
    print("Model v6 (Pinhole Projection + SegFormer MiT-B0 + 2D Refine) 檢查通過")
    print(f"  總參數量 / 可訓練參數 : {total_p:,} / {train_p:,} ({total_p * 4 / 1024**2:.2f} MB)")
    print(f"    - MiT-B0 Encoder   : {enc_p:,}")
    print(f"    - Refine Decoder   : {dec_p:,}")
    print(f"  輸入 -> 輸出形狀      : {tuple(dummy_voxel.shape)} -> {tuple(logits.shape)}")
    print(f"  WeightedBCEDiceLoss  : total={loss.item():.4f} (bce={bce_v:.4f}, dice={dice_v:.4f})")
    print("=" * 72)