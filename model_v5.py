import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class FrontViewPhysicalProjector(nn.Module):
    """
    無參數 3D -> 2D 正視角物理投影層：
    將 3D 體素 (B, 1, X=128, Y=48, Z=64) 沿前向距離軸 Y 壓縮為 3 通道正視圖 (B, 3, H=64, W=128)：
      - Ch0: Max Power     (最強反射強度，標記金屬散射點)
      - Ch1: Depth of Max  (最強點對應的前向距離 Y，提供近大遠小透視尺度)
      - Ch2: Log Density   (沿深度方向非零體素密度，區分厚實車身與孤立雜點)
    並翻轉 Z 軸，使高度由上而下對齊相機影像座標。
    """

    def __init__(self, density_norm_count: float = 8.0):
        super().__init__()
        self.density_denom = math.log(1.0 + density_norm_count)

    def forward(self, voxel: torch.Tensor) -> torch.Tensor:
        # voxel: (B, 1, X, Y, Z) -> x: (B, X, Y, Z)
        x = voxel[:, 0].clamp(min=0.0)
        ny = x.shape[2]

        max_pow, max_idx = x.max(dim=2)  # (B, X, Z)
        valid = (max_pow > 0).float()

        depth = (max_idx.float() / max(ny - 1, 1)) * valid
        count = (x > 0).float().sum(dim=2)
        density = (torch.log1p(count) / self.density_denom).clamp(0.0, 1.0)

        # (B, 3, X, Z) -> (B, 3, Z, X) 並翻轉 Z 軸（高處在上方）
        proj = torch.stack([max_pow, depth, density], dim=1)
        proj = proj.permute(0, 1, 3, 2).contiguous()
        proj = torch.flip(proj, dims=[2])
        return proj  # (B, 3, 64, 128)


class Pretrained2DViTEncoder(nn.Module):
    """
    模式 A：使用 ImageNet 預訓練 2D ViT（預設 vit_tiny_patch16_224）作為純 ViT Encoder。
    輸入 (B, 3, 64, 128) -> 放大至 (B, 3, 128, 256) -> 擷取第 3、6、9、12 層特徵圖 (B, D, 8, 16)。
    """

    def __init__(
        self,
        vit_name: str = "vit_tiny_patch16_224",
        pretrained: bool = True,
        img_size=(128, 256),
        out_indices=(2, 5, 8, 11),
        freeze_blocks: int = 0,
    ):
        super().__init__()
        if not HAS_TIMM:
            raise ImportError(
                "模式 '2d_proj_vit' 需要 timm 套件，請先執行: pip install timm"
            )

        self.img_size = img_size
        self.out_indices = tuple(out_indices)

        # timm 會自動將 224x224 的預訓練位置編碼雙三次插值至 (128, 256) -> 8x16 個 Patch
        self.vit = timm.create_model(
            vit_name,
            pretrained=pretrained,
            img_size=img_size,
            num_classes=0,
        )
        self.embed_dim = self.vit.embed_dim
        self.num_prefix = getattr(self.vit, "num_prefix_tokens", 1)
        self.grid_h, self.grid_w = self.vit.patch_embed.grid_size

        # 凍結前 N 層（小資料集防過擬合選項）
        if freeze_blocks > 0:
            for p in self.vit.patch_embed.parameters():
                p.requires_grad = False
            for idx in range(min(freeze_blocks, len(self.vit.blocks))):
                for p in self.vit.blocks[idx].parameters():
                    p.requires_grad = False

        # ImageNet 標準化常數，讓輸入分佈貼合預訓練權重
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 註冊 Hook 擷取多層 ViT 特徵（相容所有 timm 版本）
        self._hook_feats = {}
        for idx in self.out_indices:
            self.vit.blocks[idx].register_forward_hook(self._make_hook(idx))

    def _make_hook(self, idx: int):
        def _hook(_module, _inp, output):
            self._hook_feats[idx] = output
        return _hook

    def forward(self, proj_2d: torch.Tensor):
        bsz = proj_2d.size(0)
        x = F.interpolate(proj_2d, size=self.img_size, mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std

        self._hook_feats.clear()
        _ = self.vit.forward_features(x)

        feats = []
        for idx in self.out_indices:
            tok = self._hook_feats[idx][:, self.num_prefix:, :]  # (B, 128, D)
            fmap = tok.transpose(1, 2).reshape(bsz, self.embed_dim, self.grid_h, self.grid_w)
            feats.append(fmap)
        self._hook_feats.clear()
        return feats  # List of 4 tensors: (B, D, 8, 16)


class PureTransformerBlock(nn.Module):
    """標準 Pre-LN Vision Transformer Block（供模式 B 純 3D ViT 使用）"""

    def __init__(self, embed_dim: int = 192, num_heads: int = 6, mlp_ratio: float = 2.0, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class Tubelet3DViTEncoder(nn.Module):
    """
    模式 B：零 CNN 前端之純 3D Patch ViT Encoder。
    直接將 (B, 1, 128, 48, 64) 切成 (8, 16, 8) 的 3D Tubelet（共 16×3×8 = 384 個 Token），
    經多層純 Self-Attention 後，將深度軸 Y=3 折疊為通道，輸出 4 組 (B, D, 8, 16) 特徵圖。
    """

    def __init__(
        self,
        voxel_shape=(128, 48, 64),
        patch_size=(8, 16, 8),
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 2.0,
        dropout: float = 0.2,
        out_indices=(1, 2, 4, 5),
    ):
        super().__init__()
        nx, ny, nz = voxel_shape
        px, py, pz = patch_size
        assert nx % px == 0 and ny % py == 0 and nz % pz == 0, "voxel_shape 需可被 patch_size 整除"

        self.gx, self.gy, self.gz = nx // px, ny // py, nz // pz  # (16, 3, 8)
        self.embed_dim = embed_dim
        self.out_indices = tuple(out_indices)

        # 純線性 3D Patch Embedding（相當於每個 3D 立方體做一次線性投影）
        self.patch_embed = nn.Conv3d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.patch_norm = nn.LayerNorm(embed_dim)

        # 因子化 3D 位置編碼（大幅減少過擬合）
        self.pos_x = nn.Parameter(torch.zeros(1, embed_dim, self.gx, 1, 1))
        self.pos_y = nn.Parameter(torch.zeros(1, embed_dim, 1, self.gy, 1))
        self.pos_z = nn.Parameter(torch.zeros(1, embed_dim, 1, 1, self.gz))
        for p in (self.pos_x, self.pos_y, self.pos_z):
            nn.init.trunc_normal_(p, std=0.02)

        self.blocks = nn.ModuleList(
            [
                PureTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth)
            ]
        )

        # 保留深度順序的 3D -> 2D 通道壓縮層（每個擷取層獨立壓縮）
        self.depth_collapse = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(embed_dim * self.gy, embed_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU(),
                )
                for _ in self.out_indices
            ]
        )

    def forward(self, voxel: torch.Tensor):
        bsz = voxel.size(0)
        x = self.patch_embed(voxel)  # (B, D, 16, 3, 8)
        pos = self.pos_x + self.pos_y + self.pos_z
        tokens = (x + pos).flatten(2).transpose(1, 2)  # (B, 384, D)
        tokens = self.patch_norm(tokens)

        feats = []
        collapse_idx = 0
        for blk_idx, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if blk_idx in self.out_indices:
                # 還原為 (B, D, X=16, Y=3, Z=8) -> 排列成 (B, D*Y, Z=8, X=16) 並翻轉 Z 軸
                vol = tokens.transpose(1, 2).reshape(bsz, self.embed_dim, self.gx, self.gy, self.gz)
                vol = vol.permute(0, 1, 3, 4, 2).contiguous()  # (B, D, Y, Z, X)
                vol = torch.flip(vol, dims=[3])
                f2d = vol.reshape(bsz, self.embed_dim * self.gy, self.gz, self.gx)  # (B, 3*D, 8, 16)
                feats.append(self.depth_collapse[collapse_idx](f2d))
                collapse_idx += 1
        return feats  # List of 4 tensors: (B, D, 8, 16)


class ConvResBlock2D(nn.Module):
    """2D 殘差卷積精修塊"""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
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
        return self.act(self.block(x) + self.skip(x))


class MultiScaleCNNDecoder(nn.Module):
    """
    UNETR 風格多尺度 2D CNN 解碼器：
    接收 ViT 4 個層級的特徵 [f1, f2, f3, f4] (皆為 B, D, 8, 16) 與 2D 物理正視圖 Skip (B, 3, 64, 128)，
    逐級上採樣並融合多層語意，最終輸出 (B, 1, 256, 512) 遮罩 Logits。
    """

    def __init__(self, embed_dim: int = 192, use_low_level_skip: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_low_level_skip = use_low_level_skip

        # 深層 f4 (8x16)
        self.bottleneck = ConvResBlock2D(embed_dim, 160, dropout=dropout)

        # Stage 16x32：融合 f3
        self.skip3_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
        )
        self.dec_16x32 = ConvResBlock2D(160 + 96, 128, dropout=dropout)

        # Stage 32x64：融合 f2
        self.skip2_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.dec_32x64 = ConvResBlock2D(128 + 64, 64, dropout=dropout)

        # Stage 64x128：融合 f1 (+ 物理正視投影定位錨點)
        self.skip1_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        if use_low_level_skip:
            self.low_skip_conv = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.GELU(),
            )
            in_64x128 = 64 + 32 + 16
        else:
            in_64x128 = 64 + 32

        self.dec_64x128 = ConvResBlock2D(in_64x128, 48, dropout=0.0)

        # Stage 128x256 -> 256x512
        self.dec_128x256 = ConvResBlock2D(48, 24, dropout=0.0)
        self.dec_256x512 = ConvResBlock2D(24, 16, dropout=0.0)

        self.head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, vit_feats, low_level_proj: torch.Tensor = None) -> torch.Tensor:
        f1, f2, f3, f4 = vit_feats  # 皆為 (B, D, 8, 16)

        # 8x16 -> 16x32
        x = self.bottleneck(f4)
        x = F.interpolate(x, size=(16, 32), mode="bilinear", align_corners=False)
        s3 = self.skip3_proj(F.interpolate(f3, size=(16, 32), mode="bilinear", align_corners=False))
        x = self.dec_16x32(torch.cat([x, s3], dim=1))

        # 16x32 -> 32x64
        x = F.interpolate(x, size=(32, 64), mode="bilinear", align_corners=False)
        s2 = self.skip2_proj(F.interpolate(f2, size=(32, 64), mode="bilinear", align_corners=False))
        x = self.dec_32x64(torch.cat([x, s2], dim=1))

        # 32x64 -> 64x128
        x = F.interpolate(x, size=(64, 128), mode="bilinear", align_corners=False)
        s1 = self.skip1_proj(F.interpolate(f1, size=(64, 128), mode="bilinear", align_corners=False))
        if self.use_low_level_skip and low_level_proj is not None:
            s0 = self.low_skip_conv(low_level_proj)
            x = self.dec_64x128(torch.cat([x, s1, s0], dim=1))
        else:
            x = self.dec_64x128(torch.cat([x, s1], dim=1))

        # 64x128 -> 128x256 -> 256x512
        x = F.interpolate(x, size=(128, 256), mode="bilinear", align_corners=False)
        x = self.dec_128x256(x)

        x = F.interpolate(x, size=(256, 512), mode="bilinear", align_corners=False)
        x = self.dec_256x512(x)
        return self.head(x)


class RadarViT2CNNNet(nn.Module):
    """
    ViT Encoder + Multi-Scale 2D CNN Decoder
    ----------------------------------------
    輸入: (B, 1, 128, 48, 64) 3D 雷達體素
    輸出: (B, 1, 256, 512)    2D 車輛遮罩 Logits

    encoder_type:
      - "2d_proj_vit" (推薦): 3D->2D 物理深度投影 + ImageNet 預訓練 vit_tiny_patch16_224
      - "3d_vit"             : 零 CNN 前端的純 3D Tubelet ViT Encoder（不需安裝 timm）
    """

    def __init__(
        self,
        encoder_type: str = "2d_proj_vit",
        vit_name: str = "vit_tiny_patch16_224",
        pretrained: bool = True,
        freeze_blocks: int = 4,
        use_low_level_skip: bool = True,
        dropout: float = 0.15,
        out_size=(256, 512),
        **kwargs,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.out_size = out_size
        self.projector = FrontViewPhysicalProjector()

        if encoder_type == "2d_proj_vit":
            self.encoder = Pretrained2DViTEncoder(
                vit_name=vit_name,
                pretrained=pretrained,
                img_size=(128, 256),
                out_indices=(2, 5, 8, 11),
                freeze_blocks=freeze_blocks,
            )
            embed_dim = self.encoder.embed_dim
        elif encoder_type == "3d_vit":
            self.encoder = Tubelet3DViTEncoder(
                voxel_shape=(128, 48, 64),
                patch_size=(8, 16, 8),
                embed_dim=192,
                depth=6,
                num_heads=6,
                mlp_ratio=2.0,
                dropout=dropout,
                out_indices=(1, 2, 4, 5),
            )
            embed_dim = self.encoder.embed_dim
        else:
            raise ValueError(f"不支援的 encoder_type: {encoder_type}，請選 '2d_proj_vit' 或 '3d_vit'")

        self.decoder = MultiScaleCNNDecoder(
            embed_dim=embed_dim,
            use_low_level_skip=use_low_level_skip,
            dropout=dropout,
        )

    def get_param_groups(self, base_lr: float = 3e-4, encoder_lr_scale: float = 0.1, weight_decay: float = 1e-4):
        """
        差異化學習率分組：
        預訓練 ViT Encoder 用較低學習率微調（0.1x），CNN Decoder 用完整學習率快速收斂。
        """
        enc_decay, enc_no_decay = [], []
        dec_decay, dec_no_decay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = param.ndim < 2 or "bias" in name or "norm" in name or "pos" in name
            if name.startswith("encoder."):
                (enc_no_decay if is_no_decay else enc_decay).append(param)
            else:
                (dec_no_decay if is_no_decay else dec_decay).append(param)

        enc_lr = base_lr * (encoder_lr_scale if self.encoder_type == "2d_proj_vit" else 1.0)
        return [
            {"params": enc_decay, "lr": enc_lr, "weight_decay": weight_decay},
            {"params": enc_no_decay, "lr": enc_lr, "weight_decay": 0.0},
            {"params": dec_decay, "lr": base_lr, "weight_decay": weight_decay},
            {"params": dec_no_decay, "lr": base_lr, "weight_decay": 0.0},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj_2d = self.projector(x)  # (B, 3, 64, 128)
        if self.encoder_type == "2d_proj_vit":
            vit_feats = self.encoder(proj_2d)
        else:
            vit_feats = self.encoder(x)

        logits = self.decoder(vit_feats, low_level_proj=proj_2d)
        if logits.shape[-2:] != self.out_size:
            logits = F.interpolate(logits, size=self.out_size, mode="bilinear", align_corners=False)
        return logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_voxel = torch.zeros(2, 1, 128, 48, 64, device=device)
    dummy_voxel[:, :, 45:80, 12:28, 20:42] = 0.85

    for mode in ("3d_vit", "2d_proj_vit"):
        if mode == "2d_proj_vit" and not HAS_TIMM:
            print("[略過 2d_proj_vit] 尚未安裝 timm，請執行 pip install timm 後再測試")
            continue

        # 自我測試設 pretrained=False 避免無網路環境報錯；實際訓練請保持 pretrained=True
        model = RadarViT2CNNNet(encoder_type=mode, pretrained=False).to(device)
        out = model(dummy_voxel)
        loss = F.binary_cross_entropy_with_logits(out, torch.zeros_like(out))
        loss.backward()

        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        enc_p = sum(p.numel() for p in model.encoder.parameters())
        dec_p = sum(p.numel() for p in model.decoder.parameters())

        print("=" * 72)
        print(f"RadarViT2CNNNet [{mode}] 檢查通過")
        print(f"  總參數量 / 可訓練參數 : {total_p:,} / {train_p:,} ({total_p * 4 / 1024**2:.2f} MB)")
        print(f"    - ViT Encoder      : {enc_p:,}")
        print(f"    - 2D CNN Decoder   : {dec_p:,}")
        print(f"  輸入 -> 輸出形狀      : {tuple(dummy_voxel.shape)} -> {tuple(out.shape)}")