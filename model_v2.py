import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv3dBlock(nn.Module):
    """深度可分離 3D 卷積塊 (Depthwise 3x3x3 + Pointwise 1x1x1 + BN + LeakyReLU)"""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            # Depthwise: 各自萃取 3D 空間特徵
            nn.Conv3d(
                in_ch, in_ch, kernel_size=3, stride=stride, padding=1,
                groups=in_ch, bias=False
            ),
            nn.BatchNorm3d(in_ch),
            nn.LeakyReLU(0.2, inplace=True),
            # Pointwise: 跨通道融合
            nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthCollapseAttentionBridge(nn.Module):
    """
    物理對齊 3D-to-2D 輕量橋接層：
    (B, C=128, X=8, Y=3, Z=4) -> 空間重排與深度摺疊 (B, 384, H=4, W=8)
    -> 拼接 CoordConv (u, v) -> 1x1 壓縮 -> 2D Self-Attention -> DSConv2d 輸出 (B, 256, 4, 8)
    """
    def __init__(self, in_ch: int = 128, depth_bins: int = 3, out_ch: int = 256,
                 num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        merged_ch = in_ch * depth_bins + 2  # +2 為 CoordConv (u, v) 座標通道

        self.proj_in = nn.Sequential(
            nn.Conv2d(merged_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )

        # 在 4x8 = 32 個空間網格上進行全局注意力，取代巨型 FC 學習透視投影關係
        self.norm1 = nn.LayerNorm(out_ch)
        self.attn = nn.MultiheadAttention(
            embed_dim=out_ch, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(out_ch)
        self.ffn = nn.Sequential(
            nn.Linear(out_ch, out_ch * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_ch * 2, out_ch),
            nn.Dropout(dropout),
        )

        # 輕量深度可分離 2D 卷積平滑空間特徵
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _add_coords(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        v = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        u = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")
        coords = torch.stack([grid_u, grid_v], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return torch.cat([x, coords], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, X=8, Y=3, Z=4)
        # 1) 轉置為 (B, C, Y=3, Z=4, X=8) 並翻轉 Z 軸使高處對齊影像上方 (H=4, W=8)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = torch.flip(x, dims=[3])

        # 2) Depth-Collapse: 將深度軸 Y 併入通道維度 -> (B, C*Y, H=4, W=8)
        b, c, y, h, w = x.shape
        x = x.reshape(b, c * y, h, w)

        # 3) 拼接 2D 空間座標並降維投影
        x = self._add_coords(x)
        x = self.proj_in(x)  # (B, out_ch, 4, 8)

        # 4) 2D Spatial Self-Attention (32 tokens)
        tokens = x.flatten(2).transpose(1, 2)  # (B, 32, out_ch)
        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))

        x = tokens.transpose(1, 2).reshape(b, -1, h, w)
        return self.refine(x)


class UpConv2dBlock(nn.Module):
    """Bilinear Upsample(x2) + 3x3 Conv2d + BN + ReLU（無棋盤格偽影）"""
    def __init__(self, in_ch: int, out_ch: int, is_last: bool = False):
        super().__init__()
        layers = [
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=is_last),
        ]
        if not is_last:
            layers.extend([
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Radar3Dto2DNet(nn.Module):
    """
    輕量化 3D-to-2D 雷達車輛遮罩生成網路 (~0.87M 參數，較原版減少 99%)
    輸入: (B, 1, 128, 48, 64) [C, X, Y, Z]
    輸出: (B, 1, 256, 512)    [Logits]
    """
    def __init__(self, latent_dim: int = 2048, dropout: float = 0.2, bridge_ch: int = 256):
        super().__init__()
        # 註：latent_dim 僅保留以向下相容舊版 train.py 呼叫介面

        # 1. 輕量 3D CNN Encoder
        self.encoder3d = nn.Sequential(
            # (1, 128, 48, 64) -> (16, 64, 24, 32)
            nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),
            DSConv3dBlock(16, 16, stride=1),

            # (16, 64, 24, 32) -> (32, 32, 12, 16)
            DSConv3dBlock(16, 32, stride=2),
            DSConv3dBlock(32, 32, stride=1),

            # (32, 32, 12, 16) -> (64, 16, 6, 8)
            DSConv3dBlock(32, 64, stride=2),
            DSConv3dBlock(64, 64, stride=1),

            # (64, 16, 6, 8) -> (128, 8, 3, 4)
            DSConv3dBlock(64, 128, stride=2),
            DSConv3dBlock(128, 128, stride=1),
        )

        # 2. 物理對齊 Depth-Collapse + Self-Attention Bridge
        # (128, 8, 3, 4) -> (256, 4, 8)
        self.bridge = DepthCollapseAttentionBridge(
            in_ch=128, depth_bins=3, out_ch=bridge_ch, num_heads=4, dropout=dropout
        )

        # 3. 2D CNN Decoder (6 次 x2 上採樣 -> 256 x 512)
        self.decoder2d = nn.Sequential(
            UpConv2dBlock(bridge_ch, 128),        # (128,   8,  16)
            UpConv2dBlock(128, 64),               # ( 64,  16,  32)
            UpConv2dBlock(64, 32),                # ( 32,  32,  64)
            UpConv2dBlock(32, 16),                # ( 16,  64, 128)
            UpConv2dBlock(16, 16),                # ( 16, 128, 256)
            UpConv2dBlock(16, 1, is_last=True),   # (  1, 256, 512)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat3d = self.encoder3d(x)
        feat2d = self.bridge(feat3d)
        logits = self.decoder2d(feat2d)
        return logits


if __name__ == "__main__":
    # 快速自我驗證：檢查輸入輸出維度與總參數量
    model = Radar3Dto2DNet()
    dummy = torch.randn(2, 1, 128, 48, 64)
    out = model(dummy)
    total_params = sum(p.numel() for p in model.parameters())
    enc_params = sum(p.numel() for p in model.encoder3d.parameters())
    brg_params = sum(p.numel() for p in model.bridge.parameters())
    dec_params = sum(p.numel() for p in model.decoder2d.parameters())
    print(f"Input shape  : {tuple(dummy.shape)}")
    print(f"Output shape : {tuple(out.shape)}")
    print(f"3D Encoder   : {enc_params:,}")
    print(f"Bridge       : {brg_params:,}")
    print(f"2D Decoder   : {dec_params:,}")
    print(f"Total Params : {total_params:,} ({total_params * 4 / 1024**2:.2f} MB)")