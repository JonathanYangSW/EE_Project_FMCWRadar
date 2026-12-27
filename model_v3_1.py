import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    """標準全容量 3D 殘差區塊，保留完整 3D 空間表達力。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(channels),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv(x))


class ResUpBlock2D(nn.Module):
    """雙線性上採樣 + 雙層 3x3 殘差卷積，強化高頻邊緣輪廓還原且避免棋盤格偽影。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x)
        out = self.conv2(self.conv1(x_up))
        return self.act(out + self.skip(x_up))


class FiLM2D(nn.Module):
    """特徵級線性調變層（Feature-wise Linear Modulation），將 6 維質心與姿態條件注入 2D 特徵圖。"""

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels * 2),
        )
        # 初始為恆等變換 (gamma=0 -> 1+gamma=1, beta=0)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.net(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class VoxelCentroidExtractor(nn.Module):
    """
    無參數物理特徵層：從 3D 體素強度計算能量加權 3D 質心與三軸散射標準差。
    輸入: (B, 1, NX, NY, NZ)
    輸出: stats (B, 6) -> [cx, cy, cz, sx, sy, sz]，座標正規化至 [-1, 1]
    """

    def __init__(self, voxel_shape=(128, 48, 64)):
        super().__init__()
        nx, ny, nz = voxel_shape
        self.register_buffer("gx", torch.linspace(-1.0, 1.0, nx).view(1, 1, nx, 1, 1))
        self.register_buffer("gy", torch.linspace(-1.0, 1.0, ny).view(1, 1, 1, ny, 1))
        self.register_buffer("gz", torch.linspace(-1.0, 1.0, nz).view(1, 1, 1, 1, nz))

    def forward(self, voxel: torch.Tensor) -> torch.Tensor:
        w = voxel.clamp(min=0.0)
        w_sum = w.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1e-6)
        w_norm = w / w_sum

        cx = (w_norm * self.gx).sum(dim=(2, 3, 4))
        cy = (w_norm * self.gy).sum(dim=(2, 3, 4))
        cz = (w_norm * self.gz).sum(dim=(2, 3, 4))

        vx = (w_norm * (self.gx - cx.view(-1, 1, 1, 1, 1)) ** 2).sum(dim=(2, 3, 4))
        vy = (w_norm * (self.gy - cy.view(-1, 1, 1, 1, 1)) ** 2).sum(dim=(2, 3, 4))
        vz = (w_norm * (self.gz - cz.view(-1, 1, 1, 1, 1)) ** 2).sum(dim=(2, 3, 4))

        sx = torch.sqrt(vx.clamp(min=1e-6))
        sy = torch.sqrt(vy.clamp(min=1e-6))
        sz = torch.sqrt(vz.clamp(min=1e-6))

        return torch.cat([cx, cy, cz, sx, sy, sz], dim=1)  # (B, 6)


class CentroidAlignedRoI3D(nn.Module):
    """
    3D 質心對齊局部裁切層（Differentiable 3D RoI Grid Sample）：
    以點雲能量加權質心 (cx, cy, cz) 為中心，從全域體素擷取固定尺度的局部車體 3D 體素 (64, 32, 32)，
    在保留完整 3D 幾何拓撲的前提下實現空間置中對齊。
    """

    def __init__(self, roi_shape=(64, 32, 32), half_span=(0.50, 0.45, 0.60)):
        super().__init__()
        rx, ry, rz = roi_shape
        hx, hy, hz = half_span
        lx = torch.linspace(-hx, hx, rx)
        ly = torch.linspace(-hy, hy, ry)
        lz = torch.linspace(-hz, hz, rz)
        # meshgrid 維度對應 (D_out=rx, H_out=ry, W_out=rz)
        gx, gy, gz = torch.meshgrid(lx, ly, lz, indexing="ij")
        self.register_buffer("base_x", gx.unsqueeze(0))  # (1, rx, ry, rz)
        self.register_buffer("base_y", gy.unsqueeze(0))
        self.register_buffer("base_z", gz.unsqueeze(0))

    def forward(self, voxel: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        # voxel: (B, 1, D=NX, H=NY, W=NZ)
        # PyTorch 5D grid_sample 最後一維順序為 (x->W=NZ, y->H=NY, z->D=NX)
        cx = stats[:, 0].view(-1, 1, 1, 1)
        cy = stats[:, 1].view(-1, 1, 1, 1)
        cz = stats[:, 2].view(-1, 1, 1, 1)

        grid_z_dim = self.base_x + cx  # 對應 D=NX
        grid_y_dim = self.base_y + cy  # 對應 H=NY
        grid_x_dim = self.base_z + cz  # 對應 W=NZ

        grid = torch.stack([grid_x_dim, grid_y_dim, grid_z_dim], dim=-1)  # (B, rx, ry, rz, 3)
        roi_voxel = F.grid_sample(
            voxel, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return roi_voxel  # (B, 1, 64, 32, 32)


class LocationBranch(nn.Module):
    """
    Part 1：全容量車輛位置判定網路 (Where)
    使用標準 3D 卷積 + CoordConv3D + 質心統計，預測車輛在 2D 畫面中的中心與寬高 [tx, ty, sx, sy]。
    """

    def __init__(self, voxel_shape=(128, 48, 64), dropout: float = 0.2):
        super().__init__()
        nx, ny, nz = voxel_shape
        gx = torch.linspace(-1.0, 1.0, nx).view(1, 1, nx, 1, 1).expand(1, 1, nx, ny, nz)
        gy = torch.linspace(-1.0, 1.0, ny).view(1, 1, 1, ny, 1).expand(1, 1, nx, ny, nz)
        gz = torch.linspace(-1.0, 1.0, nz).view(1, 1, 1, 1, nz).expand(1, 1, nx, ny, nz)
        self.register_buffer("coord_grid", torch.cat([gx, gy, gz], dim=1))  # (1, 3, NX, NY, NZ)

        # 全容量標準 3D CNN Encoder (4 -> 32 -> 64 -> 128 -> 256)
        self.encoder = nn.Sequential(
            nn.Conv3d(4, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.spatial_pool = nn.AdaptiveAvgPool3d((4, 2, 2))  # 256 * 16 = 4096

        self.head = nn.Sequential(
            nn.Linear(256 * 4 * 2 * 2 + 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.out_proj = nn.Linear(128, 4)

        # 初始化為畫面中央、覆蓋約 65% 面積，確保訓練初期預測框與真值重疊以維持穩定梯度
        nn.init.zeros_(self.out_proj.weight)
        self.out_proj.bias.data.copy_(torch.tensor([0.0, 0.0, 0.65, 0.65]))

    def forward(self, voxel: torch.Tensor, centroid_stats: torch.Tensor) -> torch.Tensor:
        bsz = voxel.size(0)
        coords = self.coord_grid.expand(bsz, -1, -1, -1, -1)
        mask = (voxel > 0).float()
        x_in = torch.cat([voxel, coords * mask], dim=1)  # (B, 4, NX, NY, NZ)

        feat = self.encoder(x_in)
        pooled = self.spatial_pool(feat).flatten(1)  # (B, 4096)
        h = self.head(torch.cat([pooled, centroid_stats], dim=1))
        raw = self.out_proj(h)

        tx = 0.85 * torch.tanh(raw[:, 0])
        ty = 0.85 * torch.tanh(raw[:, 1])
        sx = 0.08 + 0.87 * torch.sigmoid(raw[:, 2])
        sy = 0.08 + 0.87 * torch.sigmoid(raw[:, 3])
        return torch.stack([tx, ty, sx, sy], dim=1)


class ShapeBranch(nn.Module):
    """
    Part 2：高清晰度車輛形狀判定網路 (What) — v3.1 核心強化
    1. 拔除全域池化，改以「3D 質心對齊裁切 + 標準 3D 殘差編碼 + Depth-Collapse」保留 (Z, X) 空間拓撲。
    2. 導入全 6 維質心與散射標準差 [cx, cy, cz, sx, sy, sz]，透過 FiLM 調變傳遞距離、視角與姿態資訊。
    3. 在 (4, 8) 空間網格上加入 2D Self-Attention 進行全局車身形狀補全。
    4. 以 1:2 比例輸出 (1, 128, 256) 標準置中車身輪廓，搭配 ResUpBlock2D 強化邊緣銳利度。
    """

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.roi_crop = CentroidAlignedRoI3D(roi_shape=(64, 32, 32), half_span=(0.50, 0.45, 0.60))

        # 局部 3D 編碼器: (1, 64, 32, 32) -> (128, X=8, Y=4, Z=4)
        self.encoder3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),   # (32, 32, 16, 16)
            nn.BatchNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock3D(32),

            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # (64, 16, 8, 8)
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock3D(64),

            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),  # (128, 8, 4, 4)
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock3D(128),
        )

        # Depth-Collapse: Y=4 併入通道 (128 * 4 = 512) -> 投影至 512 通道 (H=4, W=8)
        self.collapse_proj = nn.Sequential(
            nn.Conv2d(128 * 4, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # 4x8 = 32 tokens 全局注意力，協助補齊車窗/引擎蓋等鏡面反射空洞
        self.norm1 = nn.LayerNorm(512)
        self.attn = nn.MultiheadAttention(embed_dim=512, num_heads=8, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(512)
        self.ffn = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.Dropout(dropout),
        )

        # 6 維姿態與距離條件 FiLM 調變
        self.film_bottleneck = FiLM2D(cond_dim=6, channels=512)
        self.film_mid = FiLM2D(cond_dim=6, channels=128)

        # 2D 殘差解碼器: (512, 4, 8) -> (1, 128, 256)
        self.up1 = ResUpBlock2D(512, 256)  # (256,   8,  16)
        self.up2 = ResUpBlock2D(256, 128)  # (128,  16,  32)
        self.up3 = ResUpBlock2D(128,  64)  # ( 64,  32,  64)
        self.up4 = ResUpBlock2D( 64,  32)  # ( 32,  64, 128)
        self.up5 = ResUpBlock2D( 32,  16)  # ( 16, 128, 256)
        self.out_conv = nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, voxel: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        roi = self.roi_crop(voxel, stats)      # (B, 1, 64, 32, 32)
        feat3d = self.encoder3d(roi)           # (B, 128, X=8, Y=4, Z=4)

        # 空間軸對齊: (B, C, Y=4, Z=4, X=8)，並翻轉 Z 軸使高處對齊影像上方
        x = feat3d.permute(0, 1, 3, 4, 2).contiguous()
        x = torch.flip(x, dims=[3])
        b, c, y, h, w = x.shape
        x = x.reshape(b, c * y, h, w)          # (B, 512, H=4, W=8)
        x = self.collapse_proj(x)

        # 2D Spatial Self-Attention (32 tokens)
        tokens = x.flatten(2).transpose(1, 2)  # (B, 32, 512)
        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        x = tokens.transpose(1, 2).reshape(b, 512, h, w)

        # 注入 6 維質心與姿態條件並逐層殘差上採樣至 128x256
        x = self.film_bottleneck(x, stats)
        x = self.up1(x)
        x = self.up2(x)
        x = self.film_mid(x, stats)
        x = self.up3(x)
        x = self.up4(x)
        x = self.up5(x)
        canonical_logits = self.out_conv(x)    # (B, 1, 128, 256)
        return canonical_logits


class DifferentiableSpatialComposer(nn.Module):
    """可微分空間拼裝層（Spatial Transformer），將 128x256 標準車身貼回 256x512 畫布。"""

    def __init__(self, out_size=(256, 512), bg_logit: float = -6.0):
        super().__init__()
        self.out_h, self.out_w = out_size
        self.bg_logit = bg_logit

    def forward(self, canonical_logits: torch.Tensor, bbox_params: torch.Tensor) -> torch.Tensor:
        bsz = canonical_logits.size(0)
        tx = bbox_params[:, 0]
        ty = bbox_params[:, 1]
        sx = bbox_params[:, 2].clamp(min=0.05)
        sy = bbox_params[:, 3].clamp(min=0.05)

        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy
        zeros = torch.zeros_like(tx)

        row1 = torch.stack([inv_sx, zeros, -tx * inv_sx], dim=1)
        row2 = torch.stack([zeros, inv_sy, -ty * inv_sy], dim=1)
        theta = torch.stack([row1, row2], dim=1)

        grid = F.affine_grid(
            theta,
            size=(bsz, 1, self.out_h, self.out_w),
            align_corners=False,
        )
        shifted = canonical_logits - self.bg_logit
        warped = F.grid_sample(
            shifted, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        return warped + self.bg_logit


class PostComposeRefiner(nn.Module):
    """
    拼裝後殘差邊緣精修層：
    修復 F.grid_sample 雙線性插值造成的邊緣模糊，將車身輪廓重新銳化。
    """

    def __init__(self, channels: int = 32):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.res1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        # 空洞卷積擴大邊緣上下文視野
        self.res2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)
        self.out_conv = nn.Conv2d(channels, 1, kernel_size=3, padding=1)

        # 零初始化輸出層，確保訓練初期為恆等映射，穩定承接拼裝層梯度
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, composed_logits: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(composed_logits)
        x = self.in_conv(torch.cat([composed_logits, prob], dim=1))
        x = self.act(x + self.res1(x))
        x = self.act(x + self.res2(x))
        delta = self.out_conv(x)
        return composed_logits + delta


class Radar3Dto2DNet(nn.Module):
    """
    Model v3.1：高清晰度解耦式「位置判定 + 拓撲保留形狀生成 + 邊緣精修」神經網路
    ------------------------------------------------------------------------
    完全相容現有 train.py / predict.py，無須修改 model_v1.py：
      Input : (B, 1, 128, 48, 64) 3D 雷達體素張量
      Output: (B, 1, 256, 512)    2D 車輛遮罩 Logits
    """

    def __init__(
        self,
        dropout: float = 0.2,
        voxel_shape=(128, 48, 64),
        out_size=(256, 512),
        **kwargs,
    ):
        super().__init__()
        self.centroid_extractor = VoxelCentroidExtractor(voxel_shape=voxel_shape)
        self.location_net = LocationBranch(voxel_shape=voxel_shape, dropout=dropout)
        self.shape_net = ShapeBranch(dropout=dropout)
        self.composer = DifferentiableSpatialComposer(out_size=out_size, bg_logit=-6.0)
        self.refiner = PostComposeRefiner(channels=32)

    def forward_decoupled(self, x: torch.Tensor):
        """
        回傳 (最終精修 Logits, 預測框 [tx, ty, sx, sy], 置中標準形狀 128x256 Logits)。
        """
        stats = self.centroid_extractor(x)                    # (B, 6)
        bbox_params = self.location_net(x, stats)             # (B, 4)
        canonical_logits = self.shape_net(x, stats)           # (B, 1, 128, 256)
        composed_logits = self.composer(canonical_logits, bbox_params)  # (B, 1, 256, 512)
        full_logits = self.refiner(composed_logits)           # (B, 1, 256, 512)
        return full_logits, bbox_params, canonical_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full_logits, _, _ = self.forward_decoupled(x)
        return full_logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Radar3Dto2DNet(dropout=0.2).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    loc_params = sum(p.numel() for p in model.location_net.parameters())
    shp_params = sum(p.numel() for p in model.shape_net.parameters())
    ref_params = sum(p.numel() for p in model.refiner.parameters())

    dummy_voxel = torch.zeros(2, 1, 128, 48, 64, device=device)
    dummy_voxel[:, :, 50:70, 15:25, 25:40] = 0.8

    logits, bbox, shape_logits = model.forward_decoupled(dummy_voxel)
    dummy_target = torch.zeros_like(logits)
    dummy_target[:, :, 100:180, 180:320] = 1.0

    loss = F.binary_cross_entropy_with_logits(logits, dummy_target)
    loss.backward()

    loc_grad = model.location_net.out_proj.weight.grad.abs().sum().item()
    shp_grad = model.shape_net.out_conv.weight.grad.abs().sum().item()
    ref_grad = model.refiner.out_conv.weight.grad.abs().sum().item()

    print("=" * 72)
    print("Model v3.1 (High-Clarity Decoupled RoI + DepthCollapse + Refiner) 檢查通過")
    print(f"  總參數量          : {total_params:,} ({total_params * 4 / 1024**2:.2f} MB)")
    print(f"    - LocationNet   : {loc_params:,}")
    print(f"    - ShapeNet      : {shp_params:,}")
    print(f"    - Edge Refiner  : {ref_params:,}")
    print(f"  輸入張量形狀      : {tuple(dummy_voxel.shape)}")
    print(f"  標準形狀輸出      : {tuple(shape_logits.shape)}")
    print(f"  預測框參數        : {bbox[0].detach().cpu().numpy().round(3)}  ([tx, ty, sx, sy])")
    print(f"  最終畫布輸出      : {tuple(logits.shape)}")
    print(f"  三模組梯度確認    : Loc={loc_grad:.6f} | Shape={shp_grad:.6f} | Refiner={ref_grad:.6f}")
    print("=" * 72)
