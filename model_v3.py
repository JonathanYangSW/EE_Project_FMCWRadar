import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv3dBlock(nn.Module):
    """輕量級 3D 深度可分離卷積區塊（Depthwise + Pointwise），大幅降低參數量。"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(
                in_ch, in_ch, kernel_size=3, stride=stride, padding=1,
                groups=in_ch, bias=False
            ),
            nn.BatchNorm3d(in_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConvBlock2D(nn.Module):
    """雙線性上採樣 + 3x3 卷積，避免反卷積棋盤格偽影。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VoxelCentroidExtractor(nn.Module):
    """
    無參數物理特徵層：直接從 3D 體素強度計算可微分的「能量加權 3D 質心與空間分佈寬度」。
    輸入: (B, 1, NX, NY, NZ)
    輸出: stats (B, 6) -> [cx, cy, cz, sx, sy, sz]，座標皆正規化至 [-1, 1]
    """

    def __init__(self, voxel_shape=(128, 48, 64)):
        super().__init__()
        nx, ny, nz = voxel_shape
        gx = torch.linspace(-1.0, 1.0, nx).view(1, 1, nx, 1, 1)
        gy = torch.linspace(-1.0, 1.0, ny).view(1, 1, 1, ny, 1)
        gz = torch.linspace(-1.0, 1.0, nz).view(1, 1, 1, 1, nz)
        self.register_buffer("gx", gx)
        self.register_buffer("gy", gy)
        self.register_buffer("gz", gz)

    def forward(self, voxel: torch.Tensor):
        # 使用體素強度作為權重（空體素為 0）
        w = voxel.clamp(min=0.0)
        w_sum = w.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1e-6)
        w_norm = w / w_sum

        cx = (w_norm * self.gx).sum(dim=(2, 3, 4))  # (B, 1)
        cy = (w_norm * self.gy).sum(dim=(2, 3, 4))
        cz = (w_norm * self.gz).sum(dim=(2, 3, 4))

        # 計算標準差，提供目標尺寸與散射範圍線索
        vx = (w_norm * (self.gx - cx.view(-1, 1, 1, 1, 1)) ** 2).sum(dim=(2, 3, 4))
        vy = (w_norm * (self.gy - cy.view(-1, 1, 1, 1, 1)) ** 2).sum(dim=(2, 3, 4))
        vz = (w_norm * (self.gz - cz.view(-1, 1, 1, 1, 1)) ** 2).sum(dim=(2, 3, 4))

        sx = torch.sqrt(vx.clamp(min=1e-6))
        sy = torch.sqrt(vy.clamp(min=1e-6))
        sz = torch.sqrt(vz.clamp(min=1e-6))

        stats = torch.cat([cx, cy, cz, sx, sy, sz], dim=1)  # (B, 6)
        return stats


class LocationBranch(nn.Module):
    """
    Part 1：車輛位置判定網路 (Where)
    結合 3D 座標感知卷積（CoordConv3D）與能量加權質心，預測車輛在 2D 畫面中的位置與大小：
      tx, ty in [-0.85, 0.85] (2D 畫面中心座標)
      sx, sy in [0.08, 0.95]  (2D 畫面寬高比例)
    """

    def __init__(self, voxel_shape=(128, 48, 64), dropout: float = 0.2):
        super().__init__()
        nx, ny, nz = voxel_shape
        # 預先建立 3D 全域座標網格供 CoordConv 使用
        gx = torch.linspace(-1.0, 1.0, nx).view(1, 1, nx, 1, 1).expand(1, 1, nx, ny, nz)
        gy = torch.linspace(-1.0, 1.0, ny).view(1, 1, 1, ny, 1).expand(1, 1, nx, ny, nz)
        gz = torch.linspace(-1.0, 1.0, nz).view(1, 1, 1, 1, nz).expand(1, 1, nx, ny, nz)
        self.register_buffer("coord_grid", torch.cat([gx, gy, gz], dim=1))  # (1, 3, NX, NY, NZ)

        # 第一層吃 [強度, X, Y, Z] 共 4 通道
        self.encoder = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=4, stride=2, padding=1, bias=False),  # (16, 64, 24, 32)
            nn.BatchNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),
            DSConv3dBlock(16, 32, stride=2),   # (32, 32, 12, 16)
            DSConv3dBlock(32, 64, stride=2),   # (64, 16,  6,  8)
            DSConv3dBlock(64, 128, stride=2),  # (128, 8,  3,  4)
        )
        # 保留粗略空間解析度 (4x2x2) 以維持方位角與高度定位力
        self.spatial_pool = nn.AdaptiveAvgPool3d((4, 2, 2))  # 128 * 16 = 2048

        self.head = nn.Sequential(
            nn.Linear(128 * 4 * 2 * 2 + 6, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.out_proj = nn.Linear(64, 4)

        # 關鍵初始化：讓第 0 輪預測框預設位於畫面中央且涵蓋 65% 面積，
        # 確保訓練初期預測框必與真值車身重疊，避免 Spatial Transformer 梯度消失。
        nn.init.zeros_(self.out_proj.weight)
        self.out_proj.bias.data.copy_(torch.tensor([0.0, 0.0, 0.65, 0.65]))

    def forward(self, voxel: torch.Tensor, centroid_stats: torch.Tensor) -> torch.Tensor:
        bsz = voxel.size(0)
        coords = self.coord_grid.expand(bsz, -1, -1, -1, -1)
        # 僅在有回波的非空體素保留座標，避免大量空白區稀釋座標特徵
        mask = (voxel > 0).float()
        x_in = torch.cat([voxel, coords * mask], dim=1)  # (B, 4, NX, NY, NZ)

        feat = self.encoder(x_in)
        pooled = self.spatial_pool(feat).flatten(1)  # (B, 2048)
        h = self.head(torch.cat([pooled, centroid_stats], dim=1))
        raw = self.out_proj(h)

        tx = 0.85 * torch.tanh(raw[:, 0])
        ty = 0.85 * torch.tanh(raw[:, 1])
        sx = 0.08 + 0.87 * torch.sigmoid(raw[:, 2])
        sy = 0.08 + 0.87 * torch.sigmoid(raw[:, 3])
        return torch.stack([tx, ty, sx, sy], dim=1)  # (B, 4)


class ShapeBranch(nn.Module):
    """
    Part 2：車輛形狀判定網路 (What)
    使用具平移不變性的 3D 編碼器 + 全域池化，專注學習「置中標準車身輪廓 (128x128)」。
    同時引入質心的 [cx, cy] 作為透視條件，讓網路理解不同距離與視角下的車體透視變形。
    """

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=4, stride=2, padding=1, bias=False),  # (16, 64, 24, 32)
            nn.BatchNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),
            DSConv3dBlock(16, 32, stride=2),   # (32, 32, 12, 16)
            DSConv3dBlock(32, 64, stride=2),   # (64, 16,  6,  8)
            DSConv3dBlock(64, 128, stride=2),  # (128, 8,  3,  4)
        )

        # 128 (Max) + 128 (Avg) + 2 (質心橫向/前向透視條件) = 258
        self.fc = nn.Sequential(
            nn.Linear(256 + 2, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 256 * 4 * 4, bias=False),
            nn.BatchNorm1d(256 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        # 2D Decoder: (256, 4, 4) -> (1, 128, 128) 標準置中車輛遮罩 Logits
        self.decoder = nn.Sequential(
            UpConvBlock2D(256, 128),  # (128,   8,   8)
            UpConvBlock2D(128,  64),  # ( 64,  16,  16)
            UpConvBlock2D( 64,  32),  # ( 32,  32,  32)
            UpConvBlock2D( 32,  16),  # ( 16,  64,  64)
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),  # (1, 128, 128)
        )

    def forward(self, voxel: torch.Tensor, centroid_xy: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(voxel)
        f_max = feat.amax(dim=(2, 3, 4))  # (B, 128)
        f_avg = feat.mean(dim=(2, 3, 4))  # (B, 128)
        latent = torch.cat([f_max, f_avg, centroid_xy], dim=1)  # (B, 258)
        x = self.fc(latent).view(-1, 256, 4, 4)
        canonical_logits = self.decoder(x)  # (B, 1, 128, 128)
        return canonical_logits


class DifferentiableSpatialComposer(nn.Module):
    """
    可微分空間拼裝層（Spatial Transformer）：
    將 ShapeBranch 產生的置中標準形狀 (1, 128, 128)，依據 LocationBranch 預測的 [tx, ty, sx, sy]，
    透過可微分的 F.grid_sample 貼回 (1, 256, 512) 全畫布，使兩個子網路可由現有 BCEDiceLoss 端對端聯合訓練。
    """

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

        # 建立反向仿射矩陣 (Output Canvas -> Canonical Shape)
        # x_in = (x_out - tx) / sx,  y_in = (y_out - ty) / sy
        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy
        zeros = torch.zeros_like(tx)

        row1 = torch.stack([inv_sx, zeros, -tx * inv_sx], dim=1)  # (B, 3)
        row2 = torch.stack([zeros, inv_sy, -ty * inv_sy], dim=1)  # (B, 3)
        theta = torch.stack([row1, row2], dim=1)                  # (B, 2, 3)

        grid = F.affine_grid(
            theta,
            size=(bsz, 1, self.out_h, self.out_w),
            align_corners=False,
        )

        # 平移 Logits 使畫布外圍 padding=0 還原後對應 bg_logit (-6.0, Sigmoid 約 0.0025 趨近純黑背景)
        shifted = canonical_logits - self.bg_logit
        warped = F.grid_sample(
            shifted, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        full_logits = warped + self.bg_logit
        return full_logits


class Radar3Dto2DNet(nn.Module):
    """
    Model v3：解耦式「位置判定 + 形狀生成」端對端神經網路 (Decoupled Location & Shape Net)
    ------------------------------------------------------------------------
    輸入輸出規格與 model_v1.py / model_v2.py 完全相容，可直接接入現有 train.py 與 predict.py：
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

    def forward_decoupled(self, x: torch.Tensor):
        """
        進階介面：回傳完整拼裝 Logits、預測框參數 [tx, ty, sx, sy] 與置中標準形狀 (1, 128, 128)，
        方便未來單獨視覺化檢視「位置分支」與「形狀分支」各自的學習成果。
        """
        stats = self.centroid_extractor(x)          # (B, 6)
        bbox_params = self.location_net(x, stats)   # (B, 4): [tx, ty, sx, sy]
        canonical_logits = self.shape_net(x, stats[:, :2])  # (B, 1, 128, 128)
        full_logits = self.composer(canonical_logits, bbox_params)  # (B, 1, 256, 512)
        return full_logits, bbox_params, canonical_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full_logits, _, _ = self.forward_decoupled(x)
        return full_logits


if __name__ == "__main__":
    # 快速自我檢查：驗證維度、參數量與雙分支梯度回傳
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Radar3Dto2DNet(dropout=0.2).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    loc_params = sum(p.numel() for p in model.location_net.parameters())
    shp_params = sum(p.numel() for p in model.shape_net.parameters())

    dummy_voxel = torch.zeros(2, 1, 128, 48, 64, device=device)
    # 模擬一小團車輛點雲
    dummy_voxel[:, :, 50:70, 15:25, 25:40] = 0.8

    logits, bbox, shape_logits = model.forward_decoupled(dummy_voxel)
    dummy_target = torch.zeros_like(logits)
    dummy_target[:, :, 100:180, 180:320] = 1.0

    loss = F.binary_cross_entropy_with_logits(logits, dummy_target)
    loss.backward()

    loc_grad = model.location_net.out_proj.weight.grad.abs().sum().item()
    shp_grad = model.shape_net.decoder[-1].weight.grad.abs().sum().item()

    print("=" * 68)
    print("Model v3 (Decoupled Location + Shape with Spatial Transformer) 檢查通過")
    print(f"  總參數量       : {total_params:,} ({total_params * 4 / 1024**2:.2f} MB)")
    print(f"    - LocationNet: {loc_params:,}")
    print(f"    - ShapeNet   : {shp_params:,}")
    print(f"  輸入張量形狀   : {tuple(dummy_voxel.shape)}")
    print(f"  標準形狀輸出   : {tuple(shape_logits.shape)}")
    print(f"  預測框參數     : {bbox[0].detach().cpu().numpy().round(3)}  ([tx, ty, sx, sy])")
    print(f"  最終畫布輸出   : {tuple(logits.shape)}")
    print(f"  梯度回傳確認   : LocationNet grad={loc_grad:.6f} | ShapeNet grad={shp_grad:.6f}")
    print("=" * 68)
