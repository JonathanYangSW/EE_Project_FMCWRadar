import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelCentroidExtractor(nn.Module):
    """
    無參數物理特徵層：從 3D 體素強度計算能量加權 3D 質心與空間展幅。
    輸入: (B, 1, NX, NY, NZ)
    輸出: (B, 6) -> [cx, cy, cz, sx, sy, sz]，座標正規化至 [-1, 1]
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
        return torch.cat([cx, cy, cz, sx, sy, sz], dim=1)


class DSConv3dDownResBlock(nn.Module):
    """
    輕量 3D 深度可分離下採樣 + 殘差精修區塊：
    1) Stride=2 Depthwise + Pointwise 卷積壓縮空間並倍增通道
    2) Stride=1 殘差深度可分離卷積強化局部散射群聚合
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(in_ch, in_ch, kernel_size=3, stride=2, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm3d(in_ch),
            nn.GELU(),
            nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=out_ch, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(out_ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x)
        return self.act(h + self.refine(h))


class SparseCoordStem3D(nn.Module):
    """
    3D 稀疏座標 CNN 編碼幹道：
    僅在有雷達回波的非空體素保留 3D 座標（Masked CoordConv3D），
    經 4 階 2 倍下採樣（共 16x 壓縮）：(B, 1, 128, 48, 64) -> (B, embed_dim, 8, 3, 4)
    """

    def __init__(self, voxel_shape=(128, 48, 64), embed_dim: int = 256):
        super().__init__()
        nx, ny, nz = voxel_shape
        assert nx % 16 == 0 and ny % 16 == 0 and nz % 16 == 0, (
            f"voxel_shape 各軸必須為 16 的倍數，目前為 {voxel_shape}"
        )

        gx = torch.linspace(-1.0, 1.0, nx).view(1, 1, nx, 1, 1).expand(1, 1, nx, ny, nz)
        gy = torch.linspace(-1.0, 1.0, ny).view(1, 1, 1, ny, 1).expand(1, 1, nx, ny, nz)
        gz = torch.linspace(-1.0, 1.0, nz).view(1, 1, 1, 1, nz).expand(1, 1, nx, ny, nz)
        self.register_buffer("coord_grid", torch.cat([gx, gy, gz], dim=1))  # (1, 3, NX, NY, NZ)

        self.stem = nn.Sequential(
            nn.Conv3d(4, 32, kernel_size=4, stride=2, padding=1, bias=False),  # /2: (32, 64, 24, 32)
            nn.BatchNorm3d(32),
            nn.GELU(),
            DSConv3dDownResBlock(32, 64),         # /4 : (64,  32, 12, 16)
            DSConv3dDownResBlock(64, 128),        # /8 : (128, 16,  6,  8)
            DSConv3dDownResBlock(128, embed_dim), # /16: (256,  8,  3,  4)
        )

    def forward(self, voxel: torch.Tensor) -> torch.Tensor:
        bsz = voxel.size(0)
        coords = self.coord_grid.expand(bsz, -1, -1, -1, -1)
        mask = (voxel > 0).float()
        x_in = torch.cat([voxel, coords * mask], dim=1)  # (B, 4, NX, NY, NZ)
        return self.stem(x_in)


class PreLNTransformerEncoderBlock(nn.Module):
    """
    Pre-LN Transformer Encoder 區塊：
    小資料集訓練更穩定、梯度不易發散，專責建立 3D 稀疏散射點之間的全局關聯。
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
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


class PreLNTransformerDecoderBlock(nn.Module):
    """
    Pre-LN 跨維度 Transformer Decoder 區塊：
    1) 2D 查詢間 Self-Attention：維持相鄰車身區域的連貫性
    2) 2D-to-3D Cross-Attention：由 2D 相機視角查詢 3D 雷達記憶特徵
    3) Feed-Forward Network
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.2):
        super().__init__()
        self.norm_self = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.drop_self = nn.Dropout(dropout)

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.drop_cross = nn.Dropout(dropout)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, return_attn: bool = False):
        # 1. 2D 空間查詢自注意力
        q_self = self.norm_self(tgt)
        self_out, _ = self.self_attn(q_self, q_self, q_self, need_weights=False)
        tgt = tgt + self.drop_self(self_out)

        # 2. 2D Query 查詢 3D Radar Memory 的交叉注意力
        q = self.norm_q(tgt)
        kv = self.norm_kv(memory)
        cross_out, attn_weights = self.cross_attn(
            q, kv, kv, need_weights=return_attn, average_attn_weights=True
        )
        tgt = tgt + self.drop_cross(cross_out)

        # 3. FFN
        tgt = tgt + self.mlp(self.norm_ffn(tgt))
        return tgt, attn_weights


class UpResBlock2D(nn.Module):
    """
    2D 雙線性上採樣 + 殘差卷積區塊：
    避免反卷積棋盤格偽影，並透過跳躍連接平滑還原車輛邊界。
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.act(self.conv(x_up) + self.skip(x_up))


class Radar3Dto2DNet(nn.Module):
    """
    Model v4：Hybrid 3D CNN + Transformer (3D Bottleneck ViT + 2D Spatial Query Cross-Attention)
    --------------------------------------------------------------------------------------------
    輸入輸出介面與 model_v1 ~ model_v3.1 完全相容，可直接接入現有 train.py 與 predict.py：
      Input : (B, 1, 128, 48, 64) 3D 雷達體素張量
      Output: (B, 1, 256, 512)    2D 車輛遮罩 Logits
    """

    def __init__(
        self,
        dropout: float = 0.2,
        voxel_shape=(128, 48, 64),
        out_size=(256, 512),
        embed_dim: int = 256,
        num_heads: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        mlp_ratio: float = 2.0,
        query_grid=(8, 16),
        **kwargs,
    ):
        super().__init__()
        self.voxel_shape = voxel_shape
        self.out_size = out_size
        self.embed_dim = embed_dim
        self.query_h, self.query_w = query_grid

        gx, gy, gz = voxel_shape[0] // 16, voxel_shape[1] // 16, voxel_shape[2] // 16

        # 1. 物理質心 + 3D 稀疏座標 CNN 幹道
        self.centroid_extractor = VoxelCentroidExtractor(voxel_shape=voxel_shape)
        self.centroid_proj = nn.Sequential(
            nn.Linear(6, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.stem_3d = SparseCoordStem3D(voxel_shape=voxel_shape, embed_dim=embed_dim)

        # 因子化 3D 位置編碼（低參數、保留 X/Y/Z 軸幾何結構）
        self.pos_3d_x = nn.Parameter(torch.zeros(1, embed_dim, gx, 1, 1))
        self.pos_3d_y = nn.Parameter(torch.zeros(1, embed_dim, 1, gy, 1))
        self.pos_3d_z = nn.Parameter(torch.zeros(1, embed_dim, 1, 1, gz))

        # 2. 3D 瓶頸 Transformer Encoder（對 96 個體素 Token + 1 個質心 Token 做全局自注意力）
        self.encoder_3d = nn.ModuleList(
            [
                PreLNTransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # 3. 跨維度 3D-to-2D Transformer Bridge（因子化 2D 視角查詢 + 交叉注意力）
        self.query_pos_h = nn.Parameter(torch.zeros(1, self.query_h, 1, embed_dim))
        self.query_pos_w = nn.Parameter(torch.zeros(1, 1, self.query_w, embed_dim))
        self.global_ctx_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.bridge_3d_to_2d = nn.ModuleList(
            [
                PreLNTransformerDecoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_decoder_layers)
            ]
        )
        self.bridge_norm = nn.LayerNorm(embed_dim)

        # 4. 2D 漸進殘差 CNN 解碼器：(256, 8, 16) -> (1, 256, 512)
        self.decoder_2d = nn.Sequential(
            UpResBlock2D(embed_dim, 128),  # (128,  16,  32)
            UpResBlock2D(128, 64),         # ( 64,  32,  64)
            UpResBlock2D(64, 32),          # ( 32,  64, 128)
            UpResBlock2D(32, 16),          # ( 16, 128, 256)
            UpResBlock2D(16, 16),          # ( 16, 256, 512)
        )
        self.out_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0),
        )

        self._init_positional_params()

    def _init_positional_params(self):
        for p in (
            self.pos_3d_x,
            self.pos_3d_y,
            self.pos_3d_z,
            self.query_pos_h,
            self.query_pos_w,
        ):
            nn.init.trunc_normal_(p, std=0.02)

    def forward_with_attention(self, x: torch.Tensor):
        """
        進階介面：回傳 (logits, last_cross_attn)
          logits          : (B, 1, 256, 512)
          last_cross_attn : (B, 128, 97)  -> 2D 空間查詢對 [質心 Token + 96 個 3D 體素] 的注意力權重
        """
        bsz = x.size(0)

        # Step 1: 3D 物理質心與稀疏 CNN 特徵提取
        stats = self.centroid_extractor(x)                           # (B, 6)
        centroid_tok = self.centroid_proj(stats).unsqueeze(1)        # (B, 1, D)

        feat_3d = self.stem_3d(x)                                    # (B, D, 8, 3, 4)
        pos_3d = self.pos_3d_x + self.pos_3d_y + self.pos_3d_z       # (1, D, 8, 3, 4)
        tokens_3d = (feat_3d + pos_3d).flatten(2).transpose(1, 2)    # (B, 96, D)

        # Step 2: 3D 瓶頸 Transformer 全局特徵互動
        memory = torch.cat([centroid_tok, tokens_3d], dim=1)         # (B, 97, D)
        for blk in self.encoder_3d:
            memory = blk(memory)
        memory = self.encoder_norm(memory)

        # Step 3: 2D 視角查詢透過 Cross-Attention 轉換至 2D 相機平面
        q_pos_2d = (self.query_pos_h + self.query_pos_w).reshape(1, self.query_h * self.query_w, self.embed_dim)
        global_ctx = self.global_ctx_proj(
            torch.cat([memory[:, 0], memory[:, 1:].mean(dim=1)], dim=-1)
        ).unsqueeze(1)                                               # (B, 1, D)
        tgt = q_pos_2d.expand(bsz, -1, -1) + global_ctx              # (B, 128, D)

        last_attn = None
        for idx, blk in enumerate(self.bridge_3d_to_2d):
            need_w = idx == len(self.bridge_3d_to_2d) - 1
            tgt, attn_w = blk(tgt, memory, return_attn=need_w)
            if need_w:
                last_attn = attn_w
        tgt = self.bridge_norm(tgt)

        # Step 4: 重排為 2D 特徵圖並漸進解碼輸出遮罩
        feat_2d = tgt.transpose(1, 2).reshape(bsz, self.embed_dim, self.query_h, self.query_w)  # (B, D, 8, 16)
        dec = self.decoder_2d(feat_2d)                               # (B, 16, 256, 512)
        logits = self.out_head(dec)                                  # (B, 1, 256, 512)

        if logits.shape[-2:] != self.out_size:
            logits = F.interpolate(logits, size=self.out_size, mode="bilinear", align_corners=False)

        return logits, last_attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x)
        return logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Radar3Dto2DNet(dropout=0.2).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    stem_params = sum(p.numel() for p in model.stem_3d.parameters())
    enc_params = sum(p.numel() for p in model.encoder_3d.parameters())
    bridge_params = sum(p.numel() for p in model.bridge_3d_to_2d.parameters())
    dec_params = sum(p.numel() for p in model.decoder_2d.parameters()) + sum(
        p.numel() for p in model.out_head.parameters()
    )

    dummy_voxel = torch.zeros(2, 1, 128, 48, 64, device=device)
    dummy_voxel[:, :, 50:70, 15:25, 25:40] = 0.8

    logits, cross_attn = model.forward_with_attention(dummy_voxel)
    dummy_target = torch.zeros_like(logits)
    dummy_target[:, :, 100:180, 180:320] = 1.0

    loss = F.binary_cross_entropy_with_logits(logits, dummy_target)
    loss.backward()

    stem_grad = model.stem_3d.stem[0].weight.grad.abs().sum().item()
    enc_grad = model.encoder_3d[0].mlp[0].weight.grad.abs().sum().item()
    bridge_grad = model.bridge_3d_to_2d[0].cross_attn.out_proj.weight.grad.abs().sum().item()
    dec_grad = model.out_head[-1].weight.grad.abs().sum().item()

    print("=" * 72)
    print("Model v4 (Hybrid 3D CNN + Bottleneck Transformer + 2D Cross-Attn) 檢查通過")
    print(f"  總參數量          : {total_params:,} ({total_params * 4 / 1024**2:.2f} MB)")
    print(f"    - 3D CNN Stem   : {stem_params:,}")
    print(f"    - 3D Encoder    : {enc_params:,}")
    print(f"    - 3D->2D Bridge : {bridge_params:,}")
    print(f"    - 2D Decoder    : {dec_params:,}")
    print(f"  輸入張量形狀      : {tuple(dummy_voxel.shape)}")
    print(f"  最終畫布輸出      : {tuple(logits.shape)}")
    print(f"  Cross-Attn 形狀   : {tuple(cross_attn.shape)}  (B, 128_2D_Queries, 97_3D_Tokens)")
    print(f"  四模組梯度確認    : Stem={stem_grad:.4f} | Enc={enc_grad:.4f} | Bridge={bridge_grad:.4f} | Dec={dec_grad:.4f}")
    print("=" * 72)