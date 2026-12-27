"""
專案環境與全模組完整性驗證腳本 (verify_env.py)
檢查項目：
  1. Python 版本與虛擬環境 (.venv)
  2. .env 設定與資料夾路徑（含常見拼字提醒）
  3. 核心訓練/推論套件與後處理/分析套件版本檢查
  4. PyTorch GPU / CUDA 與 3D 卷積運算測試
  5. 專案內所有 .py 腳本語法檢查
  6. 全系列模型 (v1 ~ v6 共 9 種架構) 前向推論與損失函數冒煙測試（免聯網）
  7. 實際 .mat 點雲讀取、3D 體素化與 .png 遮罩配對測試
"""

import os
import sys
import time
import py_compile
import importlib
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent


def status_tag(level: str) -> str:
    return {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[level]


def check_package(import_name: str, pip_name: str = None, required: bool = True):
    """嘗試匯入套件並回傳 (ok, version_str)。"""
    label = pip_name or import_name
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", None) or getattr(mod, "VERSION", "installed")
        return True, str(ver), label
    except Exception as e:
        return False, str(e), label


def main() -> int:
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")
    failures = []
    warnings = []

    print("=" * 84)
    print(" 3D 毫米波雷達點雲分割專案 — 完整環境與全檔案可執行性驗證")
    print("=" * 84)

    # ------------------------------------------------------------------------
    # 1. Python 與虛擬環境檢查
    # ------------------------------------------------------------------------
    print("\n[1/7] Python 與虛擬環境")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    in_venv = (sys.prefix != sys.base_prefix) or (".venv" in sys.executable.lower())
    print(f"  {status_tag('OK')} Python 版本 : {py_ver}")
    print(f"  {status_tag('OK' if in_venv else 'WARN')} 執行檔路徑  : {sys.executable}")
    if not in_venv:
        warnings.append("目前未使用 .venv 虛擬環境，建議先執行 .venv\\Scripts\\Activate.ps1")

    # ------------------------------------------------------------------------
    # 2. .env 與資料夾路徑檢查
    # ------------------------------------------------------------------------
    print("\n[2/7] .env 設定與專案目錄檢查")
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        print(f"  {status_tag('OK')} 找到 .env   : {env_file}")
    else:
        print(f"  {status_tag('WARN')} 未找到 .env（將使用預設 data/ 與 checkpoints/ 路徑）")

    # 檢查常見 .env 變數拼字/命名差異
    if os.getenv("BATCH_SIZW") is not None and os.getenv("BATCH_SIZE") is None:
        msg = ".env 中偵測到拼字錯誤 'BATCH_SIZW'，建議改為 'BATCH_SIZE'"
        print(f"  {status_tag('WARN')} {msg}")
        warnings.append(msg)
    if os.getenv("CHECKPOINT_DIR") is not None and os.getenv("MODEL_SAVE_DIR") is None:
        msg = ".env 設定了 'CHECKPOINT_DIR'，但 train.py 預設讀取的是 'MODEL_SAVE_DIR'"
        print(f"  {status_tag('WARN')} {msg}")
        warnings.append(msg)

    raw_pc = os.getenv("MATLAB_PC_DIR") or os.getenv("MATLAB_DATA_DIR")
    raw_img = os.getenv("SCENE_IMG_DIR") or os.getenv("IMAGE_DIR")
    raw_ckpt = os.getenv("MODEL_SAVE_DIR") or os.getenv("CHECKPOINT_DIR")

    pc_dir = (PROJECT_ROOT / raw_pc).resolve() if raw_pc and not Path(raw_pc).is_absolute() else Path(raw_pc or (PROJECT_ROOT / "data" / "point_clouds"))
    img_dir = (PROJECT_ROOT / raw_img).resolve() if raw_img and not Path(raw_img).is_absolute() else Path(raw_img or (PROJECT_ROOT / "data" / "images"))
    ckpt_dir = (PROJECT_ROOT / raw_ckpt).resolve() if raw_ckpt and not Path(raw_ckpt).is_absolute() else Path(raw_ckpt or (PROJECT_ROOT / "checkpoints"))

    for label, path_obj, must_exist in [
        ("點雲資料夾 (MATLAB_PC_DIR)", pc_dir, True),
        ("遮罩資料夾 (SCENE_IMG_DIR)", img_dir, True),
        ("權重資料夾 (MODEL_SAVE_DIR)", ckpt_dir, False),
    ]:
        exists = path_obj.exists()
        tag = "OK" if exists else "WARN"
        print(f"  {status_tag(tag)} {label:<28}: {path_obj} ({'存在' if exists else '不存在'})")
        if not exists and must_exist:
            warnings.append(f"{label} 不存在：{path_obj}")

    # ------------------------------------------------------------------------
    # 3. 套件相依檢查
    # ------------------------------------------------------------------------
    print("\n[3/7] 套件相依性檢查")
    core_pkgs = [
        ("numpy", "numpy", "核心數值運算"),
        ("scipy", "scipy", ".mat v7 讀取"),
        ("h5py", "h5py", ".mat v7.3 (HDF5) 讀取"),
        ("PIL", "pillow", "遮罩讀寫與 make_gif.py"),
        ("matplotlib", "matplotlib", "曲線與對照圖繪製"),
        ("dotenv", "python-dotenv", ".env 載入"),
        ("torch", "torch", "深度學習核心"),
        ("timm", "timm", "model_v5 (v5_2d ViT-Tiny)"),
        ("transformers", "transformers", "model_v6 (SegFormer MiT-B0)"),
    ]
    extra_pkgs = [
        ("pandas", "pandas", "data_process.py & benchmark 分析"),
        ("cv2", "opencv-python", "data_process.py & 形狀指標計算"),
        ("seaborn", "seaborn", "radar_benchmark_analyzer.py 繪圖"),
        ("openpyxl", "openpyxl", "radar_benchmark_analyzer.py Excel 輸出"),
        ("open3d", "open3d", "3D 點雲檢視"),
    ]

    print("  --- 核心訓練／推論必要套件 ---")
    missing_core = []
    for imp, pip_n, desc in core_pkgs:
        ok, ver, _ = check_package(imp, pip_n, required=True)
        if ok:
            print(f"  {status_tag('OK')} {pip_n:<16} {ver:<16} | {desc}")
        else:
            print(f"  {status_tag('FAIL')} {pip_n:<16} {'未安裝':<16} | {desc} ({ver})")
            missing_core.append(pip_n)
            failures.append(f"缺少核心套件: {pip_n}")

    print("  --- 後處理／視覺化／基準分析套件 ---")
    missing_extra = []
    for imp, pip_n, desc in extra_pkgs:
        ok, ver, _ = check_package(imp, pip_n, required=False)
        if ok:
            print(f"  {status_tag('OK')} {pip_n:<16} {ver:<16} | {desc}")
        else:
            print(f"  {status_tag('WARN')} {pip_n:<16} {'未安裝':<16} | {desc}")
            missing_extra.append(pip_n)
            warnings.append(f"缺少分析/輔助套件: {pip_n}（執行 {desc} 時需要）")

    # ------------------------------------------------------------------------
    # 4. PyTorch GPU / CUDA 與 3D 運算檢查
    # ------------------------------------------------------------------------
    print("\n[4/7] GPU / CUDA 與 3D 張量運算測試")
    device = None
    if "torch" not in missing_core:
        import torch
        cuda_ok = torch.cuda.is_available()
        device = torch.device("cuda" if cuda_ok else "cpu")
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"  {status_tag('OK')} CUDA 可用   : True (CUDA {torch.version.cuda})")
            print(f"  {status_tag('OK')} GPU 型號    : {gpu_name} ({vram_gb:.1f} GB VRAM)")
        else:
            print(f"  {status_tag('WARN')} CUDA 可用   : False（將退回 CPU 執行，訓練速度會大幅下降）")
            warnings.append("CUDA 不可用，目前僅能以 CPU 執行")

        try:
            x = torch.randn((1, 1, 128, 48, 64), device=device)
            conv = torch.nn.Conv3d(1, 4, kernel_size=3, stride=2, padding=1).to(device)
            with torch.no_grad():
                y = conv(x)
            print(f"  {status_tag('OK')} 3D Conv 測試: {tuple(x.shape)} -> {tuple(y.shape)} on {device}")
        except Exception as e:
            print(f"  {status_tag('FAIL')} 3D Conv 測試失敗: {e}")
            failures.append(f"3D 張量運算失敗: {e}")
    else:
        print(f"  {status_tag('FAIL')} 跳過（torch 未安裝）")

    # ------------------------------------------------------------------------
    # 5. 全專案 Python 檔案語法檢查
    # ------------------------------------------------------------------------
    print("\n[5/7] 專案 Python 腳本語法檢查")
    py_targets = [
        "model_v1.py",
        "model_v2.py",
        "model_v3.py",
        "model_v3_1.py",
        "model_v3_11.py",
        "model_v4.py",
        "model_v5.py",
        "model_v6.py",
        "train.py",
        "predict.py",
        "make_gif.py",
        "data_process.py",
        "analysis/precessing/radar_benchmark_analyzer.py",
    ]
    for rel in py_targets:
        fpath = PROJECT_ROOT / rel
        if not fpath.exists():
            print(f"  {status_tag('WARN')} 找不到檔案  : {rel}")
            warnings.append(f"找不到預期腳本: {rel}")
            continue
        try:
            py_compile.compile(str(fpath), doraise=True)
            print(f"  {status_tag('OK')} 語法通過    : {rel}")
        except py_compile.PyCompileError as e:
            print(f"  {status_tag('FAIL')} 語法錯誤    : {rel} -> {e}")
            failures.append(f"腳本語法錯誤: {rel}")

    # ------------------------------------------------------------------------
    # 6. 全系列模型 (v1 ~ v6) 前向推論與 Loss 冒煙測試
    # ------------------------------------------------------------------------
    print("\n[6/7] 模型前向推論與損失函數測試 (輸入 1x1x128x48x64 -> 輸出 1x1x256x512)")
    if device is not None and not missing_core:
        import torch
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        try:
            from model_v1 import DEFAULT_CONFIG, Radar3Dto2DNet as NetV1, BCEDiceLoss, count_parameters
            from model_v2 import Radar3Dto2DNet as NetV2
            from model_v3 import Radar3Dto2DNet as NetV3
            from model_v3_1 import Radar3Dto2DNet as NetV31
            from model_v3_11 import Radar3Dto2DNet as NetV311
            from model_v4 import Radar3Dto2DNet as NetV4
            from model_v5 import RadarViT2CNNNet as NetV5
            from model_v6 import RadarSegFormerNet as NetV6, WeightedBCEDiceLoss

            dummy_in = torch.zeros((1, 1, 128, 48, 64), device=device)
            dummy_in[:, :, 52:76, 18:30, 26:38] = 0.85
            dummy_gt = torch.zeros((1, 1, 256, 512), device=device)
            dummy_gt[:, :, 110:170, 200:310] = 1.0

            model_builders = [
                ("v1",    lambda: NetV1(latent_dim=2048, dropout=0.3)),
                ("v2",    lambda: NetV2(dropout=0.2)),
                ("v3",    lambda: NetV3(dropout=0.2)),
                ("v3_1",  lambda: NetV31(dropout=0.2)),
                ("v3_11", lambda: NetV311(dropout=0.2)),
                ("v4",    lambda: NetV4(dropout=0.2)),
                ("v5_2d", lambda: NetV5(encoder_type="2d_proj_vit", pretrained=False, freeze_blocks=4, dropout=0.15)),
                ("v5_3d", lambda: NetV5(encoder_type="3d_vit", dropout=0.2)),
                ("v6",    lambda: NetV6(
                    pretrained=False, freeze_stages=1, dropout=0.15,
                    voxel_shape=DEFAULT_CONFIG["voxel_shape"],
                    x_range=DEFAULT_CONFIG["x_range"],
                    y_range=DEFAULT_CONFIG["y_range"],
                    z_range=DEFAULT_CONFIG["z_range"],
                )),
            ]

            for ver_name, builder in model_builders:
                t0 = time.time()
                try:
                    m = builder().to(device).eval()
                    total_p, _, mb = count_parameters(m)
                    with torch.no_grad():
                        out = m(dummy_in)
                    if tuple(out.shape) != (1, 1, 256, 512) or not torch.isfinite(out).all():
                        raise ValueError(f"輸出異常: shape={tuple(out.shape)}, finite={bool(torch.isfinite(out).all())}")
                    ms = (time.time() - t0) * 1000.0
                    print(f"  {status_tag('OK')} model {ver_name:<6} | 輸出 {tuple(out.shape)} | 參數 {total_p:>10,} ({mb:5.1f} MB) | {ms:6.1f} ms")
                    del m, out
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    print(f"  {status_tag('FAIL')} model {ver_name:<6} 測試失敗: {e}")
                    failures.append(f"模型 {ver_name} 前向測試失敗: {e}")

            # 損失函數測試
            dummy_logits = torch.randn((1, 1, 256, 512), device=device)
            l1, _, _ = BCEDiceLoss().to(device)(dummy_logits, dummy_gt)
            l2, _, _ = WeightedBCEDiceLoss(pos_weight=4.0).to(device)(dummy_logits, dummy_gt)
            print(f"  {status_tag('OK')} Loss 測試   : BCEDiceLoss={l1.item():.4f} | WeightedBCEDiceLoss={l2.item():.4f}")
        except Exception as e:
            print(f"  {status_tag('FAIL')} 模型匯入或測試過程失敗: {e}")
            failures.append(f"模型匯入/測試失敗: {e}")
    else:
        print(f"  {status_tag('FAIL')} 跳過（核心套件未齊全）")

    # ------------------------------------------------------------------------
    # 7. .mat 讀取、3D 體素化與遮罩配對實測
    # ------------------------------------------------------------------------
    print("\n[7/7] 實際 .mat 點雲讀取、體素化與遮罩配對測試")
    if not missing_core and pc_dir.exists():
        try:
            from model_v1 import DEFAULT_CONFIG, load_mat_file, find_matching_mask, voxelize_points
            mat_files = sorted(pc_dir.rglob("*.mat"))
            if not mat_files:
                msg = f"{pc_dir} 下找不到任何 .mat 檔案"
                print(f"  {status_tag('WARN')} {msg}")
                warnings.append(msg)
            else:
                sample_mat = mat_files[0]
                points, meta = load_mat_file(sample_mat)
                voxel = voxelize_points(points, DEFAULT_CONFIG, augment=False)
                print(f"  {status_tag('OK')} 讀取 .mat   : {sample_mat.relative_to(PROJECT_ROOT) if sample_mat.is_relative_to(PROJECT_ROOT) else sample_mat.name}")
                print(f"  {status_tag('OK')} 點雲與體素  : {len(points)} 點 -> 體素形狀 {voxel.shape} (非零體素 {(voxel > 0).sum()})")
                if img_dir.exists():
                    mask_path, car_tag = find_matching_mask(sample_mat, img_dir, meta)
                    if mask_path is not None:
                        print(f"  {status_tag('OK')} 遮罩配對    : {car_tag} -> {mask_path.name}")
                    else:
                        msg = f"範例點雲 {sample_mat.name} 在 {img_dir} 中找不到對應遮罩"
                        print(f"  {status_tag('WARN')} {msg}")
                        warnings.append(msg)
        except Exception as e:
            print(f"  {status_tag('FAIL')} .mat 讀取/配對測試失敗: {e}")
            failures.append(f".mat 測試失敗: {e}")
    else:
        print(f"  {status_tag('WARN')} 跳過（點雲資料夾不存在或缺少核心套件）")

    # ------------------------------------------------------------------------
    # 總結報告
    # ------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print(f" 驗證總結：核心失敗 {len(failures)} 項 | 提醒/警告 {len(warnings)} 項")
    print("=" * 84)
    if failures:
        print(" [核心失敗項目]")
        for f in failures:
            print(f"   - {f}")
    if warnings:
        print(" [提醒／警告項目]")
        for w in warnings:
            print(f"   - {w}")
    if missing_core or missing_extra:
        pkgs_to_install = " ".join(missing_core + missing_extra)
        print(f"\n 建議補裝指令：pip install {pkgs_to_install}")

    if not failures:
        print("\n 結論：核心訓練／推論環境已就緒，可正確執行所有核心模型與腳本！")
        return 0
    print("\n 結論：偵測到核心失敗項目，請先修正後再執行訓練或推論。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
