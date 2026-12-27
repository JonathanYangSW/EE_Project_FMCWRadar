import re
import argparse
from pathlib import Path
from collections import defaultdict
from PIL import Image

# Pillow 跨版本插值常數相容
RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def extract_car_tag(path: Path) -> str:
    """從檔名擷取車號標籤 (如 car01)；若檔名不含 carXX，則以資料夾名稱作為群組名。"""
    match = re.search(r"(car\d+)", path.stem, re.IGNORECASE)
    return match.group(1).lower() if match else path.parent.name


def extract_frame_key(path: Path) -> tuple:
    """擷取影格數字做自然排序 (確保 car01-2 排在 car01-10 之前)。"""
    stem_no_car = re.sub(r"car\d+", "", path.stem, count=1, flags=re.IGNORECASE)
    nums = re.findall(r"\d+", stem_no_car)
    frame_num = int(nums[-1]) if nums else 0
    return (frame_num, path.name.lower())


def build_gif(image_paths: list[Path], out_path: Path, duration_ms: int, max_width: int | None):
    """將排序好的圖片清單合成為循環播放的 GIF。"""
    frames = []
    target_size = None

    for img_path in image_paths:
        with Image.open(img_path) as im:
            # 統一轉為 RGB，相容單通道黑白遮罩圖與帶透明度的 PNG
            frame = im.convert("RGB")

            if target_size is None:
                w, h = frame.size
                if max_width and w > max_width:
                    new_h = max(1, int(round(h * (max_width / w))))
                    target_size = (max_width, new_h)
                else:
                    target_size = (w, h)

            if frame.size != target_size:
                frame = frame.resize(target_size, resample=RESAMPLE_LANCZOS)

            frames.append(frame)

    if not frames:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,          # 0 代表無限循環播放
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[完成] {out_path.name} | 共 {len(frames)} 張 | 尺寸 {target_size[0]}x{target_size[1]} | 大小 {size_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="將資料夾中同一輛車的圖片合成為 GIF 動畫")
    parser.add_argument("--input", "-i", type=Path, default=None, help="圖片資料夾路徑")
    parser.add_argument("--output", "-o", type=Path, default=None, help="GIF 輸出資料夾 (預設為輸入資料夾下的 gifs/)")
    parser.add_argument("--car", type=str, default=None, help="只處理指定車號，例如 car01 (不填則自動將資料夾內每台車分別做成 GIF)")
    parser.add_argument("--filter", type=str, default="", help="檔名必須包含的關鍵字，例如 _compare 或 _pred")
    parser.add_argument("--duration", type=int, default=300, help="每張圖停留時間，單位毫秒 (預設 300ms ≈ 3.3 FPS)")
    parser.add_argument("--width", type=int, default=960, help="縮放寬度上限以控制檔案大小；設為 0 則維持原圖尺寸 (預設 960)")
    args = parser.parse_args()

    # 若未透過命令列指定資料夾，改為互動輸入（可直接拖曳資料夾進終端機）
    input_dir = args.input
    if input_dir is None:
        user_str = input("請輸入圖片資料夾路徑 (可直接拖曳資料夾進來): ").strip().strip('"')
        input_dir = Path(user_str)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"找不到資料夾：{input_dir}")

    output_dir = args.output if args.output else (input_dir / "gifs")
    max_width = args.width if args.width and args.width > 0 else None

    # 收集圖片並依車號分組
    groups = defaultdict(list)
    for p in input_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if args.filter and args.filter.lower() not in p.name.lower():
            continue
        car_tag = extract_car_tag(p)
        if args.car and car_tag != args.car.lower():
            continue
        groups[car_tag].append(p)

    if not groups:
        print("找不到符合條件的圖片，請檢查路徑、--car 或 --filter 設定。")
        return

    print(f"共偵測到 {len(groups)} 組車輛圖片，輸出路徑：{output_dir}\n")
    for car_tag in sorted(groups.keys()):
        sorted_imgs = sorted(groups[car_tag], key=extract_frame_key)
        suffix = f"_{args.filter.strip('_')}" if args.filter else ""
        gif_path = output_dir / f"{car_tag}{suffix}.gif"
        build_gif(sorted_imgs, gif_path, duration_ms=args.duration, max_width=max_width)


if __name__ == "__main__":
    main()