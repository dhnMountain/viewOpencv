"""生成工业场景 YOLO 合成数据集与示例样本图。

产出：
  data/yolo_dataset/detect/   检测数据集（0=scratch 划痕，1=workpiece 工件）
  data/yolo_dataset/cls/      分类数据集（front 正面 / back 反面）
  frontend/public/samples/    示例方案用图：
      ex-scratch-scene.png        表面划痕（金属板 + 3 条划痕）
      ex-workpiece-scene.png      传送带上 4 个工件
      ex-frontback-scene.png      正面（供分类示例）
      ex-frontback-back.png       反面（可替换数据源验证 NG）
      ex-indmatch-scene.png / ex-indmatch-mark.png  工业定位标记匹配

用法：python tools/gen_industrial_dataset.py
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "yolo_dataset"
SAMPLES = ROOT / "frontend" / "public" / "samples"


# ----------------------------------------------------------------------------
# 基础纹理 / 零件
# ----------------------------------------------------------------------------
def brushed_metal(rng: np.random.Generator, w=640, h=480) -> Image.Image:
    """拉丝金属板：横向拉丝纹理 + 光照起伏。"""
    arr = np.full((h, w), 150.0, np.float32)
    n = rng.normal(0, 1, (h, w)).astype(np.float32)
    k = np.ones(31, np.float32) / 31
    for r in range(h):
        n[r] = np.convolve(n[r], k, mode="same")
    arr += n * 42
    arr += rng.normal(0, 5, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    arr += 14 * np.sin(xx / w * math.pi + rng.uniform(0, 6))
    arr += 7 * np.sin(yy / h * math.pi + rng.uniform(0, 6))
    tint = np.array([0.97, 1.0, 1.03], np.float32)
    rgb = np.clip(arr[..., None] * tint, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def draw_scratch(img: Image.Image, rng: np.random.Generator):
    """在金属板上画一条可见划痕，返回 (bbox, polygon)。polygon 为沿划痕轮廓的多边形。"""
    w, h = img.size
    x0 = y0 = x1 = y1 = 0.0
    for _ in range(30):
        length = rng.uniform(70, 190)
        ang = rng.uniform(0, math.pi * 2)
        cx = rng.uniform(w * 0.2, w * 0.8)
        cy = rng.uniform(h * 0.2, h * 0.8)
        dx, dy = math.cos(ang) * length / 2, math.sin(ang) * length / 2
        x0, y0, x1, y1 = cx - dx, cy - dy, cx + dx, cy + dy
        if 12 <= x0 <= w - 12 and 12 <= y0 <= h - 12 and 12 <= x1 <= w - 12 and 12 <= y1 <= h - 12:
            break
    pts = []
    n = 9
    for i in range(n + 1):
        t = i / n
        px = x0 + (x1 - x0) * t
        py = y0 + (y1 - y0) * t
        if 0 < i < n:
            px += float(rng.normal(0, 1.4))
            py += float(rng.normal(0, 1.4))
        pts.append((px, py))
    width = rng.uniform(3.5, 6.0)
    bright = rng.random() < 0.65
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    if bright:
        c_out, c_in = (250, 250, 255, 80), (252, 252, 255, 238)
    else:
        c_out, c_in = (18, 20, 24, 90), (22, 24, 28, 235)
    d.line(pts, fill=c_out, width=int(round(width + 4)), joint="curve")
    d.line(pts, fill=c_in, width=int(round(width)), joint="curve")
    overlay = overlay.filter(ImageFilter.GaussianBlur(0.6))
    img.paste(overlay, (0, 0), overlay)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = width + 4
    box = (max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad)),
           min(w, int(max(xs) + pad)), min(h, int(max(ys) + pad)))
    # 用中心线两侧偏移构造分割多边形（半宽稍大于线宽，保证覆盖）
    hw = width / 2 + 2.5
    left, right = [], []
    for i, (px, py) in enumerate(pts):
        if i == 0:
            dx, dy = pts[1][0] - px, pts[1][1] - py
        elif i == len(pts) - 1:
            dx, dy = px - pts[i - 1][0], py - pts[i - 1][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln
        left.append((min(max(px + nx * hw, 0.0), w - 1.0), min(max(py + ny * hw, 0.0), h - 1.0)))
        right.append((min(max(px - nx * hw, 0.0), w - 1.0), min(max(py - ny * hw, 0.0), h - 1.0)))
    polygon = left + right[::-1]
    return box, polygon


def add_scratch(img: Image.Image, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """在金属板上画一条可见划痕，返回其 bbox。"""
    box, _ = draw_scratch(img, rng)
    return box


def make_gear(rng: np.random.Generator, S: int = 132) -> Image.Image:
    """带齿工件（8 齿 + 中心孔 + 高光），随机旋转。"""
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = cy = S / 2
    R, tooth, hole = 40, 52, 14
    for k in range(8):
        a0 = k * math.pi / 4
        pts = [
            (cx + R * math.cos(a0 - 0.20), cy + R * math.sin(a0 - 0.20)),
            (cx + tooth * math.cos(a0 - 0.12), cy + tooth * math.sin(a0 - 0.12)),
            (cx + tooth * math.cos(a0 + 0.12), cy + tooth * math.sin(a0 + 0.12)),
            (cx + R * math.cos(a0 + 0.20), cy + R * math.sin(a0 + 0.20)),
        ]
        d.polygon(pts, fill=(178, 180, 185, 255))
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(170, 172, 178, 255))
    d.ellipse([cx - hole, cy - hole, cx + hole, cy + hole], fill=(26, 28, 32, 255))
    d.ellipse([cx - hole - 5, cy - hole - 5, cx + hole + 5, cy + hole + 5],
              outline=(225, 228, 232, 255), width=3)
    d.arc([cx - 34, cy - 34, cx + 34, cy + 34], 200, 330, fill=(238, 240, 245, 255), width=4)
    arr = np.array(im).astype(np.float32)
    yy, xx = np.mgrid[0:S, 0:S]
    shade = 0.82 + 0.32 * (1 - (xx + yy) / (2 * S))
    arr[..., :3] = np.clip(arr[..., :3] * shade[..., None], 0, 255)
    im = Image.fromarray(arr.astype(np.uint8), "RGBA")
    return im.rotate(rng.uniform(0, 360), expand=True, resample=Image.BICUBIC)


def conveyor_bg(rng: np.random.Generator, w=640, h=480) -> Image.Image:
    arr = np.full((h, w), 46.0, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    arr += rng.normal(0, 4, (h, w))
    arr += 5 * np.sin(yy * 0.32 + rng.uniform(0, 6))
    arr += 8 * (xx / w)
    rgb = np.stack([arr * 0.95, arr * 0.98, arr * 1.05], axis=2)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def alpha_bbox(im: Image.Image, ox: int, oy: int) -> tuple[int, int, int, int]:
    a = np.array(im)[:, :, 3]
    ys, xs = np.where(a > 40)
    return (ox + int(xs.min()), oy + int(ys.min()),
            ox + int(xs.max()) + 1, oy + int(ys.max()) + 1)


def overlap(a, b, pad=8) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or
                a[3] + pad <= b[1] or b[3] + pad <= a[1])


def place_workpieces(bg: Image.Image, rng: np.random.Generator, count: int):
    w, h = bg.size
    boxes = []
    for _ in range(count):
        for _try in range(60):
            g = make_gear(rng)
            gw, gh = g.size
            if gw > w - 16 or gh > h - 16:
                continue
            x = int(rng.integers(8, w - gw - 8))
            y = int(rng.integers(8, h - gh - 8))
            rect = (x, y, x + gw, y + gh)
            if all(not overlap(rect, b, 10) for b in boxes):
                bg.paste(g, (x, y), g)
                boxes.append(alpha_bbox(g, x, y))
                break
    return boxes


def make_part(kind: str, rng: np.random.Generator, size: int = 256) -> Image.Image:
    """正/反面工件：正面=大圆孔+三角 LOGO；反面=左右双孔+中间槽。"""
    arr = np.full((size, size), 42.0, np.float32)
    arr += rng.normal(0, 4, (size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    arr += 9 * (xx / size)
    rgb = np.stack([arr * 0.95, arr * 0.98, arr * 1.05], axis=2)
    bg = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")

    S = 190
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # 金属底板（圆角方板）
    d.rounded_rectangle([16, 16, S - 16, S - 16], radius=28,
                        fill=(172, 175, 182, 255), outline=(215, 218, 224, 255), width=3)
    c = S / 2
    if kind == "front":
        # 大圆孔
        d.ellipse([c - 38, c - 38, c + 38, c + 38], fill=(24, 26, 30, 255))
        d.ellipse([c - 45, c - 45, c + 45, c + 45], outline=(232, 234, 240, 255), width=3)
        # 右下角三角 LOGO（三圆点）
        for px, py in [(142, 146), (160, 156), (144, 170)]:
            d.ellipse([px - 8, py - 8, px + 8, py + 8], fill=(30, 32, 38, 255))
    else:
        # 左右双孔 + 中间槽
        d.ellipse([c - 66, c - 16, c - 34, c + 16], fill=(24, 26, 30, 255))
        d.ellipse([c + 34, c - 16, c + 66, c + 16], fill=(24, 26, 30, 255))
        d.rounded_rectangle([c - 30, c - 7, c + 30, c + 7], radius=7, fill=(24, 26, 30, 255))
        # 四角定位小孔
        for px, py in [(52, 52), (S - 52, 52), (52, S - 52), (S - 52, S - 52)]:
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(40, 42, 48, 255))

    a = np.array(im).astype(np.float32)
    yy, xx = np.mgrid[0:S, 0:S]
    shade = 0.82 + 0.30 * (1 - (xx + yy) / (2 * S))
    a[..., :3] = np.clip(a[..., :3] * shade[..., None] * rng.uniform(0.92, 1.08), 0, 255)
    im = Image.fromarray(a.astype(np.uint8), "RGBA")
    im = im.rotate(rng.uniform(-22, 22), expand=True, resample=Image.BICUBIC)
    px = int((size - im.width) / 2 + rng.integers(-8, 9))
    py = int((size - im.height) / 2 + rng.integers(-8, 9))
    bg.paste(im, (px, py), im)
    arr2 = np.array(bg).astype(np.float32) + rng.normal(0, 3, (size, size, 1))
    return Image.fromarray(np.clip(arr2, 0, 255).astype(np.uint8), "RGB")


# ----------------------------------------------------------------------------
# 数据集生成
# ----------------------------------------------------------------------------
def yolo_line(cls: int, box, w: int, h: int) -> str:
    x0, y0, x1, y1 = box
    cx = ((x0 + x1) / 2) / w
    cy = ((y0 + y1) / 2) / h
    bw = (x1 - x0) / w
    bh = (y1 - y0) / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def gen_detect_split(split: str, n_scratch: int, n_work: int, seed: int):
    img_dir = DATASET / "detect" / "images" / split
    lbl_dir = DATASET / "detect" / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    idx = 0
    for i in range(n_scratch):
        rng = np.random.default_rng(seed + i)
        im = brushed_metal(rng, w, h)
        n = 0 if rng.random() < 0.18 else int(rng.integers(1, 4))
        lines = []
        for _ in range(n):
            box = add_scratch(im, rng)
            lines.append(yolo_line(0, box, w, h))
        im.save(img_dir / f"{split}_s{idx:03d}.jpg", quality=92)
        (lbl_dir / f"{split}_s{idx:03d}.txt").write_text("\n".join(lines), encoding="utf-8")
        idx += 1
    idx = 0
    for i in range(n_work):
        rng = np.random.default_rng(seed + 1000 + i)
        im = conveyor_bg(rng, w, h)
        cnt = 0 if rng.random() < 0.1 else int(rng.integers(2, 5))
        boxes = place_workpieces(im, rng, cnt)
        lines = [yolo_line(1, b, w, h) for b in boxes]
        im.save(img_dir / f"{split}_w{idx:03d}.jpg", quality=92)
        (lbl_dir / f"{split}_w{idx:03d}.txt").write_text("\n".join(lines), encoding="utf-8")
        idx += 1


def gen_cls_split(split: str, per_class: int, seed: int):
    for kind in ("front", "back"):
        d = DATASET / "cls" / split / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            rng = np.random.default_rng(seed + (0 if kind == "front" else 500) + i)
            make_part(kind, rng).save(d / f"{split}_{kind}_{i:03d}.jpg", quality=92)


def gen_seg_split(split: str, count: int, seed: int):
    """划痕分割数据集：多边形标注（YOLO-seg 文本格式 0 x1 y1 x2 y2 ...）。"""
    img_dir = DATASET / "seg" / "images" / split
    lbl_dir = DATASET / "seg" / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    for i in range(count):
        rng = np.random.default_rng(seed + i)
        im = brushed_metal(rng, w, h)
        n = 0 if rng.random() < 0.12 else int(rng.integers(1, 4))
        lines = []
        for _ in range(n):
            _, poly = draw_scratch(im, rng)
            coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly)
            lines.append(f"0 {coords}")
        im.save(img_dir / f"{split}_seg{idx_pad(i)}.jpg", quality=92)
        (lbl_dir / f"{split}_seg{idx_pad(i)}.txt").write_text("\n".join(lines), encoding="utf-8")


def idx_pad(i: int) -> str:
    return f"{i:03d}"


def make_match_samples():
    S = 96
    patch = Image.new("RGB", (S, S), (24, 28, 36))
    d = ImageDraw.Draw(patch)
    d.ellipse([6, 6, S - 6, S - 6], outline=(230, 235, 245), width=6)
    d.ellipse([26, 26, S - 26, S - 26], outline=(90, 180, 255), width=5)
    d.line([S // 2, 14, S // 2, 40], fill=(240, 240, 245), width=4)
    d.line([S // 2, 56, S // 2, S - 14], fill=(240, 240, 245), width=4)
    d.line([14, S // 2, 40, S // 2], fill=(240, 240, 245), width=4)
    d.line([56, S // 2, S - 14, S // 2], fill=(240, 240, 245), width=4)
    d.rectangle([S // 2 - 6, S // 2 - 6, S // 2 + 6, S // 2 + 6], fill=(255, 120, 60))

    rng = np.random.default_rng(2024)
    w, h = 640, 480
    arr = np.full((h, w), 40.0, np.float32)
    arr += rng.normal(0, 3, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    arr += 8 * np.sin(xx / w * math.pi * 1.2) + 6 * np.sin(yy / h * math.pi)
    rgb = np.stack([arr * 0.92, arr * 0.98, arr * 1.08], axis=2)
    scene = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
    for pos in [(70, 60), (420, 110), (250, 300)]:
        scene.paste(patch, pos)
    scene.save(SAMPLES / "ex-indmatch-scene.png")
    patch.save(SAMPLES / "ex-indmatch-mark.png")


def main():
    if DATASET.exists():
        shutil.rmtree(DATASET)
    gen_detect_split("train", 70, 55, 100)
    gen_detect_split("val", 22, 16, 5000)
    gen_cls_split("train", 48, 100)
    gen_cls_split("val", 14, 7000)
    gen_seg_split("train", 60, 3000)
    gen_seg_split("val", 20, 8000)

    yaml = (
        f"path: {DATASET.as_posix()}/detect\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: scratch\n"
        "  1: workpiece\n"
    )
    (DATASET / "detect" / "data.yaml").write_text(yaml, encoding="utf-8")
    seg_yaml = (
        f"path: {DATASET.as_posix()}/seg\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: scratch\n"
    )
    (DATASET / "seg" / "data.yaml").write_text(seg_yaml, encoding="utf-8")
    meta = {"detect": {"classes": ["scratch", "workpiece"]}, "cls": {"classes": ["front", "back"]},
            "seg": {"classes": ["scratch"]}}
    (DATASET / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ---- 示例方案样本图 ----
    SAMPLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9001)
    im = brushed_metal(rng)
    for _ in range(3):
        add_scratch(im, rng)
    im.save(SAMPLES / "ex-scratch-scene.png")

    rng = np.random.default_rng(9002)
    im = conveyor_bg(rng)
    place_workpieces(im, rng, 4)
    im.save(SAMPLES / "ex-workpiece-scene.png")

    rng = np.random.default_rng(9003)
    make_part("front", rng).save(SAMPLES / "ex-frontback-scene.png")
    rng = np.random.default_rng(9004)
    make_part("back", rng).save(SAMPLES / "ex-frontback-back.png")

    make_match_samples()

    n_train = sum(1 for _ in (DATASET / "detect" / "images" / "train").glob("*.jpg"))
    n_val = sum(1 for _ in (DATASET / "detect" / "images" / "val").glob("*.jpg"))
    n_cls_tr = sum(1 for _ in (DATASET / "cls" / "train").rglob("*.jpg"))
    n_cls_va = sum(1 for _ in (DATASET / "cls" / "val").rglob("*.jpg"))
    n_seg_tr = sum(1 for _ in (DATASET / "seg" / "images" / "train").glob("*.jpg"))
    n_seg_va = sum(1 for _ in (DATASET / "seg" / "images" / "val").glob("*.jpg"))
    print(f"detect: train={n_train} val={n_val}; cls: train={n_cls_tr} val={n_cls_va}; seg: train={n_seg_tr} val={n_seg_va}")
    print("samples:", sorted(p.name for p in SAMPLES.glob("ex-*.png")))


if __name__ == "__main__":
    main()
