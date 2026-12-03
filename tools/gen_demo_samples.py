"""生成 8 组内置示例样本图（场景图 + 模板/参考图），每组内容各不相同。

- 定位类（template/feature/backproject/shape）：场景图 = 噪点背景 + 精确贴入模板，
  保证模板匹配/特征匹配/颜色反投影/形状匹配都能稳定命中。
- 质量类（compare/psnr/ssim/hash）：场景图 = 参考图 + 轻微噪声，
  保证直方图相关/PSNR/SSIM/感知哈希得分落在合理区间。

输出目录：frontend/public/samples/，随前端构建分发并入库。
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "frontend" / "public" / "samples"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 640, 400


def noisy_bg(rgb, sigma, seed):
    rng = np.random.default_rng(seed)
    a = np.broadcast_to(np.array(rgb, dtype=np.float32), (H, W, 3)).copy()
    a += rng.normal(0, sigma, (H, W, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


def checker(size=96, cell=12):
    im = Image.new("RGB", (size, size), (66, 54, 112))
    d = ImageDraw.Draw(im)
    for r in range(size // cell):
        for c in range(size // cell):
            if (r + c) % 2 == 0:
                d.rectangle([c * cell, r * cell, (c + 1) * cell - 1, (r + 1) * cell - 1],
                            fill=(188, 176, 228))
    d.ellipse([size // 2 - 24, size // 2 - 24, size // 2 + 24, size // 2 + 24],
              outline=(248, 248, 252), width=5)
    return im


def window_grid():
    w, h = 132, 108
    im = Image.new("RGB", (w, h), (38, 34, 30))
    d = ImageDraw.Draw(im)
    for r in range(4):
        for c in range(5):
            x0, y0 = 6 + c * 25, 6 + r * 25
            shade = 150 + ((r * 5 + c) % 3) * 30
            d.rectangle([x0, y0, x0 + 20, y0 + 19], fill=(shade, shade - 10, shade - 30),
                        outline=(16, 16, 16), width=2)
    return im


def blue_target():
    s = 88
    im = Image.new("RGB", (s, s), (58, 58, 58))
    d = ImageDraw.Draw(im)
    d.ellipse([6, 6, s - 6, s - 6], fill=(24, 118, 232))
    d.ellipse([s // 2 - 18, s // 2 - 18, s // 2 + 18, s // 2 + 18], fill=(150, 205, 255))
    return im


def red_triangle():
    s = 96
    im = Image.new("RGB", (s, s), (232, 232, 232))
    d = ImageDraw.Draw(im)
    d.polygon([(s // 2, 10), (s - 12, s - 14), (12, s - 14)], fill=(214, 48, 48))
    return im


def save_pair(key, scene, mark):
    scene.save(OUT / f"ex-{key}-scene.png")
    mark.save(OUT / f"ex-{key}-mark.png")
    print("saved", key)


# 三个互不重叠的目标位置（640×400 场景图内），让示例能看到「N 处」匹配个数
TARGET_POSITIONS = [(56, 44), (392, 58), (236, 262)]


def paste_targets(bg, mark, count=3):
    for x, y in TARGET_POSITIONS[:count]:
        bg.paste(mark, (x, y))
    return bg


# 定位类：场景图贴入多个相同目标 → 命中数 > 1，直观展示匹配个数
m = checker()
save_pair("template", paste_targets(noisy_bg((32, 36, 46), 5, 1), m, 3), m)

m = window_grid()
# 特征匹配靠单应矩阵，目标过多会拉低内点比例，放 2 个即可
save_pair("feature", paste_targets(noisy_bg((48, 44, 40), 5, 2), m, 2), m)

m = blue_target()
save_pair("backproject", paste_targets(noisy_bg((62, 62, 64), 4, 3), m, 3), m)

m = red_triangle()
save_pair("shape", paste_targets(noisy_bg((72, 74, 78), 4, 4), m, 3), m)


def quality_base(seed, style):
    yy, xx = np.mgrid[0:H, 0:W]
    if style == "gradient":
        base = (xx / W * 255).astype(np.float32)
        arr = np.dstack([base, base * 0.7, 255 - base * 0.5]).astype(np.float32)
    elif style == "blocks":
        arr = np.zeros((H, W, 3), np.float32)
        bh, bw = 80, 100
        colors = [(220, 90, 70), (70, 170, 210), (110, 210, 120), (200, 180, 80)]
        for r in range(H // bh + 1):
            for c in range(W // bw + 1):
                arr[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw] = colors[(r + c) % 4]
    elif style == "circles":
        arr = np.full((H, W, 3), 52, np.float32)
        cx, cy = W // 2, H // 2
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        arr[(d % 60) < 30] = (200, 150, 80)
    else:  # stripes
        arr = np.full((H, W, 3), 90, np.float32)
        arr[((xx // 24) % 2 == 0)] = (210, 210, 220)
    return arr


for key, seed, style, sigma in [
    ("compare", 11, "gradient", 2.0),
    ("psnr", 12, "blocks", 3.0),
    ("ssim", 13, "circles", 3.0),
    ("hash", 14, "stripes", 2.0),
]:
    base = quality_base(seed, style)
    mark = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    rng = np.random.default_rng(seed + 100)
    noisy = base + rng.normal(0, sigma, (H, W, 1))
    scene = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), "RGB")
    save_pair(key, scene, mark)
