"""生成内置示例样本图（场景图 + 模板/参考图），每组内容各不相同。

- 定位类（template/feature/backproject/shape）：场景图 = 噪点背景 + 精确贴入模板，
  保证模板匹配/特征匹配/颜色反投影/形状匹配都能稳定命中。
- 轮廓匹配（contour1280center）：1280×1024 白底场景里放 20 个 100px 圆角阶梯目标，四周留白更宽，
  角度覆盖 -180°~180°，演示小目标、全角度搜索和大批量多目标输出。
- 质量类（compare/psnr/ssim/hash）：场景图 = 参考图 + 轻微噪声，
  保证直方图相关/PSNR/SSIM/感知哈希得分落在合理区间。

输出目录：frontend/public/samples/，随前端构建分发并入库。
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "frontend" / "public" / "samples"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 640, 400


def noisy_bg(rgb, sigma, seed, size=(W, H)):
    w, h = size
    rng = np.random.default_rng(seed)
    a = np.broadcast_to(np.array(rgb, dtype=np.float32), (h, w, 3)).copy()
    a += rng.normal(0, sigma, (h, w, 1))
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


FEATURE_BG = (52, 48, 44)


def feature_badge():
    # 非对称边缘特征模板：圆环 + L 形块 + 斜条 + 单角缺口。
    # 旧模板是 4×5 周期方格，旋转 180° 后与自身几乎一致，搜索时容易
    # 产生角度歧义（±θ 同分），且有效边缘点少，分数很难稳定在 0.9 以上。
    w, h = 150, 110
    im = Image.new("RGB", (w, h), FEATURE_BG)
    d = ImageDraw.Draw(im)
    # 外框：亮色圆角板 + 深色描边，提供明确的四条边和圆角
    d.rounded_rectangle([7, 7, 142, 102], radius=10, fill=(205, 208, 214),
                        outline=(22, 22, 24), width=3)
    # 左上：同心圆环，方向性弱但角点/曲率丰富
    cx, cy = 43, 43
    d.ellipse([cx - 27, cy - 27, cx + 27, cy + 27], fill=(30, 32, 36),
              outline=(88, 94, 104), width=2)
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(205, 208, 214))
    d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(30, 32, 36))
    # 右侧：L 形深色块 + 斜向亮条，打破上下/左右对称
    d.polygon([(86, 22), (130, 22), (130, 50), (105, 50), (105, 84), (86, 84)],
              fill=(30, 32, 36))
    d.line([(94, 90), (134, 60)], fill=(238, 240, 244), width=7)
    # 右上角缺口：唯一的不对称标记，锁定 0°/180° 朝向
    d.polygon([(118, 7), (142, 7), (142, 31)], fill=FEATURE_BG)
    # 左下亮点
    d.rectangle([18, 84, 30, 96], fill=(238, 240, 244))
    # 右下细纹理区：给 SIFT 提供足够关键点（大面积平板区域特征点太少）
    for r in range(3):
        for c in range(3):
            x0, y0 = 62 + c * 9, 72 + r * 9
            d.ellipse([x0 - 2, y0 - 2, x0 + 2, y0 + 2], fill=(30, 32, 36))
            d.ellipse([x0 - 1, y0 - 1, x0 + 1, y0 + 1], fill=(238, 240, 244))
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


# 轮廓匹配：白色背景，100px 不规则阶梯物体（圆角）+ 中心 40px 白色实心圆
CONTOUR_BG = (255, 255, 255)
CONTOUR_WHITE = (255, 255, 255)
CONTOUR_BLACK = (0, 0, 0)
CONTOUR_SIDE = 100          # 物体外接框边长
CONTOUR_MARGIN = 2          # 模板白边
CONTOUR_FOOT = CONTOUR_SIDE + CONTOUR_MARGIN * 2
CONTOUR_AA = 4
CONTOUR_ROUND = 6           # 最终画面上的圆角半径


def contour_mark_full():
    # 4 倍超采样：左边 50×100 矩形 + 右边 50×50 矩形（垂直居中），整体圆角。
    # 用高斯模糊 + 阈值把阶梯多边形的外角/内角都做圆角，再叠加中心白圆。
    s = CONTOUR_FOOT * CONTOUR_AA
    mask = Image.new("L", (s, s), 255)
    d = ImageDraw.Draw(mask)
    m = CONTOUR_MARGIN * CONTOUR_AA
    left = m
    right = m + CONTOUR_SIDE * CONTOUR_AA
    split = left + (CONTOUR_SIDE // 2) * CONTOUR_AA
    top = m
    bottom = m + CONTOUR_SIDE * CONTOUR_AA
    mid1 = m + 25 * CONTOUR_AA
    mid2 = m + 75 * CONTOUR_AA
    poly = [(left, top), (split, top), (split, mid1), (right, mid1),
            (right, mid2), (split, mid2), (split, bottom), (left, bottom)]
    d.polygon(poly, fill=0)
    mask = mask.filter(ImageFilter.GaussianBlur(CONTOUR_ROUND * CONTOUR_AA))
    mask = mask.point(lambda v: 0 if v < 128 else 255)
    im = mask.convert("RGB")
    dd = ImageDraw.Draw(im)
    c = s // 2
    r = 20 * CONTOUR_AA       # 40px 直径白色实心圆
    dd.ellipse([c - r, c - r, c + r, c + r], fill=CONTOUR_WHITE)
    return im


def contour_mark():
    return contour_mark_full().resize((CONTOUR_FOOT, CONTOUR_FOOT), Image.LANCZOS)


def contour_scene():
    # 1280×1024，白底，5×4=20 个目标；整体向画面中间聚拢，右侧/底部留白更宽
    cw, ch = 1280, 1024
    bg = Image.new("RGB", (cw, ch), CONTOUR_WHITE)
    base = contour_mark_full()
    rng = np.random.default_rng(2026)
    cols, rows = 5, 4
    sx, sy = 224, 216
    x0 = (cw - (cols - 1) * sx) // 2
    y0 = (ch - (rows - 1) * sy) // 2
    for i, (c, r) in enumerate((c, r) for r in range(rows) for c in range(cols)):
        angle = -180 + (i * 137) % 360
        m = base.rotate(angle, expand=True, resample=Image.BICUBIC,
                        fillcolor=CONTOUR_WHITE)
        m = m.resize((round(m.width / CONTOUR_AA), round(m.height / CONTOUR_AA)),
                     Image.LANCZOS)
        x = round(x0 + c * sx + int(rng.integers(-16, 17)))
        y = round(y0 + r * sy + int(rng.integers(-16, 17)))
        bg.paste(m, (x, y))
    return bg


def save_pair(key, scene, mark):
    scene.save(OUT / f"ex-{key}-scene.png")
    mark.save(OUT / f"ex-{key}-mark.png")
    print("saved", key)


def save_scene(key, scene):
    scene.save(OUT / f"ex-{key}-scene.png")
    print("saved", key)


# 三个互不重叠的目标位置（640×400 场景图内），让示例能看到「N 处」匹配个数
TARGET_POSITIONS = [(56, 44), (392, 58), (236, 262)]


def paste_targets(bg, mark, count=3):
    for x, y in TARGET_POSITIONS[:count]:
        bg.paste(mark, (x, y))
    return bg


def paste_targets_varied(bg, mark, specs, fill):
    """按 (x, y, angle, scale) 贴入旋转/缩放目标，用于特征/形状示例。"""
    for x, y, angle, scale in specs:
        m = mark.rotate(angle, expand=True, resample=Image.BICUBIC, fillcolor=fill)
        if abs(scale - 1.0) > 1e-6:
            m = m.resize((max(1, round(m.width * scale)),
                          max(1, round(m.height * scale))), Image.LANCZOS)
        bg.paste(m, (x, y))
    return bg


# 定位类：场景图贴入多个相同目标 → 命中数 > 1，直观展示匹配个数
m = checker()
save_pair("template", paste_targets(noisy_bg((32, 36, 46), 5, 1), m, 3), m)

m = feature_badge()
# 特征匹配：3 个旋转/缩放目标，展示多实例位姿与角度/尺度输出。
# 尺度 0.9/1.1/1.3 正好落在默认搜索网格（0.5~1.5，6 档）上，避免
# 0.85/1.15 这类离格尺度因模板重采样而拉低分数（0.9 阈值会漏检）。
feature_bg = noisy_bg(FEATURE_BG, 2, 2)
save_pair("featurebadge",
          paste_targets_varied(feature_bg, m,
                               [(28, 26, -12, 0.9),
                                (430, 26, 18, 1.1),
                                (180, 165, 32, 1.3)],
                               FEATURE_BG),
          m)

# 角度定位：暗底亮区，边界是一条约 -18.0° 的单一直边。
# 基线取 (120,260)→(520,130)，卡尺垂直扫描，适合验证单线角度。
al = noisy_bg((42, 44, 48), 2, 21)
ad = ImageDraw.Draw(al)
ad.polygon([(120, 260), (520, 130), (640, 91), (640, 0), (0, 0), (0, 260)],
           fill=(205, 210, 216))
for cx, cy, rr in ((220, 90, 20), (420, 70, 16), (300, 160, 12)):
    ad.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(70, 72, 78))
save_scene("anglelocate", al)

# 角度定位：亮板上开一个暗 V 形槽，两条斜边约 -129.8° / -50.2°，
# 角平分线约 -90°；用于双线夹角/角平分线示例。
ab = noisy_bg((42, 44, 48), 2, 22)
bd = ImageDraw.Draw(ab)
bd.rectangle([20, 20, 620, 380], fill=(205, 210, 216))
bd.polygon([(120, 60), (320, 300), (520, 60)], fill=(40, 42, 46))
for cx, cy, rr in ((120, 330, 18), (520, 330, 18), (320, 360, 14),
                   (80, 80, 12), (560, 80, 12)):
    bd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(70, 72, 78))
save_scene("anglebisector", ab)

# 圆角度标定图片示例：亮板上一个大圆孔 + 右侧小圆孔；
# 大圆圆心 → 小圆圆心 的向量方向为 0°，用于几何圆形角度标定。
ca = noisy_bg((42, 44, 48), 2, 31, size=(900, 600))
cd = ImageDraw.Draw(ca)
cd.rectangle([90, 150, 810, 450], fill=(205, 210, 216))
cd.ellipse([450 - 64, 300 - 64, 450 + 64, 300 + 64], fill=(45, 47, 52))
cd.ellipse([610 - 24, 300 - 24, 610 + 24, 300 + 24], fill=(45, 47, 52))
save_scene("circleangle", ca)

# 手动 4 点标定图：只有四个十字点，用户在平面标定里用鼠标逐个点击。
# 图像 (100,100)/(800,100)/(800,500)/(100,500) ↔ 世界 80x50 mm。
mc = noisy_bg((42, 44, 48), 2, 42, size=(900, 600))
md = ImageDraw.Draw(mc)
for cx, cy in ((100, 100), (800, 100), (800, 500), (100, 500)):
    md.line([cx - 12, cy, cx + 12, cy], fill=(245, 246, 248), width=3)
    md.line([cx, cy - 12, cx, cy + 12], fill=(245, 246, 248), width=3)
    md.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(245, 246, 248))
save_scene("manualcalib4", mc)


# 不规则矩形特征目标：非对称多边形 + 缺口，用于单目标特征匹配。
def irregular_quad():
    w, h = 190, 140
    im = Image.new("RGB", (w, h), (42, 44, 48))
    d = ImageDraw.Draw(im)
    poly = [(18, 92), (30, 24), (96, 10), (170, 34),
            (158, 102), (118, 130), (54, 116)]
    d.polygon(poly, fill=(205, 208, 214), outline=(24, 24, 28))
    d.polygon([(120, 34), (170, 34), (170, 62), (142, 58)], fill=(42, 44, 48))
    d.ellipse([38, 44, 54, 60], fill=(238, 240, 244))
    return im


mf = noisy_bg((42, 44, 48), 2, 43, size=(900, 600))
mfm = irregular_quad()
mfr = mfm.rotate(12, expand=True, resample=Image.BICUBIC, fillcolor=(42, 44, 48))
mf.paste(mfr, (345, 210))
save_pair("manualfeature", mf, mfm)

m = blue_target()
save_pair("backproject", paste_targets(noisy_bg((62, 62, 64), 4, 3), m, 3), m)

m = red_triangle()
# 形状匹配：3 个旋转/缩放三角形 + 1 个红色圆形干扰项
shape_bg = noisy_bg((72, 74, 78), 4, 4)
paste_targets_varied(shape_bg, m,
                     [(56, 46, -15, 1.0),
                      (374, 48, 25, 0.85),
                      (214, 218, 40, 1.15)],
                     (72, 74, 78))
sd = ImageDraw.Draw(shape_bg)
sd.ellipse([506, 256, 586, 336], fill=(214, 48, 48))
save_pair("shape", shape_bg, m)

save_pair("contour1280center", contour_scene(), contour_mark())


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


# ---------------- 测量/检测工具示例（M2） ----------------
def save_scene(key, scene):
    scene.save(OUT / f"ex-{key}-scene.png")
    print("saved", key)


# 灰度面积：白底黑矩形 200×120
gray_area = Image.new("RGB", (W, H), (255, 255, 255))
ImageDraw.Draw(gray_area).rectangle([220, 140, 419, 259], fill=(0, 0, 0))
save_scene("grayarea", gray_area)

# 颜色面积：浅灰底红/绿/蓝/黄四个圆（同一场景配多套 HSV 示例）
color_area = Image.new("RGB", (W, H), (180, 180, 180))
color_area_draw = ImageDraw.Draw(color_area)
for cx, fill in [(120, (255, 0, 0)), (260, (0, 200, 0)),
                 (400, (0, 80, 255)), (540, (255, 220, 0))]:
    color_area_draw.ellipse([cx - 30, 170, cx + 30, 230], fill=fill)
save_scene("colorarea", color_area)

# 颜色面积（黑白）：浅灰底黑/白两个圆
color_area_bw = Image.new("RGB", (W, H), (180, 180, 180))
color_area_bw_draw = ImageDraw.Draw(color_area_bw)
color_area_bw_draw.ellipse([170, 170, 229, 229], fill=(0, 0, 0))
color_area_bw_draw.ellipse([410, 170, 469, 229], fill=(255, 255, 255))
save_scene("colorarea-bw", color_area_bw)

# 灰度比对：标准件 + 带暗污的当前件
golden = Image.new("RGB", (W, H), (128, 128, 128))
gd = ImageDraw.Draw(golden)
for x in range(0, W, 40):
    gd.line([(x, 0), (x, H)], fill=(140, 140, 140), width=2)
current = golden.copy()
ImageDraw.Draw(current).rectangle([200, 120, 399, 279], fill=(60, 60, 60))
save_pair("graycompare", current, golden)

# 颜色有无：灰底绿色端盖
color_presence = Image.new("RGB", (W, H), (120, 120, 120))
ImageDraw.Draw(color_presence).ellipse([290, 170, 349, 229], fill=(0, 200, 0))
save_scene("colorpresence", color_presence)

# 颜色有无（多色）：灰底红/绿/蓝/黄/黑/白六个色块
presence_colors = {
    "red": (110, 110, (255, 0, 0)),
    "green": (250, 110, (0, 200, 0)),
    "blue": (390, 110, (0, 0, 255)),
    "yellow": (530, 110, (255, 220, 0)),
    "black": (180, 290, (0, 0, 0)),
    "white": (460, 290, (255, 255, 255)),
}
presence_multi = Image.new("RGB", (W, H), (180, 180, 180))
pmd = ImageDraw.Draw(presence_multi)
for cx, cy, color in presence_colors.values():
    pmd.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=color)
save_scene("colorpresence-multi", presence_multi)

# 缺蓝色：蓝位只剩灰底，用于 NG 示例
presence_missing = presence_multi.copy()
pmd = ImageDraw.Draw(presence_missing)
pmd.ellipse([390 - 30, 110 - 30, 390 + 30, 110 + 30], fill=(180, 180, 180))
save_scene("colorpresence-missing", presence_missing)


# ---------------- 斑点计数 / 特征有无 / 宽度测量示例（M3） ----------------
# 斑点计数：白底 12 个黑点 + 1 个噪点
blob_scene = Image.new("RGB", (W, H), (255, 255, 255))
bd = ImageDraw.Draw(blob_scene)
blob_pos = [(80,80),(180,80),(280,80),(380,80),(480,80),
            (80,200),(180,200),(280,200),(380,200),(480,200),
            (280,320),(400,320)]
for i, (x, y) in enumerate(blob_pos):
    r = 9 + (i % 4)
    bd.ellipse([x - r, y - r, x + r, y + r], fill=(0, 0, 0))
bd.ellipse([580, 20, 583, 23], fill=(0, 0, 0))
save_scene("blobcount", blob_scene)

# 彩色斑点计数：灰底 12 个彩色/黑/白圆斑 + 1 个噪点
blob_color_scene = Image.new("RGB", (W, H), (180, 180, 180))
bcd = ImageDraw.Draw(blob_color_scene)
blob_colors = [(255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 220, 0),
               (0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 200, 0),
               (0, 0, 255), (255, 220, 0), (0, 0, 0), (255, 255, 255)]
for i, color in enumerate(blob_colors):
    x = (120, 260, 400, 540)[i % 4]
    y = (100, 200, 300)[i // 4]
    bcd.ellipse([x - 24, y - 24, x + 24, y + 24], fill=color)
bcd.ellipse([596, 24, 600, 28], fill=(0, 0, 0))
save_scene("colorblob", blob_color_scene)

# 特征有无：3 个白色零件；OK 场景 3 个都有 logo，NG 场景缺第 3 个
fp_mark = Image.new("RGB", (60, 60), (255, 255, 255))
fmd = ImageDraw.Draw(fp_mark)
fmd.rectangle([14, 14, 45, 22], fill=(0, 0, 0))
fmd.rectangle([14, 26, 22, 46], fill=(0, 0, 0))


def feature_presence_scene(with_third):
    im = Image.new("RGB", (W, H), (80, 80, 80))
    d = ImageDraw.Draw(im)
    for x in (100, 270, 440):
        d.rectangle([x, 150, x + 99, 249], fill=(255, 255, 255))
    im.paste(fp_mark, (120, 170))
    im.paste(fp_mark, (290, 170))
    if with_third:
        im.paste(fp_mark, (460, 170))
    return im


save_pair("featurepresence", feature_presence_scene(True), fp_mark)
save_pair("featurepresence-missing", feature_presence_scene(False), fp_mark)

# 宽度测量：深色底，中央 80px 白色竖条
width_scene = Image.new("RGB", (W, H), (30, 30, 30))
ImageDraw.Draw(width_scene).rectangle([280, 100, 359, 299], fill=(255, 255, 255))
save_scene("widthmeasure", width_scene)

# 间距/节距：8 根白色竖条，宽 24px、间隙 36px、节距 60px
pitch_scene = Image.new("RGB", (W, H), (30, 30, 30))
pd = ImageDraw.Draw(pitch_scene)
for i in range(8):
    x = 80 + i * 60
    pd.rectangle([x, 120, x + 23, 279], fill=(255, 255, 255))
save_scene("pitchmeasure", pitch_scene)

# 间距/节距 NG：缺第 4 根针
pitch_ng = Image.new("RGB", (W, H), (30, 30, 30))
pd = ImageDraw.Draw(pitch_ng)
for i in range(8):
    if i == 3:
        continue
    x = 80 + i * 60
    pd.rectangle([x, 120, x + 23, 279], fill=(255, 255, 255))
save_scene("pitchmeasure-ng", pitch_ng)

# 线序检测：浅灰底 6 根线芯，颜色顺序 红绿蓝黄黑白
seq_colors = [(255, 0, 0), (0, 200, 0), (0, 0, 255),
              (255, 220, 0), (0, 0, 0), (255, 255, 255)]
seq_scene = Image.new("RGB", (W, H), (180, 180, 180))
sd = ImageDraw.Draw(seq_scene)
for i, color in enumerate(seq_colors):
    x = 80 + i * 90
    sd.rectangle([x, 110, x + 29, 289], fill=color)
save_scene("linesequence", seq_scene)

# 线序检测 NG：黄/蓝互换
seq_ng = Image.new("RGB", (W, H), (180, 180, 180))
sd = ImageDraw.Draw(seq_ng)
for i, color in enumerate([(255, 0, 0), (0, 200, 0), (255, 220, 0),
                           (0, 0, 255), (0, 0, 0), (255, 255, 255)]):
    x = 80 + i * 90
    sd.rectangle([x, 110, x + 29, 289], fill=color)
save_scene("linesequence-ng", seq_ng)

# 平行线测量：白底黑色竖槽，槽宽约 80px
for key, x2 in (("parallel", 359), ("parallel-ng", 363)):
    slot = Image.new("RGB", (W, H), (255, 255, 255))
    ImageDraw.Draw(slot).rectangle([280, 80, x2, 319], fill=(0, 0, 0))
    save_scene(key, slot)

# 线线测量：黑底两条相交白线
lineline = Image.new("RGB", (W, H), (0, 0, 0))
ld = ImageDraw.Draw(lineline)
ld.line([(80, 300), (560, 100)], fill=(255, 255, 255), width=6)
ld.line([(120, 90), (520, 330)], fill=(255, 255, 255), width=6)
save_scene("lineline", lineline)

# 几何测量：两个白圆 + 一条白线
geometry = Image.new("RGB", (W, H), (0, 0, 0))
gd = ImageDraw.Draw(geometry)
gd.ellipse([120, 160, 199, 239], fill=(255, 255, 255))
gd.ellipse([320, 160, 399, 239], fill=(255, 255, 255))
gd.line([(100, 330), (540, 330)], fill=(255, 255, 255), width=4)
save_scene("geometry", geometry)
