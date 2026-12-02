"""生成 Vision Node 的图标（ICO + PNG）。

设计：深色圆角磁贴 + 蓝绿节点图。中心蓝色节点代表数据源/当前节点，
两条连线指向右上、右下的绿色节点，构成字母 V（Vision）与流程分叉，
呼应项目的节点式流水线定位。

用法：python tools/make_icon.py
输出：frontend/electron/icon.ico、frontend/electron/icon.png
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "frontend" / "electron"

S = 1024                      # 超采样尺寸，缩小后边缘更干净
BG_TOP = (28, 34, 48)
BG_BOTTOM = (12, 15, 22)
BORDER = (52, 70, 98)
BLUE = (74, 158, 255)
BLUE_DARK = (38, 92, 166)
GREEN = (61, 220, 151)
GREEN_DARK = (28, 126, 92)
WHITE = (232, 234, 240)


def rounded_tile(size=S):
    """深色圆角底 + 细微竖向渐变 + 同色系描边。"""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    grad = Image.new("RGBA", (size, size))
    px = grad.load()
    for y in range(size):
        t = y / (size - 1)
        c = tuple(round(BG_TOP[i] * (1 - t) + BG_BOTTOM[i] * t) for i in range(3)) + (255,)
        for x in range(size):
            px[x, y] = c

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((44, 44, size - 44, size - 44), radius=208, fill=255)
    img.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(img)
    d.rounded_rectangle((44, 44, size - 44, size - 44), radius=208, outline=BORDER + (255,), width=10)
    return img


def draw_graph(img):
    """画节点图：左中蓝节点 -> 右上/右下两个绿节点。"""
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)

    a = (320, 512)       # 数据源 / 主节点
    b = (712, 320)       # 分支 1
    c = (712, 704)       # 分支 2

    # 连线放在节点下方，粗线 + 半透明外发光
    g.line([a, b], fill=BLUE + (150,), width=34, joint="curve")
    g.line([a, c], fill=BLUE + (150,), width=34, joint="curve")
    glow = glow.filter(ImageFilter.GaussianBlur(26))
    img.alpha_composite(glow)

    d = ImageDraw.Draw(img)
    d.line([a, b], fill=BLUE_DARK + (255,), width=26, joint="curve")
    d.line([a, c], fill=BLUE_DARK + (255,), width=26, joint="curve")
    d.line([a, b], fill=BLUE + (255,), width=12, joint="curve")
    d.line([a, c], fill=BLUE + (255,), width=12, joint="curve")

    # 节点：外圈暗描边 + 彩色实心 + 中心亮点
    for (x, y), r, outer, inner in (
        (a, 96, BLUE_DARK, BLUE),
        (b, 82, GREEN_DARK, GREEN),
        (c, 82, GREEN_DARK, GREEN),
    ):
        d.ellipse((x - r - 12, y - r - 12, x + r + 12, y + r + 12), outline=BORDER + (255,), width=9)
        d.ellipse((x - r, y - r, x + r, y + r), fill=outer + (255,))
        d.ellipse((x - r + 22, y - r + 22, x + r - 22, y + r - 22), fill=inner + (255,))
        d.ellipse((x - 20, y - 20, x + 20, y + 20), fill=WHITE + (235,))


def main():
    icon = rounded_tile()
    draw_graph(icon)
    icon = icon.resize((512, 512), Image.LANCZOS)

    png = OUT_DIR / "icon.png"
    icon.save(png)
    print("PNG:", png)

    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    ico = OUT_DIR / "icon.ico"
    icon.save(ico, format="ICO", sizes=sizes)
    print("ICO:", ico)


if __name__ == "__main__":
    main()
