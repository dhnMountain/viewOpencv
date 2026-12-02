#!/usr/bin/env python
"""生成棋盘标定测试图（也可用于打印标定板）。

用法：
    python tools/make_chessboard.py                 # 生成 6 张不同视角的测试图
    python tools/make_chessboard.py --print          # 只生成一张可打印的标定板

生成的测试图模拟相机从不同角度拍摄，带透视、轻微模糊与噪声，
用于验证「标定 → 去畸变 → 位姿 → 立体」整条流程是否真的能跑通。
"""

import argparse
import math
import os
import sys

try:
    import numpy as np
    from PIL import Image, ImageFilter
except ImportError as e:
    print(f"需要 numpy 与 Pillow：{e}", file=sys.stderr)
    sys.exit(1)


def make_board(cols: int, rows: int, square: int, margin: int) -> Image.Image:
    """cols/rows 是内角点数，实际方格数是 cols+1 × rows+1。"""
    w = (cols + 1) * square
    h = (rows + 1) * square
    img = np.zeros((h, w), np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                img[r * square:(r + 1) * square, c * square:(c + 1) * square] = 255
    # 留白边，方便检测与打印
    canvas = np.full((h + margin * 2, w + margin * 2), 255, np.uint8)
    canvas[margin:margin + h, margin:margin + w] = img
    return Image.fromarray(canvas, mode="L")


def perspective_coeffs(src_pts, dst_pts):
    """解 3x3 透视矩阵（PIL 需要 8 个系数）。

    注意：PIL 的 transform 做的是逆映射——给定输出坐标反查源坐标，
    所以调用时要把 (dst, src) 传进来，而不是 (src, dst)。
    """
    A = []
    b = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    res = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    return res.tolist()


# 与 OpenCV 完全一致的针孔 + 径向/切向畸变模型。
# 这样标定器能反解出同一组参数，rms 才能作为真实验证指标。
K_TRUE = np.array([[1280.0, 0.0, 640.0],
                   [0.0, 1280.0, 480.0],
                   [0.0, 0.0, 1.0]])
DIST_TRUE = np.array([-0.24, 0.06, 0.0008, -0.0006, 0.0])


def add_distortion(img: Image.Image, K=None, dist=None) -> Image.Image:
    """按 OpenCV 畸变模型渲染：输出「相机实际拍到的畸变图」。

    OpenCV 的模型是 理想坐标 → 畸变坐标：
        x_d = x(1 + k1 r² + k2 r⁴ + k3 r⁶) + 2 p1 x y + p2(r² + 2x²)
    渲染需要反向查表（畸变图像素 → 理想图像素），该映射没有解析逆，
    用不动点迭代求解。方向搞反会得到「去畸变」效果，标定必然对不上。
    """
    K = K_TRUE if K is None else K
    dist = DIST_TRUE if dist is None else dist
    arr = np.array(img, dtype=np.float64)
    h, w = arr.shape[:2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    k1, k2, p1, p2, k3 = dist

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u = (xx - cx) / fx
    v = (yy - cy) / fy

    x = u.copy()
    y = v.copy()
    for _ in range(10):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (u - dx) / radial
        y = (v - dy) / radial

    sx = x * fx + cx
    sy = y * fy + cy

    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    wx, wy = sx - x0, sy - y0
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y1, 0, h - 1)
    top = arr[y0c, x0c] * (1 - wx) + arr[y0c, x1c] * wx
    bot = arr[y1c, x0c] * (1 - wx) + arr[y1c, x1c] * wx
    out = top * (1 - wy) + bot * wy
    out[~valid] = 100
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="L")


def _rot_x(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _project(K, R, t, pts_mm):
    """针孔投影：p = K (R P + t)，返回像素坐标。"""
    cam = (R @ pts_mm.T).T + t.reshape(1, 3)
    proj = (K @ cam.T).T
    return proj[:, :2] / proj[:, 2:3]


def warp(board: Image.Image, pitch_deg: float, yaw_deg: float, out_size,
         square_px: int, margin_px: int, square_mm: float = 25.0,
         cols: int = 9, rows: int = 6, dist_mm: float = 400.0,
         offset=(0.0, 0.0)) -> Image.Image:
    """按真实位姿把标定板投影到图像平面。

    之前的实现用经验公式摆四个角，得到的单应不对应任何合法位姿，
    标定器只能用畸变去补偿，rms 永远下不来。
    这里改成：3D 板角 → 针孔投影 → 用投影点做透视变换。
    """
    ow, oh = out_size
    w_mm = (cols + 1) * square_mm
    h_mm = (rows + 1) * square_mm
    corners_mm = np.array([
        [-w_mm / 2, -h_mm / 2, 0.0],
        [w_mm / 2, -h_mm / 2, 0.0],
        [w_mm / 2, h_mm / 2, 0.0],
        [-w_mm / 2, h_mm / 2, 0.0],
    ], float)

    R = _rot_y(yaw_deg) @ _rot_x(pitch_deg)
    t = np.array([offset[0], offset[1], dist_mm], float)
    dst = _project(K_TRUE, R, t, corners_mm)

    # 棋盘格区域在板图里的四个角（不含白边）
    src = [
        (margin_px, margin_px),
        (margin_px + (cols + 1) * square_px, margin_px),
        (margin_px + (cols + 1) * square_px, margin_px + (rows + 1) * square_px),
        (margin_px, margin_px + (rows + 1) * square_px),
    ]
    coeffs = perspective_coeffs(dst.tolist(), src)   # 输出→输入
    warped = board.transform((ow, oh), Image.PERSPECTIVE, coeffs, Image.BICUBIC,
                             fillcolor=200)

    canvas = Image.new("L", (ow, oh), 100)
    mask = warped.point(lambda v: 0 if 175 < v < 225 else 255)
    canvas.paste(warped, (0, 0), mask)
    return canvas.filter(ImageFilter.GaussianBlur(0.5))


def make_stereo_pair(src: str, out_dir: str, shift: int = 18):
    """从一张纹理图生成一对「双目」图：左右各偏移几像素。

    棋盘图案高度重复，ORB 会大量误匹配（同一角点匹配到任意相似角点），
    验证立体链路要用纹理丰富的场景。
    """
    img = Image.open(src).convert("L")
    w, h = img.size
    for name, dx in (("stereo_left.png", shift), ("stereo_right.png", -shift)):
        # AFFINE: x_src = x_dst - dx
        warped = img.transform((w, h), Image.AFFINE, (1, 0, -dx, 0, 1, 0),
                               fillcolor=100)
        path = os.path.join(out_dir, name)
        warped.save(path)
        print(f"生成 {path}  ({w}×{h}, shift={dx}px)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="内角点列数")
    ap.add_argument("--rows", type=int, default=6, help="内角点行数")
    ap.add_argument("--square", type=int, default=60, help="方格像素边长")
    ap.add_argument("--out", default="data/calib/samples", help="输出目录")
    ap.add_argument("--print", dest="print_only", action="store_true", help="只输出一张可打印标定板")
    ap.add_argument("--stereo", default="", help="用该图生成一对双目测试图")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.stereo:
        make_stereo_pair(args.stereo, args.out)
        return

    board = make_board(args.cols, args.rows, args.square, margin=args.square)

    if args.print_only:
        path = os.path.join(args.out, "chessboard_print.png")
        board.save(path)
        print(f"标定板已生成：{path}（{board.width}×{board.height}）")
        return

    # 六组视角：偏航/俯仰组合，模拟手持拍摄
    # 六组位姿：俯仰/偏航组合 + 少量平移，模拟手持拍摄
    views = [
        (-20, 12, (-12, 8)), (18, -18, (10, -6)), (-25, -14, (-8, -10)),
        (13, 24, (14, 6)), (-10, 27, (-10, 12)), (23, -8, (8, -12)),
    ]
    for i, (ax, ay, off) in enumerate(views, 1):
        img = add_distortion(warp(board, ax, ay, (1280, 960),
                                  args.square, args.square, offset=off))
        path = os.path.join(args.out, f"board_{i:02d}.png")
        img.save(path)
        print(f"生成 {path}  (pitch={ax}°, yaw={ay}°)")

    # 同时留一张正面图，给位姿/去畸变用
    front = add_distortion(warp(board, 0, 0, (1280, 960),
                                args.square, args.square, offset=(6, -4)))
    front.save(os.path.join(args.out, "board_front.png"))
    print(f"生成 {os.path.join(args.out, 'board_front.png')}  (正面)")


if __name__ == "__main__":
    main()
