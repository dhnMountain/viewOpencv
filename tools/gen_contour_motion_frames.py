"""生成轮廓匹配连续运动测试帧序列。

默认输出：
  data/sequences/contour_motion_100/
    frame_0000.png ... frame_0099.png
    ground_truth.json
    sequence.json
    contour_motion_100.mp4

物体与当前 1280×1024 静态示例一致：白底、100px 圆角阶梯物体、中心 40px 白色实心圆。
每帧 20 个目标，5×4 布局；物体在各自小范围内连续移动并旋转，互不重叠。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "sequences" / "contour_motion_100"
VIDEO_TOOL = ROOT / "build" / "bin" / "frames_to_video.exe"

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SIDE = 100
MARGIN = 2
FOOT = SIDE + MARGIN * 2
AA = 4
ROUND = 6


def make_mark_full() -> Image.Image:
    """4 倍超采样的圆角阶梯物体。"""
    s = FOOT * AA
    mask = Image.new("L", (s, s), 255)
    d = ImageDraw.Draw(mask)
    m = MARGIN * AA
    left = m
    right = m + SIDE * AA
    split = left + (SIDE // 2) * AA
    top = m
    bottom = m + SIDE * AA
    mid1 = m + 25 * AA
    mid2 = m + 75 * AA
    poly = [(left, top), (split, top), (split, mid1), (right, mid1),
            (right, mid2), (split, mid2), (split, bottom), (left, bottom)]
    d.polygon(poly, fill=0)
    mask = mask.filter(ImageFilter.GaussianBlur(ROUND * AA))
    mask = mask.point(lambda v: 0 if v < 128 else 255)
    im = mask.convert("RGB")
    dd = ImageDraw.Draw(im)
    c = s // 2
    r = 20 * AA
    dd.ellipse([c - r, c - r, c + r, c + r], fill=WHITE)
    return im


def norm_angle(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def main() -> int:
    ap = argparse.ArgumentParser(description="生成轮廓匹配连续运动帧")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    ap.add_argument("--frames", type=int, default=100, help="帧数")
    ap.add_argument("--fps", type=float, default=10.0, help="帧率")
    ap.add_argument("--objects", type=int, default=20, help="目标数（默认 20）")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--move", type=float, default=28.0, help="单方向运动幅度 px")
    ap.add_argument("--no-video", action="store_true", help="只生成 PNG 帧")
    args = ap.parse_args()

    if args.objects != 20:
        print("当前版本按 5×4 固定生成 20 个目标；--objects 需为 20", file=sys.stderr)
        return 2
    if args.width != 1280 or args.height != 1024:
        print("当前版本固定 1280×1024", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # 清理上一次生成的多余帧，避免序列长度不一致
    for p in out.glob("frame_*.png"):
        p.unlink()
    for p in out.glob("frame_*.jpg"):
        p.unlink()

    rng = np.random.default_rng(args.seed)
    base = make_mark_full()
    cols, rows = 5, 4
    step_x, step_y = 220.0, 220.0
    x0 = (args.width - (cols - 1) * step_x) / 2.0
    y0 = (args.height - (rows - 1) * step_y) / 2.0
    dt = 1.0 / args.fps

    objects = []
    for i, (c, r) in enumerate((c, r) for r in range(rows) for c in range(cols)):
        bx = x0 + c * step_x
        by = y0 + r * step_y
        amp = min(args.move, 30.0)
        objects.append({
            "id": i,
            "bx": bx, "by": by,
            "x": bx + float(rng.uniform(-amp, amp)),
            "y": by + float(rng.uniform(-amp, amp)),
            "vx": float(rng.uniform(25.0, 65.0)) * (1 if i % 2 == 0 else -1),
            "vy": float(rng.uniform(25.0, 65.0)) * (1 if (i // 3) % 2 == 0 else -1),
            "angle": norm_angle(-180.0 + (i * 137) % 360),
            "omega": (25.0 + (i * 7) % 35) * (1 if i % 3 else -1),
            "amp": amp,
        })

    truth_frames = []
    for fi in range(args.frames):
        frame = Image.new("RGB", (args.width, args.height), WHITE)
        items = []
        for o in objects:
            # 在基础位置附近弹跳
            if fi > 0:
                o["x"] += o["vx"] * dt
                o["y"] += o["vy"] * dt
                lo, hi = o["bx"] - o["amp"], o["bx"] + o["amp"]
                if o["x"] < lo:
                    o["x"] = 2 * lo - o["x"]
                    o["vx"] = -o["vx"]
                elif o["x"] > hi:
                    o["x"] = 2 * hi - o["x"]
                    o["vx"] = -o["vx"]
                lo, hi = o["by"] - o["amp"], o["by"] + o["amp"]
                if o["y"] < lo:
                    o["y"] = 2 * lo - o["y"]
                    o["vy"] = -o["vy"]
                elif o["y"] > hi:
                    o["y"] = 2 * hi - o["y"]
                    o["vy"] = -o["vy"]
                o["angle"] = norm_angle(o["angle"] + o["omega"] * dt)

            m = base.rotate(o["angle"], expand=True, resample=Image.BICUBIC,
                            fillcolor=WHITE)
            m = m.resize((round(m.width / AA), round(m.height / AA)),
                         Image.LANCZOS)
            px = round(o["x"] - m.width / 2)
            py = round(o["y"] - m.height / 2)
            frame.paste(m, (px, py))
            items.append({
                "id": o["id"],
                "x": round(o["x"], 2),
                "y": round(o["y"], 2),
                "angle": round(o["angle"], 2),
                "scale": 1.0,
                "w": m.width,
                "h": m.height,
            })

        name = f"frame_{fi:04d}.png"
        frame.save(out / name, compress_level=6)
        truth_frames.append({"file": name, "objects": items})
        if (fi + 1) % 10 == 0 or fi + 1 == args.frames:
            print(f"  {fi + 1}/{args.frames}")

    truth = {
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "frameCount": args.frames,
        "objectsPerFrame": len(objects),
        "template": "示例·contour1280center",
        "objectSize": SIDE,
        "frames": truth_frames,
    }
    (out / "ground_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "sequence.json").write_text(
        json.dumps({
            "name": out.name,
            "fps": args.fps,
            "width": args.width,
            "height": args.height,
            "frameCount": args.frames,
            "objectsPerFrame": len(objects),
            "format": "png",
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"frames: {out}")
    print(f"fps={args.fps:g} frames={args.frames} objects={len(objects)}")

    if not args.no_video:
        video = out / f"{out.name}.mp4"
        if not VIDEO_TOOL.exists():
            print(f"video tool not found: {VIDEO_TOOL}", file=sys.stderr)
            print("build target frames_to_video first", file=sys.stderr)
        else:
            r = subprocess.run([str(VIDEO_TOOL), str(out), str(video), str(args.fps)],
                               text=True, capture_output=True)
            if r.returncode != 0:
                print(r.stdout.strip(), file=sys.stderr)
                print(r.stderr.strip(), file=sys.stderr)
                return r.returncode
            print(r.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
