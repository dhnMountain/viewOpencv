#!/usr/bin/env python3
"""生成并验证角度定位 360° 运动示例（直边 / 角平分线 / 圆角度）。

流程：
  1. POST /api/examples/{angle|bisector}-motion，后端生成 360 帧 1280x800 PNG + 10fps MP4；
  2. 用 test_measure.exe 对每帧执行 angle_locate（自动直线/自动双线 + 360° 有向角）；
  3. 与 ground_truth.json 对比，输出最大/平均角度误差（按 360° 循环误差）。

用法（先启动后端，建议用测试端口）：
  python tools/verify_angle_motion.py --url http://127.0.0.1:8899 \
      --exe build_verify/bin/test_measure.exe --example angle
  python tools/verify_angle_motion.py --example bisector
  python tools/verify_angle_motion.py --example circle
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

COMMON = {
    "searchMode": "auto",
    "autoMinLengthPx": 300, "autoHoughThreshold": 100, "autoMaxGapPx": 20,
    "caliperCount": 24, "caliperLengthPx": 40, "caliperWidth": 3, "filterSize": 3,
    "polarity": "any", "edgeSelect": "nearest",
    "edgeThreshold": 50, "minEdgeScore": 0, "subpixel": True,
    "fitMethod": "robust", "maxResidualPx": 2, "minInliers": 8,
    "outlierReject": True, "angleRange": "360",
    "angleOffset": 0, "direction": False, "frameW": 0, "frameH": 0,
    "judgeEnable": False, "draw": False,
}
PARAMS = {
    "angle": dict(COMMON, mode="single", outputMode="lineA",
                  originMode="lineMidpoint"),
    "bisector": dict(COMMON, mode="two_line", outputMode="bisector",
                     bisectorSide="bright", originMode="intersection"),
    "circle": {
        "mode": "single", "searchMode": "circle",
        "circleParam1": 100, "circleParam2": 30,
        "circleMinRadius": 15, "circleMaxRadius": 120, "circleMinDist": 60,
        "angleRange": "360", "angleOffset": 0, "direction": False,
        "frameW": 0, "frameH": 0, "judgeEnable": False, "draw": False,
    },
}
ENDPOINTS = {
    "angle": "/api/examples/angle-motion",
    "bisector": "/api/examples/bisector-motion",
    "circle": "/api/examples/circle-angle-motion",
}


def angle_error(a, b):
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return d


def post_json(url, path, body):
    req = urllib.request.Request(
        url.rstrip("/") + path, data=json.dumps(body).encode(),
        method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as f:
        return json.loads(f.read().decode("utf-8"))


def run_one(exe, image, params):
    p = subprocess.run([str(exe), str(image), "angle_locate", json.dumps(params)],
                       capture_output=True, text=True, encoding="utf-8")
    m = re.search(r"\{.*\}", p.stdout, re.S)
    if not m:
        return None, (p.stdout or "") + (p.stderr or "")
    return json.loads(m.group(0)), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8899")
    ap.add_argument("--exe", default="build/bin/test_measure.exe")
    ap.add_argument("--example", choices=["angle", "bisector", "circle"], default="angle")
    ap.add_argument("--max-error", type=float, default=0.2,
                    help="最大允许角度误差（度）")
    args = ap.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        alt = Path("build_verify/bin/test_measure.exe")
        if alt.exists():
            exe = alt
        else:
            print(f"找不到 test_measure.exe: {args.exe}", file=sys.stderr)
            return 2

    print(f"生成 360 帧 + 10fps 视频（{args.example}）…")
    gen = post_json(args.url, ENDPOINTS[args.example], {})
    if not gen.get("ok"):
        print("生成失败:", gen, file=sys.stderr)
        return 2
    frames_dir = Path(gen["framesDir"])
    if not frames_dir.is_absolute():
        frames_dir = Path.cwd() / frames_dir
    truth = json.load(open(frames_dir / "ground_truth.json", encoding="utf-8"))
    print(f"帧目录: {frames_dir}")
    print(f"视频: {gen.get('videoName')}  {gen.get('width')}×{gen.get('height')} "
          f"{gen.get('fps')}fps  {gen.get('generatedFrames')} 帧")

    rows, fails = [], []
    for fr in truth["frames"]:
        st, err = run_one(exe, frames_dir / fr["file"], PARAMS[args.example])
        if st is None or not st.get("hit"):
            fails.append((fr["file"], fr["angle"],
                          None if st is None else st.get("error", "no hit")))
            continue
        measured = float(st.get("angle360", st.get("angle", 0.0)))
        rows.append((fr["file"], float(fr["angle"]), measured,
                     angle_error(measured, float(fr["angle"])),
                     float(st.get("rms", 0.0)), int(st.get("inliers", 0))))

    print(f"通过 {len(rows)}/{len(truth['frames'])} 帧")
    if rows:
        worst = max(rows, key=lambda r: abs(r[3]))
        max_err = max(abs(r[3]) for r in rows)
        mean_err = sum(abs(r[3]) for r in rows) / len(rows)
        worst_rms = max(r[4] for r in rows)
        min_inliers = min(r[5] for r in rows)
        print(f"最大误差: {max_err:.4f}° @ {worst[0]} "
              f"(真值 {worst[1]:.2f} / 测量 {worst[2]:.2f})")
        print(f"平均误差: {mean_err:.4f}°  最大 RMS: {worst_rms:.4f}px  "
              f"最少内点: {min_inliers}")
        print("抽样:", [(r[0], round(r[1], 2), round(r[2], 2)) for r in rows[::60]])
    if fails:
        print("失败帧:", fails[:10])
    ok = not fails and rows and max(r[3] for r in rows) <= args.max_error
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
