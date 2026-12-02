"""统计 OpenCV 导出函数在项目里的使用覆盖率。

用法：
    python tools/cv_coverage.py                 # 打印按模块汇总 + 未覆盖清单
    python tools/cv_coverage.py --json out.json # 同时写出机器可读报告
    python tools/cv_coverage.py --open <include> --src <backend>

原理：
    1. 扫 `<opencv>/include/opencv2/**/*.hpp` 里带 CV_EXPORTS_W 的声明，取 '（' 前的标识符；
    2. 扫 `backend/src/**` 里所有 `cv::name` 调用，得到已用集合；
    3. 差集即未覆盖，按模块分组输出。

注意：
    - 类声明（class/struct CV_EXPORTS_W）会被跳过，只统计自由函数与方法声明行；
    - `cv::aruco::foo` 这类命名空间调用要单独提取，否则会被记成 `cv::aruco`。
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_SRC = Path(__file__).resolve().parent.parent / "backend" / "src"


def default_opencv_include() -> Path:
    """OpenCV 头文件目录：命令行 --open > 环境变量 OpenCV_DIR/OPENCV_DIR > 本机默认。

    环境变量既可以指 build 根（含 OpenCVConfig.cmake），也可以直接指 opencv2 目录。
    """
    for key in ("OpenCV_DIR", "OPENCV_DIR"):
        value = os.environ.get(key, "").strip()
        if not value:
            continue
        p = Path(value)
        if (p / "include" / "opencv2").is_dir():
            return p / "include" / "opencv2"
        if (p / "opencv2").is_dir():
            return p
    return Path("D:/opencv/build/include/opencv2")


DEFAULT_OPENCV = default_opencv_include()

# 两种口径：
#   image —— 只算图像处理相关（默认，与 docs/ 里的 359 对齐）
#   all   —— 加上 GUI / 编解码 / 标定 / 立体 / 点云（420）
SCOPE_IMAGE = {
    "dirs": ["core", "geometry", "video", "objdetect", "photo"],
    "tops": ["imgproc.hpp", "core.hpp", "photo.hpp", "features.hpp", "objdetect.hpp"],
}
SCOPE_ALL = {
    "dirs": SCOPE_IMAGE["dirs"] + ["calib", "stereo", "ptcloud", "stitching", "flann", "dnn"],
    "tops": SCOPE_IMAGE["tops"] + ["calib.hpp", "stereo.hpp", "imgcodecs.hpp", "videoio.hpp", "highgui.hpp", "stitching.hpp"],
}

NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*\(")
# 支持多级命名空间：cv::utils::dumpInputArray、cv::ipp::useIPP、cv::cuda::setDevice
# 取最后一段作为函数名，与导出符号表的键对齐
CV_CALL_RE = re.compile(r"cv::(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)")
ARUCO_CALL_RE = re.compile(r"cv::aruco::([A-Za-z_]\w*)")
SKIP_NAMES = {"if", "for", "while", "return", "sizeof", "static_cast", "decltype"}


def scan_exports(root: Path, scope: dict) -> dict[str, set[str]]:
    """返回 {函数名: {所在模块}}"""
    files: list[Path] = []
    for top in scope["tops"]:
        p = root / top
        if p.exists():
            files.append(p)
    for d in scope["dirs"]:
        p = root / d
        if p.is_dir():
            files.extend(p.glob("*.hpp"))

    found: dict[str, set[str]] = defaultdict(set)
    for f in files:
        mod = f.relative_to(root).with_suffix("").as_posix().replace("/", "\\")
        try:
            lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            if "CV_EXPORTS_W" not in line:
                continue
            if "class " in line or "struct " in line:
                continue
            m = NAME_RE.search(line)
            if not m:
                continue
            name = m.group(1)
            if name in SKIP_NAMES:
                continue
            found[name].add(mod)
    return dict(found)


def scan_used(src_root: Path) -> set[str]:
    used: set[str] = set()
    for f in list(src_root.rglob("*.h")) + list(src_root.rglob("*.cpp")):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        used.update(CV_CALL_RE.findall(text))
        used.update(ARUCO_CALL_RE.findall(text))
    return used


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", default=str(DEFAULT_OPENCV), help="OpenCV include/opencv2 目录")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="后端源码目录")
    ap.add_argument("--json", default="", help="把完整报告写到该路径")
    ap.add_argument("--scope", choices=["image", "all"], default="image",
                    help="统计口径：image=图像相关（默认），all=含 GUI/编解码/标定等")
    args = ap.parse_args()

    scope = SCOPE_IMAGE if args.scope == "image" else SCOPE_ALL
    exports = scan_exports(Path(args.open), scope)
    used = scan_used(Path(args.src))
    unused = {k: v for k, v in exports.items() if k not in used}

    total, hit = len(exports), len(exports) - len(unused)
    pct = hit / total * 100 if total else 0.0

    totals: Counter[str] = Counter()
    misses: Counter[str] = Counter()
    for name, mods in exports.items():
        for m in mods:
            totals[m] += 1
            if name in unused:
                misses[m] += 1

    print(f"口径 {args.scope}：导出函数 {total} / 已使用 {hit} / 覆盖率 {pct:.1f}%\n")
    print(f"{'模块':<26}{'导出':>5}{'已用':>6}{'未用':>6}")
    for mod, n in totals.most_common():
        print(f"{mod:<26}{n:>5}{n - misses[mod]:>6}{misses[mod]:>6}")

    if unused:
        print(f"\n未覆盖（{len(unused)}）：")
        for mod in sorted({m for ms in unused.values() for m in ms}):
            names = sorted(k for k, ms in unused.items() if mod in ms)
            print(f"\n[{mod}] {len(names)}")
            print(", ".join(names))

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "total": total,
            "used": hit,
            "coverage": round(pct, 2),
            "modules": {m: {"total": totals[m], "used": totals[m] - misses[m], "unused": misses[m]}
                        for m in totals},
            "unused": {k: sorted(v) for k, v in sorted(unused.items())},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写入 {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
