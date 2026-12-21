"""把 tools/gen_industrial_dataset.py 生成的分类/分割合成数据导入为应用内示例数据集。

用法（需应用或后端已在 http://127.0.0.1:8848 运行）：
  python tools/seed_demo_datasets.py
  python tools/seed_demo_datasets.py --only detect|classify|segment|pose|obb

导入内容（五种训练类型各一个示例数据集）：
  示例·缺陷检测（detect）   ← data/yolo_dataset/detect  划痕/工件 矩形框
  示例·正反面分类（classify）← data/yolo_dataset/cls     正面/反面 整图类别
  示例·划痕分割（segment）   ← data/yolo_dataset/seg     划痕多边形
  示例·拨杆姿态（pose）     ← data/yolo_dataset/pose    框 + 轴心/杆端/基准点
  示例·斜放工件（obb）      ← data/yolo_dataset/obb     旋转框
已存在同名数据集时跳过（可重复执行）。
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "yolo_dataset"
BASE = "http://127.0.0.1:8848"

CLASSIFY_NAME = "示例·正反面分类"
SEGMENT_NAME = "示例·划痕分割"
DETECT_NAME = "示例·缺陷检测"
POSE_NAME = "示例·拨杆姿态"
OBB_NAME = "示例·斜放工件"
POSE_KPTS = ["轴心", "杆端", "基准点"]


def req(method: str, path: str, data=None, ctype=None):
    if isinstance(data, (dict, list)):
        data = json.dumps(data).encode("utf-8")
        ctype = "application/json"
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": ctype} if ctype else {})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            body = resp.read()
            try:
                return resp.status, json.loads(body.decode("utf-8"))
            except Exception:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body.decode("utf-8"))
        except Exception:
            return e.code, body.decode("utf-8", "ignore")


def existing(name: str) -> str:
    _, ds = req("GET", "/api/datasets")
    for d in ds if isinstance(ds, list) else []:
        if d.get("name") == name:
            return d["id"]
    return ""


def create_ds(name: str, task: str, classes: list[str], kpts: str = "") -> str:
    sid = existing(name)
    if sid:
        print(f"[skip] 已存在数据集「{name}」: {sid}")
        return sid
    url = "/api/datasets?name=" + urllib.parse.quote(name) + "&task=" + task
    if kpts:
        url += "&kpts=" + urllib.parse.quote(kpts)
    s, r = req("POST", url)
    if s != 200:
        raise RuntimeError(f"创建数据集失败: {r}")
    sid = r["id"]
    s, r = req("PUT", f"/api/datasets/{sid}/classes", {"classes": classes})
    if s != 200:
        raise RuntimeError(f"设置类别失败: {r}")
    print(f"[new] 「{name}」 task={task} id={sid} classes={classes}")
    return sid


def add_image(ds_id: str, img_path: Path) -> str:
    blob = img_path.read_bytes()
    s, r = req("POST", f"/api/datasets/{ds_id}/images?name=" +
               urllib.parse.quote(img_path.name), blob, "application/octet-stream")
    if s != 200:
        raise RuntimeError(f"上传图片失败 {img_path.name}: {r}")
    return r["image"]["id"]


def seed_detect():
    src = DATASET / "detect"
    if not src.exists():
        raise RuntimeError("缺少 data/yolo_dataset/detect，请先运行 python tools/gen_industrial_dataset.py")
    sid = create_ds(DETECT_NAME, "detect", ["划痕", "工件"])
    _, detail = req("GET", f"/api/datasets/{sid}")
    if detail["images"]:
        print(f"[skip] 「{DETECT_NAME}」已有 {len(detail['images'])} 张图片")
        return
    n = 0
    for split in ("train", "val"):
        idir = src / "images" / split
        ldir = src / "labels" / split
        for img in sorted(idir.glob("*.jpg")):
            txt = ldir / (img.stem + ".txt")
            lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()] \
                if txt.exists() else []
            W, H = Image.open(img).size
            boxes = []
            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cls = int(parts[0]); cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                except ValueError:
                    continue
                x = (cx - bw / 2) * W; y = (cy - bh / 2) * H
                boxes.append({"cls": cls, "x": round(x, 1), "y": round(y, 1),
                              "w": round(bw * W, 1), "h": round(bh * H, 1)})
            uid = add_image(sid, img)
            s, r = req("PUT", f"/api/datasets/{sid}/labels/{uid}", {"boxes": boxes})
            if s != 200:
                raise RuntimeError(f"写入检测标注失败: {r}")
            n += 1
    print(f"[ok] 「{DETECT_NAME}」导入 {n} 张（划痕/工件）")


def seed_pose():
    src = DATASET / "pose"
    if not src.exists():
        raise RuntimeError("缺少 data/yolo_dataset/pose，请先运行 python tools/gen_industrial_dataset.py")
    sid = create_ds(POSE_NAME, "pose", ["拨杆"], kpts=",".join(POSE_KPTS))
    _, detail = req("GET", f"/api/datasets/{sid}")
    if detail["images"]:
        print(f"[skip] 「{POSE_NAME}」已有 {len(detail['images'])} 张图片")
        return
    K = len(POSE_KPTS)
    n = 0
    for split in ("train", "val"):
        idir = src / "images" / split
        ldir = src / "labels" / split
        for img in sorted(idir.glob("*.jpg")):
            txt = ldir / (img.stem + ".txt")
            lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()] \
                if txt.exists() else []
            W, H = Image.open(img).size
            boxes = []
            for line in lines:
                parts = line.split()
                if len(parts) < 5 + 3 * K:
                    continue
                try:
                    cls = int(parts[0]); cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                    kvals = [float(v) for v in parts[5:5 + 3 * K]]
                except ValueError:
                    continue
                kpts = []
                for j in range(K):
                    kx, ky, kv = kvals[3 * j:3 * j + 3]
                    kpts.append([round(kx * W, 1), round(ky * H, 1), int(round(kv))])
                x = (cx - bw / 2) * W; y = (cy - bh / 2) * H
                boxes.append({"cls": cls, "x": round(x, 1), "y": round(y, 1),
                              "w": round(bw * W, 1), "h": round(bh * H, 1), "kpts": kpts})
            uid = add_image(sid, img)
            s, r = req("PUT", f"/api/datasets/{sid}/labels/{uid}", {"boxes": boxes})
            if s != 200:
                raise RuntimeError(f"写入姿态标注失败: {r}")
            n += 1
    print(f"[ok] 「{POSE_NAME}」导入 {n} 张（关键点 {'/'.join(POSE_KPTS)}）")


def obb_from_corners(pts):
    """由四角点求 OBB：中心、宽高与角度（度，与导出/推理同一约定）。"""
    import math
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    # p0..p3 为 Ultralytics 顺序：vec1=(p1-p2)/2 为宽度方向，vec2=(p0-p1)/2 为高度方向
    v1 = ((pts[1][0] - pts[2][0]) / 2.0, (pts[1][1] - pts[2][1]) / 2.0)
    v2 = ((pts[0][0] - pts[1][0]) / 2.0, (pts[0][1] - pts[1][1]) / 2.0)
    w = 2.0 * math.hypot(v1[0], v1[1])
    h = 2.0 * math.hypot(v2[0], v2[1])
    ang = math.degrees(math.atan2(v1[1], v1[0]))
    return round(cx, 1), round(cy, 1), round(w, 1), round(h, 1), round(ang, 1)


def seed_obb():
    src = DATASET / "obb"
    if not src.exists():
        raise RuntimeError("缺少 data/yolo_dataset/obb，请先运行 python tools/gen_industrial_dataset.py")
    sid = create_ds(OBB_NAME, "obb", ["工件"])
    _, detail = req("GET", f"/api/datasets/{sid}")
    if detail["images"]:
        print(f"[skip] 「{OBB_NAME}」已有 {len(detail['images'])} 张图片")
        return
    n = 0
    for split in ("train", "val"):
        idir = src / "images" / split
        ldir = src / "labels" / split
        for img in sorted(idir.glob("*.jpg")):
            txt = ldir / (img.stem + ".txt")
            lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()] \
                if txt.exists() else []
            W, H = Image.open(img).size
            obbs = []
            for line in lines:
                parts = line.split()
                if len(parts) < 9:
                    continue
                try:
                    cls = int(parts[0])
                    vals = [float(v) for v in parts[1:9]]
                except ValueError:
                    continue
                pts = [(vals[2 * j] * W, vals[2 * j + 1] * H) for j in range(4)]
                cx, cy, w, h, ang = obb_from_corners(pts)
                obbs.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h, "angle": ang})
            uid = add_image(sid, img)
            s, r = req("PUT", f"/api/datasets/{sid}/labels/{uid}", {"obbs": obbs})
            if s != 200:
                raise RuntimeError(f"写入旋转框标注失败: {r}")
            n += 1
    print(f"[ok] 「{OBB_NAME}」导入 {n} 张")


def seed_classify():
    src = DATASET / "cls"
    if not src.exists():
        raise RuntimeError("缺少 data/yolo_dataset/cls，请先运行 python tools/gen_industrial_dataset.py")
    sid = create_ds(CLASSIFY_NAME, "classify", ["正面", "反面"])
    _, detail = req("GET", f"/api/datasets/{sid}")
    if detail["images"]:
        print(f"[skip] 「{CLASSIFY_NAME}」已有 {len(detail['images'])} 张图片")
        return
    n = 0
    for ci, sub in enumerate(["front", "back"]):
        for split in ("train", "val"):
            d = src / split / sub
            if not d.exists():
                continue
            for img in sorted(d.glob("*.jpg")):
                uid = add_image(sid, img)
                s, r = req("PUT", f"/api/datasets/{sid}/labels/{uid}", {"classId": ci})
                if s != 200:
                    raise RuntimeError(f"写入分类标注失败: {r}")
                n += 1
    print(f"[ok] 「{CLASSIFY_NAME}」导入 {n} 张（正面/反面）")


def seed_segment():
    src = DATASET / "seg"
    if not src.exists():
        raise RuntimeError("缺少 data/yolo_dataset/seg，请先运行 python tools/gen_industrial_dataset.py")
    sid = create_ds(SEGMENT_NAME, "segment", ["划痕"])
    _, detail = req("GET", f"/api/datasets/{sid}")
    if detail["images"]:
        print(f"[skip] 「{SEGMENT_NAME}」已有 {len(detail['images'])} 张图片")
        return
    n = 0
    n_poly = 0
    for split in ("train", "val"):
        idir = src / "images" / split
        ldir = src / "labels" / split
        for img in sorted(idir.glob("*.jpg")):
            txt = ldir / (img.stem + ".txt")
            lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()] \
                if txt.exists() else []
            W, H = Image.open(img).size
            polys = []
            for line in lines:
                parts = line.split()
                if len(parts) < 7:
                    continue
                try:
                    cls = int(parts[0])
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    continue
                pts = [[round(vals[i] * W, 1), round(vals[i + 1] * H, 1)]
                       for i in range(0, len(vals) - 1, 2)]
                if len(pts) >= 3:
                    polys.append({"cls": cls, "points": pts})
            uid = add_image(sid, img)
            s, r = req("PUT", f"/api/datasets/{sid}/labels/{uid}", {"polygons": polys})
            if s != 200:
                raise RuntimeError(f"写入多边形标注失败: {r}")
            n += 1
            n_poly += len(polys)
    print(f"[ok] 「{SEGMENT_NAME}」导入 {n} 张、{n_poly} 个多边形")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["detect", "classify", "segment", "pose", "obb"], default="",
                    help="只导入指定任务类型的示例数据集（默认全部）")
    args = ap.parse_args()
    tasks = [args.only] if args.only else ["detect", "classify", "segment", "pose", "obb"]
    for t in tasks:
        {"detect": seed_detect, "classify": seed_classify, "segment": seed_segment,
         "pose": seed_pose, "obb": seed_obb}[t]()


if __name__ == "__main__":
    main()
