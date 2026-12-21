"""把 tools/gen_industrial_dataset.py 生成的分类/分割合成数据导入为应用内示例数据集。

用法（需应用或后端已在 http://127.0.0.1:8848 运行）：
  python tools/seed_demo_datasets.py
  python tools/seed_demo_datasets.py --only classify|segment

导入内容：
  示例·正反面分类（classify）← data/yolo_dataset/cls   正面/反面 整图类别
  示例·划痕分割（segment）  ← data/yolo_dataset/seg   划痕多边形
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


def create_ds(name: str, task: str, classes: list[str]) -> str:
    sid = existing(name)
    if sid:
        print(f"[skip] 已存在数据集「{name}」: {sid}")
        return sid
    s, r = req("POST", "/api/datasets?name=" + urllib.parse.quote(name) + "&task=" + task)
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
    ap.add_argument("--only", choices=["classify", "segment"], default="")
    args = ap.parse_args()
    if not args.only or args.only == "classify":
        seed_classify()
    if not args.only or args.only == "segment":
        seed_segment()


if __name__ == "__main__":
    main()
