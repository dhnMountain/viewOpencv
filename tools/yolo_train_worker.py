"""Vision Node 内置训练 worker：读取 data/datasets/<id>，按任务训练 YOLO11n 并导出 ONNX + sidecar。

支持数据集 task：detect（默认）/ classify（整图分类）/ segment（实例分割）。
由 Electron 主进程（frontend/electron/train-tools.cjs）启动：
  python tools/yolo_train_worker.py --dataset data/datasets/<id> --name 模型名 --id 文件id \
      --task detect --epochs 30 --imgsz 448 --batch 16 --device cpu --base yolo11n.pt

stdout 协议：普通行 = 日志；`@@{json}` = 结构化事件（stage / epoch / done / error）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = ROOT / "data" / "yolo_work"
MODELS = ROOT / "data" / "models" / "yolo"

DEFAULT_BASE = {
    "detect": "yolo11n.pt",
    "classify": "yolo11n-cls.pt",
    "segment": "yolo11n-seg.pt",
    "pose": "yolo11n-pose.pt",
    "obb": "yolo11n-obb.pt",
}
TASK_LABEL = {
    "detect": "目标检测", "classify": "整图分类", "segment": "实例分割",
    "pose": "姿态关键点", "obb": "旋转框",
}


def emit(obj) -> None:
    print("@@" + json.dumps(obj, ensure_ascii=False), flush=True)


def log(text: str) -> None:
    print(text, flush=True)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_dataset(ds: Path):
    meta = read_json(ds / "meta.json") or {}
    task = meta.get("task", "detect")
    if task not in ("detect", "classify", "segment", "pose", "obb"):
        task = "detect"
    kpt_names = meta.get("kptNames") or []
    if not isinstance(kpt_names, list):
        kpt_names = []
    kpt_names = [str(x) for x in kpt_names if str(x).strip()]
    if task == "pose" and not kpt_names:
        kpt_names = ["点1", "点2", "点3"]
    classes = read_json(ds / "classes.json")
    if not isinstance(classes, list) or not classes:
        raise RuntimeError("数据集还没有类别，请先添加类别")
    images_dir = ds / "images"
    labels_dir = ds / "labels"
    if not images_dir.exists():
        raise RuntimeError("数据集图片目录不存在")
    items = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        uid = img_path.stem
        lb = read_json(labels_dir / f"{uid}.json") or {}
        meta_img = lb if isinstance(lb, dict) else {}
        items.append({
            "uid": uid, "image": img_path,
            "width": int(meta_img.get("width", 0) or 0),
            "height": int(meta_img.get("height", 0) or 0),
            "raw": meta_img,
            "has_label": False,
        })

    def valid_cls(v):
        try:
            c = int(v)
        except Exception:
            return -1
        return c if 0 <= c < len(classes) else -1

    for it in items:
        lb = it["raw"]
        if task == "classify":
            cid = lb.get("classId", -1)
            try:
                cid = int(cid)
            except Exception:
                cid = -1
            if cid < 0 or cid >= len(classes):
                cid = -1
            it["class_id"] = cid
            it["has_label"] = cid >= 0
        elif task == "obb":
            obbs = []
            for o in (lb.get("obbs") or []):
                if not isinstance(o, dict):
                    continue
                c = valid_cls(o.get("cls", -1))
                if c < 0:
                    continue
                try:
                    cx = float(o.get("cx", 0)); cy = float(o.get("cy", 0))
                    w = float(o.get("w", 0)); h = float(o.get("h", 0))
                    ang = float(o.get("angle", 0))
                except Exception:
                    continue
                if w > 1.0 and h > 1.0:
                    obbs.append({"cls": c, "cx": cx, "cy": cy, "w": w, "h": h, "angle": ang})
            it["obbs"] = obbs
            it["has_label"] = bool(obbs)
        elif task == "pose":
            K = len(kpt_names)
            boxes = []
            for b in (lb.get("boxes") or []):
                if not isinstance(b, dict):
                    continue
                c = valid_cls(b.get("cls", -1))
                if c < 0:
                    continue
                try:
                    x = float(b.get("x", 0)); y = float(b.get("y", 0))
                    w = float(b.get("w", 0)); h = float(b.get("h", 0))
                except Exception:
                    continue
                if not (w > 0.5 and h > 0.5):
                    continue
                raw_k = b.get("kpts") or []
                if not isinstance(raw_k, list) or len(raw_k) != K:
                    continue
                kpts = []
                ok = True
                for k in raw_k:
                    if not isinstance(k, (list, tuple)) or len(k) < 2:
                        ok = False
                        break
                    try:
                        kx = float(k[0]); ky = float(k[1])
                        kv = float(k[2]) if len(k) >= 3 else 2.0
                    except Exception:
                        ok = False
                        break
                    kpts.append([kx, ky, kv])
                if not ok:
                    continue
                boxes.append({"cls": c, "x": x, "y": y, "w": w, "h": h, "kpts": kpts})
            it["boxes"] = boxes
            it["has_label"] = bool(boxes)
        elif task == "segment":
            polys = []
            for p in (lb.get("polygons") or []):
                if not isinstance(p, dict):
                    continue
                c = valid_cls(p.get("cls", -1))
                if c < 0:
                    continue
                pts = []
                for pt in (p.get("points") or []):
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    try:
                        pts.append([float(pt[0]), float(pt[1])])
                    except Exception:
                        continue
                if len(pts) >= 3:
                    polys.append({"cls": c, "points": pts})
            it["polygons"] = polys
            it["has_label"] = bool(polys)
        else:
            boxes = []
            for b in (lb.get("boxes") or []):
                if not isinstance(b, dict):
                    continue
                c = valid_cls(b.get("cls", -1))
                if c < 0:
                    continue
                try:
                    x = float(b.get("x", 0)); y = float(b.get("y", 0))
                    w = float(b.get("w", 0)); h = float(b.get("h", 0))
                except Exception:
                    continue
                if w > 0.5 and h > 0.5:
                    boxes.append({"cls": c, "x": x, "y": y, "w": w, "h": h})
            it["boxes"] = boxes
            it["has_label"] = bool(boxes)

    if len(items) < 2:
        raise RuntimeError("至少需要 2 张图片才能训练（建议每类几十张以上）")
    if not any(it["has_label"] for it in items):
        hint = {
            "detect": "请先在标注画布上画框",
            "classify": "请先给图片打类别",
            "segment": "请先在画布上画多边形",
            "pose": "请先画框并点满关键点",
            "obb": "请先在画布上画旋转框",
        }[task]
        raise RuntimeError(f"还没有任何标注，{hint}")

    # 缺尺寸的补读图片头
    for it in items:
        if it["width"] > 0 and it["height"] > 0:
            continue
        try:
            import cv2
            im = cv2.imread(str(it["image"]))
            if im is not None:
                it["height"], it["width"] = im.shape[:2]
        except Exception:
            pass
        if it["width"] <= 0 or it["height"] <= 0:
            raise RuntimeError(f"无法读取图片尺寸: {it['image'].name}")

    if task == "classify":
        if len(classes) < 2:
            raise RuntimeError("整图分类至少需要 2 个类别")
        counts = [0] * len(classes)
        for it in items:
            if it["has_label"]:
                counts[it["class_id"]] += 1
        for i, n in enumerate(counts):
            if n < 2:
                raise RuntimeError(f"类别「{classes[i]}」只有 {n} 张标注图，至少需要 2 张才能切分训练/验证")
    return task, classes, items, kpt_names


def export_detect(ds_id: str, task: str, classes, items):
    work = WORK_ROOT / f"{ds_id}_{int(time.time())}"
    if work.exists():
        shutil.rmtree(work)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    rng = random.Random(20241221)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    n = len(items)
    n_val = max(1, int(round(n * 0.2)))
    if n_val >= n:
        n_val = max(1, n - 1)
    val_set = set(idx[:n_val])
    counts = {"train": 0, "val": 0}
    for i, it in enumerate(items):
        split = "val" if i in val_set else "train"
        counts[split] += 1
        ext = it["image"].suffix.lower()
        shutil.copyfile(it["image"], work / "images" / split / f"{it['uid']}{ext}")
        W = max(1, it["width"])
        H = max(1, it["height"])
        lines = []
        if task == "segment":
            for p in it.get("polygons", []):
                coords = []
                for x, y in p["points"]:
                    nx = min(1.0, max(0.0, x / W))
                    ny = min(1.0, max(0.0, y / H))
                    coords.append(f"{nx:.6f} {ny:.6f}")
                if len(coords) >= 3:
                    lines.append(f"{p['cls']} " + " ".join(coords))
        else:
            for b in it.get("boxes", []):
                cx = (b["x"] + b["w"] / 2) / W
                cy = (b["y"] + b["h"] / 2) / H
                bw = b["w"] / W
                bh = b["h"] / H
                lines.append(f"{b['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (work / "labels" / split / f"{it['uid']}.txt").write_text("\n".join(lines), encoding="utf-8")
    names_yaml = "\n".join(f"  {i}: class_{i}" for i in range(len(classes)))
    yaml = (f"path: {work.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            f"{names_yaml}\n")
    (work / "data.yaml").write_text(yaml, encoding="utf-8")
    return work, counts


def export_classify(ds_id: str, classes, items):
    work = WORK_ROOT / f"{ds_id}_{int(time.time())}"
    if work.exists():
        shutil.rmtree(work)
    for split in ("train", "val"):
        for ci in range(len(classes)):
            (work / split / f"class_{ci}").mkdir(parents=True, exist_ok=True)
    rng = random.Random(20241221)
    counts = {"train": 0, "val": 0}
    for ci in range(len(classes)):
        group = [it for it in items if it.get("has_label") and it["class_id"] == ci]
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, int(round(n * 0.2)))
        if n_val >= n:
            n_val = max(1, n - 1)
        for j, it in enumerate(group):
            split = "val" if j < n_val else "train"
            ext = it["image"].suffix.lower()
            shutil.copyfile(it["image"], work / split / f"class_{ci}" / f"{it['uid']}{ext}")
            counts[split] += 1
    return work, counts


def split_indices(n: int):
    """固定种子 80/20 切分，返回 (train_idx, val_idx)。"""
    rng = random.Random(20241221)
    idx = list(range(n))
    rng.shuffle(idx)
    n_val = max(1, int(round(n * 0.2)))
    if n_val >= n:
        n_val = max(1, n - 1)
    val_set = set(idx[:n_val])
    return [i for i in range(n) if i not in val_set], [i for i in range(n) if i in val_set]


def export_pose(ds_id: str, classes, items, kpt_names):
    """姿态关键点：labels = cls cx cy w h kx ky v ...（全部归一化）；yaml 带 kpt_shape。"""
    work = WORK_ROOT / f"{ds_id}_{int(time.time())}"
    if work.exists():
        shutil.rmtree(work)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    tr_idx, va_idx = split_indices(len(items))
    val_set = set(va_idx)
    counts = {"train": 0, "val": 0}
    K = len(kpt_names)
    for i, it in enumerate(items):
        split = "val" if i in val_set else "train"
        counts[split] += 1
        ext = it["image"].suffix.lower()
        shutil.copyfile(it["image"], work / "images" / split / f"{it['uid']}{ext}")
        W = max(1, it["width"])
        H = max(1, it["height"])
        lines = []
        for b in it.get("boxes", []):
            cx = (b["x"] + b["w"] / 2) / W
            cy = (b["y"] + b["h"] / 2) / H
            bw = b["w"] / W
            bh = b["h"] / H
            parts = [f"{b['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
            for kx, ky, kv in b["kpts"][:K]:
                parts.append(f"{kx / W:.6f} {ky / H:.6f} {int(round(kv))}")
            if len(parts) == 1 + K:
                lines.append(" ".join(parts))
        (work / "labels" / split / f"{it['uid']}.txt").write_text("\n".join(lines), encoding="utf-8")
    names_yaml = "\n".join(f"  {i}: class_{i}" for i in range(len(classes)))
    yaml = (f"path: {work.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            f"{names_yaml}\n"
            f"kpt_shape: [{K}, 3]\n")
    (work / "data.yaml").write_text(yaml, encoding="utf-8")
    return work, counts


def obb_corners(cx, cy, w, h, angle_deg):
    """与 Ultralytics xywhr2xyxyxyxy 同顺序（angle 为度）。"""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    dxw, dyw = w / 2 * c, w / 2 * s
    dxh, dyh = -h / 2 * s, h / 2 * c
    return [
        (cx + dxw + dxh, cy + dyw + dyh),
        (cx + dxw - dxh, cy + dyw - dyh),
        (cx - dxw - dxh, cy - dyw - dyh),
        (cx - dxw + dxh, cy - dyw + dyh),
    ]


def export_obb(ds_id: str, classes, items):
    """OBB：labels = cls x1 y1 x2 y2 x3 y3 x4 y4（四角点归一化）。"""
    work = WORK_ROOT / f"{ds_id}_{int(time.time())}"
    if work.exists():
        shutil.rmtree(work)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    tr_idx, va_idx = split_indices(len(items))
    val_set = set(va_idx)
    counts = {"train": 0, "val": 0}
    for i, it in enumerate(items):
        split = "val" if i in val_set else "train"
        counts[split] += 1
        ext = it["image"].suffix.lower()
        shutil.copyfile(it["image"], work / "images" / split / f"{it['uid']}{ext}")
        W = max(1, it["width"])
        H = max(1, it["height"])
        lines = []
        for o in it.get("obbs", []):
            corners = obb_corners(o["cx"], o["cy"], o["w"], o["h"], o["angle"])
            coords = " ".join(
                f"{min(1.0, max(0.0, x / W)):.6f} {min(1.0, max(0.0, y / H)):.6f}"
                for x, y in corners)
            lines.append(f"{o['cls']} {coords}")
        (work / "labels" / split / f"{it['uid']}.txt").write_text("\n".join(lines), encoding="utf-8")
    names_yaml = "\n".join(f"  {i}: class_{i}" for i in range(len(classes)))
    yaml = (f"path: {work.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            f"{names_yaml}\n")
    (work / "data.yaml").write_text(yaml, encoding="utf-8")
    return work, counts


def first_metric(m, keys):
    if not isinstance(m, dict):
        return 0.0
    for k in keys:
        if k in m:
            try:
                return round(float(m[k]), 4)
            except Exception:
                pass
    return 0.0


def read_results_csv(save_dir: Path):
    """兜底解析 results.csv 最后一行（trainer.metrics 为空时用）。"""
    p = save_dir / "results.csv"
    if not p.exists():
        return {}
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            rows = [r for r in csv.DictReader(f)]
        if not rows:
            return {}
        last = rows[-1]
        return {(k or "").strip(): v for k, v in last.items()}
    except Exception:
        return {}


def header_metric(row: dict, matcher):
    for k, v in row.items():
        if matcher(k):
            try:
                return round(float(v), 4)
            except Exception:
                continue
    return 0.0


def collect_metrics(task: str, trainer, save_dir: Path):
    m = getattr(trainer, "metrics", None) or {}
    row = read_results_csv(save_dir)

    def pick(mkeys, row_match):
        v = first_metric(m, mkeys)
        if v == 0.0:
            v = header_metric(row, row_match)
        return v

    if task == "classify":
        return {
            "top1": pick(["metrics/accuracy_top1", "top1", "accuracy_top1"],
                         lambda k: "top1" in k.lower()),
            "top5": pick(["metrics/accuracy_top5", "top5", "accuracy_top5"],
                         lambda k: "top5" in k.lower()),
        }
    # detect / segment：分割优先取 mask 指标 (M)，没有则回落 box (B)
    prefix = "M" if task == "segment" else "B"
    other = "B" if prefix == "M" else "M"
    return {
        "map50": pick([f"metrics/mAP50({prefix})", f"metrics/mAP50({other})"],
                      lambda k: k.startswith("metrics/mAP50(") and f"({prefix})" in k)
                 or header_metric(row, lambda k: k.startswith("metrics/mAP50(") and f"({other})" in k),
        "map5095": pick([f"metrics/mAP50-95({prefix})", f"metrics/mAP50-95({other})"],
                        lambda k: k.startswith("metrics/mAP50-95(") and f"({prefix})" in k)
                   or header_metric(row, lambda k: k.startswith("metrics/mAP50-95(") and f"({other})" in k),
        "precision": pick([f"metrics/precision({prefix})", f"metrics/precision({other})"],
                          lambda k: k.startswith("metrics/precision(")),
        "recall": pick([f"metrics/recall({prefix})", f"metrics/recall({other})"],
                       lambda k: k.startswith("metrics/recall(")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--name", default="yolo_model")
    ap.add_argument("--id", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=448)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--base", default="")
    args = ap.parse_args()
    t0 = time.time()
    try:
        ds = Path(args.dataset)
        if not ds.exists():
            raise RuntimeError("数据集目录不存在")
        task, classes, items, kpt_names = load_dataset(ds)
        if args.task and args.task != task:
            raise RuntimeError(f"训练任务 {args.task} 与数据集类型 {task} 不一致")
        task_label = TASK_LABEL.get(task, task)
        n_labeled = sum(1 for x in items if x["has_label"])
        msg = f"数据集 {ds.name}（{task_label}）：{len(items)} 张图片，{n_labeled} 张有标注，{len(classes)} 类"
        if task == "pose":
            msg += f"，关键点 {len(kpt_names)} 个（{'/'.join(kpt_names)}）"
        emit({"type": "stage", "stage": "split", "text": msg})
        log("[data] " + msg)

        if task == "classify":
            work, counts = export_classify(ds.name, classes, items)
            data_arg = str(work)
        elif task == "pose":
            work, counts = export_pose(ds.name, classes, items, kpt_names)
            data_arg = str(work / "data.yaml")
        elif task == "obb":
            work, counts = export_obb(ds.name, classes, items)
            data_arg = str(work / "data.yaml")
        else:
            work, counts = export_detect(ds.name, task, classes, items)
            data_arg = str(work / "data.yaml")
        log(f"[data] train {counts['train']} / val {counts['val']} → {work}")

        device = args.device
        if device == "auto":
            try:
                import torch
                device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        base = args.base.strip() or DEFAULT_BASE[task]
        if task == "classify" and "-cls" not in base:
            base = DEFAULT_BASE["classify"]
        elif task == "segment" and "-seg" not in base:
            base = DEFAULT_BASE["segment"]
        elif task == "pose" and "-pose" not in base:
            base = DEFAULT_BASE["pose"]
        elif task == "obb" and "-obb" not in base:
            base = DEFAULT_BASE["obb"]
        elif task == "detect" and any(s in base for s in ("-cls", "-seg", "-pose", "-obb")):
            base = DEFAULT_BASE["detect"]

        stage_msg = f"开始训练：{args.name} · {task_label} · {base} · {args.epochs} 轮 · imgsz {args.imgsz} · {device}"
        emit({"type": "stage", "stage": "train", "text": stage_msg})
        log("[train] " + stage_msg)

        from ultralytics import YOLO

        model = YOLO(base)

        def on_fit_epoch_end(trainer):
            m = getattr(trainer, "metrics", None) or {}
            ep = min(int(trainer.epoch) + 1, int(trainer.epochs))
            total = int(trainer.epochs)
            if task == "classify":
                top1 = first_metric(m, ["metrics/accuracy_top1", "top1", "accuracy_top1"])
                top5 = first_metric(m, ["metrics/accuracy_top5", "top5", "accuracy_top5"])
                emit({"type": "epoch", "epoch": ep, "epochs": total, "top1": top1, "top5": top5})
                log(f"[epoch {ep}/{total}] top1 {top1:.3f} · top5 {top5:.3f}")
            else:
                m50 = first_metric(m, ["metrics/mAP50(M)", "metrics/mAP50(B)"]) if task == "segment" \
                    else first_metric(m, ["metrics/mAP50(B)"])
                m5095 = first_metric(m, ["metrics/mAP50-95(M)", "metrics/mAP50-95(B)"]) if task == "segment" \
                    else first_metric(m, ["metrics/mAP50-95(B)"])
                emit({"type": "epoch", "epoch": ep, "epochs": total, "map50": m50, "map5095": m5095})
                log(f"[epoch {ep}/{total}] mAP50 {m50:.3f} · mAP50-95 {m5095:.3f}")

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        run_name = args.id or "run"
        train_kwargs = dict(
            data=data_arg, epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, device=device, workers=0,
            project=str(ROOT / "data" / "yolo_runs"), name=run_name,
            exist_ok=True, plots=False, verbose=False,
        )
        # 姿态关键点有关键点顺序语义，禁用左右翻转避免骨架错位
        if task == "pose":
            train_kwargs["fliplr"] = 0.0
        model.train(**train_kwargs)

        save_dir = Path(model.trainer.save_dir)
        metrics = collect_metrics(task, model.trainer, save_dir)
        best = Path(str(getattr(model.trainer, "best", "") or (save_dir / "weights" / "best.pt")))
        if not best.exists():
            best = save_dir / "weights" / "best.pt"
        if not best.exists():
            raise RuntimeError("未生成训练权重 best.pt")

        emit({"type": "stage", "stage": "export", "text": "训练完成，正在导出 ONNX…"})
        log("[export] 导出 ONNX（opset 12 · dynamic=False · nms=False）")
        m2 = YOLO(str(best))
        out = m2.export(format="onnx", imgsz=args.imgsz, opset=12,
                        simplify=False, dynamic=False, nms=False)
        MODELS.mkdir(parents=True, exist_ok=True)
        file_id = args.id or ("m" + str(int(time.time())))
        dst = MODELS / f"{file_id}.onnx"
        if Path(str(out)).resolve() != dst.resolve():
            shutil.copyfile(out, dst)
        side = m2.names if isinstance(getattr(m2, "names", None), dict) else {}
        ordered = [str(side[i]) for i in sorted(side)] if side else [f"class_{i}" for i in range(len(classes))]
        meta = {
            "name": args.name or file_id,
            "task": task,
            "imgsz": args.imgsz,
            "classes": classes,
            "labels": classes,
            "modelClasses": ordered,
            "metrics": metrics,
        }
        if task == "pose":
            meta["kptNames"] = kpt_names
        (MODELS / f"{file_id}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        dur = round(time.time() - t0, 1)
        log(f"[done] 模型已导出 → data/models/yolo/{file_id}.onnx（{dur}s）")
        done_ev = {
            "type": "done", "modelId": file_id, "name": meta["name"], "task": task,
            "imgsz": args.imgsz, "epochs": args.epochs,
            "classes": classes, "labels": classes, "metrics": metrics, "durationSec": dur,
        }
        if task == "pose":
            done_ev["kptNames"] = kpt_names
        emit(done_ev)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        emit({"type": "error", "message": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
