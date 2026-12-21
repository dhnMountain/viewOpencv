"""Vision Node 内置训练 worker：读取 data/datasets/<id>，训练 YOLO11n 并导出 ONNX + sidecar。

由 Electron 主进程（frontend/electron/train-tools.cjs）启动：
  python tools/yolo_train_worker.py --dataset data/datasets/<id> --name 模型名 --id 文件id \
      --epochs 30 --imgsz 448 --batch 16 --device cpu --base yolo11n.pt

stdout 协议：普通行 = 日志；`@@{json}` = 结构化事件（stage / epoch / done / error）。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = ROOT / "data" / "yolo_work"
MODELS = ROOT / "data" / "models" / "yolo"


def emit(obj) -> None:
    print("@@" + json.dumps(obj, ensure_ascii=False), flush=True)


def log(text: str) -> None:
    print(text, flush=True)


def load_dataset(ds: Path):
    classes = json.loads((ds / "classes.json").read_text(encoding="utf-8"))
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
        lb_path = labels_dir / f"{uid}.json"
        meta = {}
        if lb_path.exists():
            try:
                meta = json.loads(lb_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        boxes = meta.get("boxes", []) if isinstance(meta, dict) else []
        clean = []
        for b in boxes:
            try:
                c = int(b.get("cls", -1))
                x = float(b.get("x", 0))
                y = float(b.get("y", 0))
                w = float(b.get("w", 0))
                h = float(b.get("h", 0))
            except Exception:
                continue
            if 0 <= c < len(classes) and w > 0.5 and h > 0.5:
                clean.append({"cls": c, "x": x, "y": y, "w": w, "h": h})
        items.append({
            "uid": uid, "image": img_path,
            "width": int(meta.get("width", 0) or 0),
            "height": int(meta.get("height", 0) or 0),
            "boxes": clean, "has_label": bool(clean),
        })
    if len(items) < 2:
        raise RuntimeError("至少需要 2 张图片才能训练（建议每类几十张以上）")
    if not any(it["has_label"] for it in items):
        raise RuntimeError("还没有任何标注框，请先在标注画布上画框")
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
    return classes, items


def export_yolo(ds_id: str, classes, items, imgsz: int):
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
        dst_img = work / "images" / split / f"{it['uid']}{ext}"
        shutil.copyfile(it["image"], dst_img)
        W = max(1, it["width"])
        H = max(1, it["height"])
        lines = []
        for b in it["boxes"]:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--name", default="yolo_model")
    ap.add_argument("--id", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=448)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--base", default="yolo11n.pt")
    args = ap.parse_args()
    t0 = time.time()
    try:
        ds = Path(args.dataset)
        if not ds.exists():
            raise RuntimeError("数据集目录不存在")
        classes, items = load_dataset(ds)
        n_labeled = sum(1 for x in items if x["has_label"])
        msg = f"数据集 {ds.name}：{len(items)} 张图片，{n_labeled} 张有标注，{len(classes)} 类"
        emit({"type": "stage", "stage": "split", "text": msg})
        log("[data] " + msg)
        work, counts = export_yolo(ds.name, classes, items, args.imgsz)
        log(f"[data] train {counts['train']} / val {counts['val']} → {work}")

        device = args.device
        if device == "auto":
            try:
                import torch
                device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        stage_msg = f"开始训练：{args.name} · YOLO11n · {args.epochs} 轮 · imgsz {args.imgsz} · {device}"
        emit({"type": "stage", "stage": "train", "text": stage_msg})
        log("[train] " + stage_msg)

        from ultralytics import YOLO

        model = YOLO(args.base)

        def on_fit_epoch_end(trainer):
            m = getattr(trainer, "metrics", None) or {}

            def g(k):
                try:
                    return round(float(m.get(k, 0.0)), 4)
                except Exception:
                    return 0.0

            ev = {
                "type": "epoch",
                "epoch": min(int(trainer.epoch) + 1, int(trainer.epochs)),
                "epochs": int(trainer.epochs),
                "map50": g("metrics/mAP50(B)"),
                "map5095": g("metrics/mAP50-95(B)"),
            }
            emit(ev)
            log(f"[epoch {ev['epoch']}/{ev['epochs']}] mAP50 {ev['map50']:.3f} · mAP50-95 {ev['map5095']:.3f}")

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        run_name = args.id or "run"
        model.train(
            data=str(work / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, device=device, workers=0,
            project=str(ROOT / "data" / "yolo_runs"), name=run_name,
            exist_ok=True, plots=False, verbose=False,
        )
        m = getattr(model.trainer, "metrics", None) or {}

        def gv(k):
            try:
                return round(float(m.get(k, 0.0)), 4)
            except Exception:
                return 0.0

        metrics = {
            "map50": gv("metrics/mAP50(B)"),
            "map5095": gv("metrics/mAP50-95(B)"),
            "precision": gv("metrics/precision(B)"),
            "recall": gv("metrics/recall(B)"),
        }
        save_dir = Path(model.trainer.save_dir)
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
        meta = {
            "name": args.name or file_id,
            "task": "detect",
            "imgsz": args.imgsz,
            "classes": classes,
            "labels": classes,
            "metrics": metrics,
        }
        (MODELS / f"{file_id}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        dur = round(time.time() - t0, 1)
        log(f"[done] 模型已导出 → data/models/yolo/{file_id}.onnx（{dur}s）")
        emit({
            "type": "done", "modelId": file_id, "name": meta["name"], "imgsz": args.imgsz,
            "epochs": args.epochs, "classes": classes, "labels": classes,
            "metrics": metrics, "durationSec": dur,
        })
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
