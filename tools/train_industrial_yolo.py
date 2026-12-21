"""训练工业示例模型并导出到模型库：

1) 检测模型 industrial_v1：0=scratch（划痕）、1=workpiece（工件）
2) 分类模型 frontback_v1：front（正面）/ back（反面）

产出（data/models/yolo/，gitignore）：
  industrial_v1.onnx + industrial_v1.json
  frontback_v1.onnx + frontback_v1.json

前置：先运行 python tools/gen_industrial_dataset.py 生成数据集。
用法：python tools/train_industrial_yolo.py [--only detect|cls]
依赖：pip install ultralytics
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "yolo_dataset"
MODELS = ROOT / "data" / "models" / "yolo"
RUNS = ROOT / "data" / "yolo_runs"


def ordered_names(model, fallback):
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return [str(names[i]) for i in sorted(names)]
    if names:
        return [str(n) for n in names]
    return list(fallback)


def export_detect(weights: Path, imgsz: int) -> None:
    from ultralytics import YOLO

    m = YOLO(str(weights))
    classes = ordered_names(m, ["scratch", "workpiece"])
    out = m.export(format="onnx", imgsz=imgsz, opset=12, simplify=True,
                   dynamic=False, nms=False)
    MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, MODELS / "industrial_v1.onnx")
    label_map = {"scratch": "划痕", "workpiece": "工件"}
    meta = {
        "name": "工业检测 v1",
        "task": "detect",
        "imgsz": imgsz,
        "classes": classes,
        "labels": [label_map.get(c, c) for c in classes],
    }
    (MODELS / "industrial_v1.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("exported", MODELS / "industrial_v1.onnx", "classes", classes)


def export_cls(weights: Path, imgsz: int) -> None:
    from ultralytics import YOLO

    m = YOLO(str(weights))
    classes = ordered_names(m, ["front", "back"])
    out = m.export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False)
    MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, MODELS / "frontback_v1.onnx")
    label_map = {"front": "正面", "back": "反面"}
    meta = {
        "name": "正反面分类 v1",
        "task": "classify",
        "imgsz": imgsz,
        "classes": classes,
        "labels": [label_map.get(c, c) for c in classes],
    }
    (MODELS / "frontback_v1.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("exported", MODELS / "frontback_v1.onnx", "classes", classes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detect-epochs", type=int, default=30)
    ap.add_argument("--cls-epochs", type=int, default=25)
    ap.add_argument("--detect-imgsz", type=int, default=448)
    ap.add_argument("--cls-imgsz", type=int, default=224)
    ap.add_argument("--only", choices=["detect", "cls"], default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.only in (None, "detect"):
        m = YOLO("yolo11n.pt")
        m.train(data=str(DATASET / "detect" / "data.yaml"),
                epochs=args.detect_epochs, imgsz=args.detect_imgsz,
                batch=16, device="cpu", workers=0,
                project=str(RUNS), name="detect", exist_ok=True,
                plots=False, patience=12, verbose=True)
        best = RUNS / "detect" / "weights" / "best.pt"
        export_detect(best, args.detect_imgsz)

    if args.only in (None, "cls"):
        m = YOLO("yolo11n-cls.pt")
        m.train(data=str(DATASET / "cls"),
                epochs=args.cls_epochs, imgsz=args.cls_imgsz,
                batch=24, device="cpu", workers=0,
                project=str(RUNS), name="cls", exist_ok=True,
                plots=False, patience=12, verbose=True)
        best = RUNS / "cls" / "weights" / "best.pt"
        export_cls(best, args.cls_imgsz)

    print("done.")


if __name__ == "__main__":
    main()
