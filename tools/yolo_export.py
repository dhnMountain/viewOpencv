"""把 Ultralytics 训练得到的 best.pt 导出为 Vision Node 可用的 ONNX + 类别 sidecar。

用法（需先 pip install ultralytics）：
  python tools/yolo_export.py runs/detect/train/weights/best.pt
  python tools/yolo_export.py best.pt --imgsz 640 --opset 12 --out data/models/yolo

导出参数固定 dynamic=False、nms=False：Vision Node 用 OpenCV DNN 直接解码
[1, 4+nc, N] 原始输出并做 NMS；端到端/动态形状模型不兼容。
侧车 JSON（<name>.json）记录名称、输入尺寸与类别表，后端模型库读取它显示中文/类名。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="Ultralytics 训练产出的 .pt 权重")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out", default="data/models/yolo")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("缺少 ultralytics：请先执行 pip install ultralytics")

    model = YOLO(args.weights)
    exported = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                            simplify=True, dynamic=False, nms=False)
    src = Path(str(exported))
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    dst = outdir / src.name
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)

    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    classes = [names[i] for i in sorted(names)]
    meta = {
        "name": dst.stem,
        "task": "detect",
        "imgsz": args.imgsz,
        "classes": classes,
    }
    (outdir / (dst.stem + ".json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported: {dst}")
    print(f"classes({len(classes)}): {', '.join(classes[:8])}{' ...' if len(classes) > 8 else ''}")
    print("重启后端/应用后即可在模型下拉里选择该模型。")


if __name__ == "__main__":
    main()
