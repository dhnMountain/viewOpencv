"""把 Ultralytics 训练得到的 best.pt 导出为 Vision Node 可用的 ONNX + 类别 sidecar。

用法（需先 pip install ultralytics）：
  python tools/yolo_export.py runs/detect/train/weights/best.pt --name my_model --labels "划痕,工件"
  python tools/yolo_export.py runs/classify/train/weights/best.pt --name my_cls --labels "正面,反面"

说明：
- 检测模型固定 dynamic=False、nms=False（Vision Node 用 OpenCV DNN 解码原始输出并做 NMS）
- 分类模型导出 [1, nc] 输出，sidecar 的 task 自动写 classify
- sidecar JSON（<name>.json）记录 task / imgsz / classes / labels，后端模型库读取
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="Ultralytics 训练产出的 .pt 权重")
    ap.add_argument("--imgsz", type=int, default=0, help="0 = 检测 640 / 分类 224")
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out", default="data/models/yolo")
    ap.add_argument("--name", default="", help="输出模型文件名（不含扩展名），默认用权重名")
    ap.add_argument("--labels", default="", help="可选中文显示名：映射写法 front=正面,back=反面（或按类别顺序的逗号列表）")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("缺少 ultralytics：请先执行 pip install ultralytics")

    model = YOLO(args.weights)
    task = getattr(model, "task", "detect") or "detect"
    imgsz = args.imgsz or (224 if task == "classify" else 640)

    kwargs = dict(format="onnx", imgsz=imgsz, opset=args.opset, simplify=True, dynamic=False)
    if task != "classify":
        kwargs["nms"] = False
    exported = model.export(**kwargs)

    src = Path(str(exported))
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = args.name or src.stem
    dst = outdir / f"{stem}.onnx"
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)

    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    classes = [str(names[i]) for i in sorted(names)]
    labels = []
    if args.labels:
        if "=" in args.labels:
            mp = {}
            for part in args.labels.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    mp[k.strip()] = v.strip()
            labels = [mp.get(c, c) for c in classes]
        else:
            labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    meta = {"name": stem, "task": "classify" if task == "classify" else "detect",
            "imgsz": imgsz, "classes": classes}
    if labels:
        meta["labels"] = labels
    (outdir / f"{stem}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported: {dst}")
    print(f"classes({len(classes)}): {', '.join(classes[:8])}{' ...' if len(classes) > 8 else ''}")
    print("重启后端/应用后即可在模型下拉里选择该模型。")


if __name__ == "__main__":
    main()
