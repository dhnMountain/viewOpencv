"""下载 YOLO11n 目标检测示例所需的模型与样本图（供「生成示例 → YOLO 目标检测」使用）。

产物：
  data/models/yolo/yolo11n.onnx  官方 COCO 80 类检测模型（约 10.9MB）
  data/models/yolo/yolo11n.json  模型元数据（名称 / 输入尺寸 / 80 个类别名）
  frontend/public/samples/ex-yolo-scene.png  示例场景图（bus.jpg，已入库，缺失时才下载）

用法：python tools/fetch_yolo_demo.py
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "models" / "yolo"
SAMPLE_DIR = ROOT / "frontend" / "public" / "samples"

ONNX_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"
IMAGE_URL = "https://ultralytics.com/images/bus.jpg"

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    dest.write_bytes(data)
    print(f"downloaded {dest.name}: {len(data) / 1024 / 1024:.1f} MB")


def main() -> None:
    onnx = MODEL_DIR / "yolo11n.onnx"
    if onnx.exists() and onnx.stat().st_size > 1_000_000:
        print("model already exists:", onnx)
    else:
        fetch(ONNX_URL, onnx)

    meta = {
        "name": "YOLO11n (COCO)",
        "task": "detect",
        "imgsz": 640,
        "classes": COCO_NAMES,
    }
    (MODEL_DIR / "yolo11n.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("metadata written:", MODEL_DIR / "yolo11n.json")

    scene = SAMPLE_DIR / "ex-yolo-scene.png"
    if scene.exists():
        print("sample image already exists:", scene)
    else:
        tmp = MODEL_DIR / "_bus.jpg"
        fetch(IMAGE_URL, tmp)
        from PIL import Image
        Image.open(tmp).convert("RGB").save(scene)
        tmp.unlink()
        print("sample image written:", scene)

    print("\n完成。重启后端/应用后，在「生成示例」里选「YOLO 目标检测」即可。")


if __name__ == "__main__":
    main()
