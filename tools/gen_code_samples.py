"""生成读码识别示例：QR + EAN-13 条码场景。

OpenCV barcode::BarcodeDetector 支持 EAN-8/EAN-13/UPC-A/UPC-E；
Code128/Code39/DataMatrix 需要外部解码器（如 ZXing），不在当前 v1 范围。
依赖（仅开发期样本生成）：pip install qrcode[pil] python-barcode
输出：frontend/public/samples/ex-coderead-scene.png
"""
from pathlib import Path

import qrcode
from barcode import EAN13
from barcode.writer import ImageWriter
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "frontend" / "public" / "samples"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 640, 400
scene = Image.new("RGB", (W, H), (245, 245, 245))
d = ImageDraw.Draw(scene)
d.rectangle([20, 20, W - 21, H - 21], outline=(40, 40, 40), width=2)

# QR：SN-0001
qr = qrcode.make("SN-0001").convert("RGB").resize((170, 170), Image.NEAREST)
scene.paste(qr, (50, 90))

# EAN-13：5901234123457（OpenCV BarcodeDetector 支持）
bc = EAN13("590123412345", writer=ImageWriter()).render()
scale = 110.0 / bc.height
bc = bc.resize((max(1, round(bc.width * scale)), 110), Image.LANCZOS)
scene.paste(bc, (270, 120))

d.text((60, 300), "QR: SN-0001", fill=(30, 30, 30))
d.text((290, 250), "EAN13: 5901234123457", fill=(30, 30, 30))

path = OUT / "ex-coderead-scene.png"
scene.save(path)
print("saved", path)
