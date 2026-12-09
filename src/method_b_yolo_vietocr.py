"""Suy luận YOLOv8, đọc các vùng bằng VietOCR và ghép dòng theo trục ngang."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback
from urllib.request import urlopen

import cv2
from PIL import Image

from .config import DRIVE_ROOT, FIELDS, LABEL2ID
from .prepare_data import write_new
from .preprocess import read_image
from .text_utils import join_lines

CONFIG_URL = "https://raw.githubusercontent.com/pbcquoc/vietocr/54e8a77b2a/config/"
WEIGHTS_URL = "https://github.com/pbcquoc/vietocr/releases/download/v0.3.2/vgg-transformer.pth"
WEIGHTS_SHA256 = "380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59"


def cache_file(path, url, sha256=None):
    if not path.exists():
        with TemporaryDirectory() as temp:
            downloaded = Path(temp) / path.name
            with urlopen(url, timeout=60) as response, downloaded.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            content = downloaded.read_bytes()
            if sha256 and hashlib.sha256(content).hexdigest() != sha256:
                raise ValueError(f"Sai SHA-256 tệp tải từ {url}")
            write_new(path, content)
    if sha256:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError(f"Sai SHA-256 trọng số cache tại {path}")
    return path


def make_reader(cache):
    import torch
    import yaml
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
    from vietocr.tool.translate import build_model

    class SafePredictor(Predictor):
        def __init__(self):
            base = cache_file(cache / "vietocr-base.yml", CONFIG_URL + "base.yml")
            variant = cache_file(cache / "vietocr-vgg-transformer.yml", CONFIG_URL + "vgg-transformer.yml")
            weights = cache_file(cache / "vietocr-vgg-transformer.pth", WEIGHTS_URL, WEIGHTS_SHA256)
            config = Cfg({**yaml.safe_load(base.read_text(encoding="utf-8")),
                          **yaml.safe_load(variant.read_text(encoding="utf-8"))})
            config["cnn"]["pretrained"] = False
            config["device"] = "cuda:0"
            self.config = config
            self.device = config["device"]
            self.model, self.vocab = build_model(config)
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.model.eval()

    return SafePredictor()


def crop_boxes(image, detections, margin, *, vertical_margin=None, scale_horizontal=False):
    width, height = image.size
    boxes, crops = [], []
    for coords, field_id, confidence in detections:
        x1, y1, x2, y2 = coords
        x1, x2 = (max(0, min(width, value)) for value in (x1, x2))
        y1, y2 = (max(0, min(height, value)) for value in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Hộp YOLO rỗng sau khi giới hạn theo ảnh: {coords}")
        horizontal = margin * (y2 - y1) if scale_horizontal else margin
        vertical = margin if vertical_margin is None else vertical_margin
        region = (max(0, math.floor(x1 - horizontal)), max(0, math.floor(y1 - vertical)),
                  min(width, math.ceil(x2 + horizontal)), min(height, math.ceil(y2 + vertical)))
        crops.append(image.crop(region))
        boxes.append({"label": FIELDS[field_id], "bbox": [x1, y1, x2, y2], "conf": confidence})
    return boxes, crops


def detect(image, detector, conf, imgsz):
    detections = detector.predict(image, conf=conf, imgsz=imgsz, device=0, verbose=False)[0].boxes
    return list(zip(detections.xyxy.cpu().tolist(), detections.cls.int().cpu().tolist(),
                    detections.conf.cpu().tolist(), strict=True))


def recognize_regions(image, reader, detections, margin, *, observe=None, vertical_margin=None, scale_horizontal=False):
    if not detections:
        return []
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    boxes, crops = crop_boxes(rgb, detections, margin, vertical_margin=vertical_margin,
                             scale_horizontal=scale_horizontal)
    for box, text in zip(boxes, reader.predict_batch(crops), strict=True):
        box["text"] = text
    if observe is not None:
        observe(boxes, crops)
    return boxes


def join_detections(boxes):
    return {field: join_lines([box for box in boxes if box["label"] == field]) for field in FIELDS}


def infer(path, detector, reader, conf, margin, imgsz, *, vertical_margin=None):
    image = read_image(path)
    detections = detect(image, detector, conf, imgsz)
    if not detections:
        return dict.fromkeys(FIELDS), []
    boxes = recognize_regions(image, reader, detections, margin, vertical_margin=vertical_margin)
    return join_detections(boxes), boxes


def run(root, split, weights, output, conf, margin, imgsz):
    import torch
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint YOLO: {weights}")
    if not torch.cuda.is_available():
        raise RuntimeError("Phương pháp B cần GPU CUDA để đo theo mục 8.5.")
    ids = (root / "data/splits" / f"{split}.txt").read_text(encoding="utf-8-sig").split()
    if not ids or len(set(ids)) != len(ids) or any(Path(key).name != key for key in ids):
        raise ValueError(f"Danh sách {split} rỗng, trùng hoặc có ID không đúng định dạng.")
    detector = YOLO(str(weights))
    if detector.names != {index: label for label, index in LABEL2ID.items()}:
        raise ValueError(f"Thứ tự lớp trong checkpoint không khớp repo: {detector.names}")
    size = imgsz or (detector.ckpt or {}).get("train_args", {}).get("imgsz", 960)
    reader = make_reader(root / "cache/torch")
    source = root / "data/images_pre"

    @torch.inference_mode()
    def predict(key):
        return infer(source / key, detector, reader, conf, margin, size)

    print(f"B | GPU={torch.cuda.get_device_name(0)} | imgsz={size} | conf={conf} | lề={margin}px")
    for key in ids[:10]:
        try:
            predict(key)
        except Exception:
            print(f"Lỗi làm nóng phương pháp B: {key}", flush=True)
            traceback.print_exc()
    rows = []
    for key in ids:
        torch.cuda.synchronize()
        start = perf_counter()
        error = None
        try:
            fields, boxes = predict(key)
        except Exception as exc:
            print(f"Lỗi phương pháp B: {key}", flush=True)
            traceback.print_exc()
            fields, boxes, error = dict.fromkeys(FIELDS), [], f"{type(exc).__name__}: {exc}"
        torch.cuda.synchronize()
        rows.append({"image_id": key, "method": "B", "fields": fields, "boxes": boxes,
                     "latency_ms": (perf_counter() - start) * 1000, "error": error})
    data = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    write_new(output, data.encode("utf-8"))
    print(f"BAO CAO | B {split}: {len(rows)} ảnh; {sum(row['error'] is not None for row in rows)} lỗi; {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--margin", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--imgsz", type=int, choices=(640, 960))
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf phải lớn hơn 0 và không vượt 1.")
    root = args.drive_root
    run(root, args.split, args.weights or root / "models/yolo/best.pt",
        args.output or root / "preds" / f"B_{args.split}.jsonl", args.conf, args.margin, args.imgsz)


if __name__ == "__main__":
    main()
