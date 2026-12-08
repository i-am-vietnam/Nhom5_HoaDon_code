"""Chuyển bbox GT của train/val sang định dạng YOLOv8."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import random

from PIL import Image, ImageDraw
import yaml

from .config import DRIVE_ROOT, LABEL2ID, SEED
from .evaluate import load_jsonl
from .prepare_data import write_new

COLORS = ("#ef4444", "#3b82f6", "#22c55e", "#a855f7")


def to_yolo(box, width, height):
    label = LABEL2ID[box["label"]]
    x1, y1, x2, y2 = box["bbox"]
    x1, x2 = (min(width, max(0, value)) for value in (x1, x2))
    y1, y2 = (min(height, max(0, value)) for value in (y1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return label, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height


def dataset_yaml(directory):
    config = {"path": directory.as_posix(), "train": "images/train", "val": "images/val",
              "names": {number: field for field, number in LABEL2ID.items()}}
    return yaml.safe_dump(config, sort_keys=False).encode()


def draw_check(path, image, labels):
    image = image.convert("RGB")
    image.thumbnail((960, 960), Image.Resampling.LANCZOS)
    w, h = image.size
    draw = ImageDraw.Draw(image)
    names = {number: field for field, number in LABEL2ID.items()}
    for label, x, y, bw, bh in labels:
        left, top = (x - bw / 2) * w, (y - bh / 2) * h
        draw.rectangle((left, top, (x + bw / 2) * w, (y + bh / 2) * h), outline=COLORS[label], width=3)
        draw.text((left + 2, max(0, top - 12)), names[label], fill=COLORS[label], stroke_width=1, stroke_fill="black")
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    write_new(path, output.getvalue())


def convert(root):
    data = root / "data"
    yolo = data / "yolo"
    output = root / "results/check_yolo"
    for split in ("train", "val"):
        gt = load_jsonl(data / "gt" / f"gt_{split}.jsonl")
        approved = (data / "splits" / f"{split}.txt").read_text(encoding="utf-8-sig").split()
        if list(gt) != approved:
            raise ValueError(f"GT {split} khác splits/{split}.txt")
        chosen = set(random.Random(SEED).sample(approved, min(10, len(approved)))) if split == "train" else set()
        counts = Counter()
        skipped = 0
        stems = set()
        for key, row in gt.items():
            if Path(key).name != key or Path(key).stem.casefold() in stems:
                raise ValueError(f"Tên ảnh không hợp lệ hoặc trùng tên nhãn YOLO: {key}")
            stems.add(Path(key).stem.casefold())
            source = data / "images_pre" / key
            with Image.open(source) as image:
                labels = []
                for box in row["boxes"]:
                    label = to_yolo(box, *image.size)
                    if label is None:
                        skipped += 1
                    else:
                        labels.append(label)
                        counts[box["label"]] += 1
                if key in chosen:
                    draw_check(output / f"{Path(key).stem}.jpg", image, labels)
            text = "".join(f"{label} {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n" for label, x, y, w, h in labels)
            write_new(yolo / "labels" / split / f"{Path(key).stem}.txt", text.encode())
            write_new(yolo / "images" / split / key, source.read_bytes())
        print(f"YOLO {split}: {len(gt)} ảnh; số hộp {dict(counts)}; {skipped} hộp ngoài ảnh hoặc rỗng.")
    write_new(yolo / "data.yaml", dataset_yaml(yolo))
    print(f"YAML: {yolo / 'data.yaml'}. Ảnh kiểm tra (seed {SEED}): {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    convert(parser.parse_args().drive_root)


if __name__ == "__main__":
    main()
