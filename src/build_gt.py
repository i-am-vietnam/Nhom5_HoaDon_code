"""Tạo JSONL và ảnh kiểm tra nhãn chuẩn theo cách ghép leader đã duyệt."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

from .config import DRIVE_ROOT, FIELDS, SEED
from .prepare_data import fields_for, load_splits, train_records, write_new
from .preprocess import transform_polygon

COLORS = dict(zip(FIELDS, ("#e63946", "#2878fa", "#1aa866", "#b15eff"), strict=True))
CONTACT_NAME = f"check_gt_train_seed{SEED}.jpg"
REVIEW_CASES = ("tffpu", "blbqm", "aisfu", "ufyxi", "kfxqd", "uagtj", "qozsl", "ztmap")


def transformed_boxes(row, matrix):
    boxes = []
    for box in row["boxes"]:
        polygon = transform_polygon(box["polygon"], matrix).tolist()
        x, y = zip(*polygon)
        boxes.append(dict(box, polygon=polygon, bbox=[min(x), min(y), max(x), max(y)]))
    return boxes


def center(metadata):
    return tuple(value / 2 for value in metadata["output_size"])


def select_examples(train, transforms, seed=SEED):
    rng = random.Random(seed)
    chosen = []
    for state, minimum in (("warped", 4), ("no_paper", 2)):
        eligible = sorted(key for key in train if transforms[key]["status"] == state)
        chosen.extend(rng.sample(eligible, min(minimum, len(eligible))))
    chosen.extend(rng.sample(sorted(set(train) - set(chosen)), 12 - len(chosen)))
    rng.shuffle(chosen)
    return chosen


def contact_sheet(root, keys, records, boxes, transforms, name=CONTACT_NAME, columns=3):
    half, height, header = 320, 336, 30
    width = 2 * half
    row_count = (len(keys) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, row_count * (height + header) + 34), "#17212d")
    draw = ImageDraw.Draw(canvas)
    selection = f"seed {SEED}" if name == CONTACT_NAME else "8 review cases + 4 lowest retained areas"
    draw.text((12, 10), f"TRAIN | left: original  right: preprocessed + GT | {selection}", fill="white")
    for index, (label, color) in enumerate(COLORS.items()):
        x = 600 + index * 140
        draw.rectangle((x, 9, x + 13, 22), fill=color)
        draw.text((x + 18, 9), label, fill="white")
    for index, key in enumerate(keys):
        x, y = index % columns * width, 34 + index // columns * (height + header)
        meta = transforms[key]
        draw.text((x + 8, y + 7), f"{key} | {meta.get('method', meta['status'])} | {meta['rotation']} deg", fill="white")
        for side, path in enumerate((records[key]["path"], root / "data/images_pre" / key)):
            with Image.open(path) as source:
                photo = source.convert("RGB")
            original_size = photo.size
            photo.thumbnail((half - 12, height - 10), Image.Resampling.LANCZOS)
            if side:
                overlay = ImageDraw.Draw(photo)
                sx, sy = photo.width / original_size[0], photo.height / original_size[1]
                for box in boxes[key]:
                    x0, y0, x1, y1 = box["bbox"]
                    if x1 > 0 and y1 > 0 and x0 < original_size[0] and y0 < original_size[1]:
                        overlay.rectangle((x0 * sx, y0 * sy, x1 * sx, y1 * sy), outline=COLORS[box["label"]], width=2)
            canvas.paste(photo, (x + side * half + (half - photo.width) // 2, y + header))
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=91)
    target = root / "results/check_gt" / name
    write_new(target, output.getvalue())
    return target


def run(root, output_root):
    data = root / "data"
    records = train_records(data / "raw")
    splits = load_splits(data / "splits", records)
    data = output_root / "data"
    transforms = {}
    boxes = {}
    for key in records:
        transforms[key] = json.loads((data / "transforms" / f"{key}.json").read_text(encoding="utf-8"))
        if not (data / "images_pre" / key).is_file():
            raise FileNotFoundError(f"Thiếu ảnh tiền xử lý: {key}")
        boxes[key] = transformed_boxes(records[key], transforms[key]["matrix"])
    policy = {"source_split": "train", "approved_revision": "g4_20261208T123055733394Z",
              "deskew_gt": True, "deskew_a": True, "deskew_b": False}
    write_new(output_root / "logs/join_policy.json", (json.dumps(policy, indent=2) + "\n").encode())
    print("Ghép dòng đã duyệt: (b) cho GT/A, (a) cho B.")
    for split, ids in splits.items():
        rows = [{"image_id": key, "fields": fields_for(boxes[key], deskew=policy["deskew_gt"],
                                                       image_center=center(transforms[key])),
                 "boxes": boxes[key], "quality": records[key]["quality"]} for key in ids]
        text = "\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows) + "\n"
        write_new(data / "gt" / f"gt_{split}.jsonl", text.encode())
        print(f"GT {split}: {len(rows)} ảnh")
    keys = select_examples(splits["train"], transforms)
    target = contact_sheet(output_root, keys, records, boxes, transforms)
    print(f"E | Ảnh kiểm tra 12 ảnh: {target} | {dict(Counter(transforms[key]['status'] for key in keys))}")
    train_by_suffix = {Path(key).stem[-5:]: key for key in splits["train"]}
    keys = [train_by_suffix[suffix] for suffix in REVIEW_CASES]
    worst = json.loads((output_root / "logs/crop_worst_train.json").read_text(encoding="utf-8"))
    additional = [box["image_id"] for box in worst if box["image_id"] not in keys][:4]
    keys.extend(additional)
    target = contact_sheet(output_root, keys, records, boxes, transforms, "check_gt_review_12.jpg")
    print(f"E | Ảnh review 8 ca chỉ định và 4 ảnh xếp thấp nhất còn lại: {target}")
    for key in keys:
        meta = transforms[key]
        print(f"  {key}: xoay {meta['rotation']}°, {meta.get('method', meta['status'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.drive_root, args.output_root)


if __name__ == "__main__":
    main()
