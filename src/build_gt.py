"""Đo cách ghép dòng trên train, tạo JSONL và ảnh kiểm tra nhãn chuẩn."""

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


def transformed_boxes(row, matrix):
    boxes = []
    for box in row["boxes"]:
        polygon = transform_polygon(box["polygon"], matrix).tolist()
        x, y = zip(*polygon)
        boxes.append(dict(box, polygon=polygon, bbox=[min(x), min(y), max(x), max(y)]))
    return boxes


def center(metadata):
    return tuple(value / 2 for value in metadata["output_size"])


def compare(train, boxes, transforms):
    differences = []
    crgek = None
    for key in train:
        plain = fields_for(boxes[key])
        aligned = fields_for(boxes[key], deskew=True, image_center=center(transforms[key]))
        changes = {field: (plain[field], aligned[field]) for field in FIELDS if plain[field] != aligned[field]}
        if changes:
            differences.append((key, changes))
        if key.endswith("crgek.jpg"):
            crgek = aligned["TIMESTAMP"]
    fraction = len(differences) / len(train)
    decision = fraction > 0.03
    report = [
        f"G6 sau tiền xử lý, tập train: {len(differences)}/{len(train)} ảnh khác chuỗi ({fraction:.2%}).",
        f"Chốt {'(b) với GT/A có quad, (a) với B' if decision else '(a) cho GT/A/B'}.",
        f"crgek TIMESTAMP với (b): {crgek!r}",
        "Ví dụ khác chuỗi (tối đa 5 ảnh):",
    ]
    for key, changes in differences[:5]:
        report.append(f"- {key}")
        report.extend(f"  {field}: (a)={plain!r} | (b)={aligned!r}"
                      for field, (plain, aligned) in changes.items())
    if not differences:
        report.append("- Không có ví dụ khác chuỗi trong tập train.")
    return decision, differences, report


def select_examples(train, transforms, seed=SEED):
    rng = random.Random(seed)
    chosen = []
    for state, minimum in (("warped", 4), ("blocked", 2)):
        eligible = sorted(key for key in train if transforms[key]["status"] == state)
        if len(eligible) < minimum:
            raise ValueError(f"Ảnh kiểm tra cần {minimum} ảnh trạng thái {state}, chỉ có {len(eligible)}.")
        chosen.extend(rng.sample(eligible, minimum))
    chosen.extend(rng.sample(sorted(set(train) - set(chosen)), 12 - len(chosen)))
    rng.shuffle(chosen)
    return chosen


def contact_sheet(root, keys, records, boxes, transforms):
    half, height, header = 320, 336, 30
    width = 2 * half
    canvas = Image.new("RGB", (3 * width, 4 * (height + header) + 34), "#17212d")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"TRAIN | left: original  right: preprocessed + GT | seed {SEED}", fill="white")
    for index, (label, color) in enumerate(COLORS.items()):
        x = 790 + index * 140
        draw.rectangle((x, 9, x + 13, 22), fill=color)
        draw.text((x + 18, 9), label, fill="white")
    for index, key in enumerate(keys):
        x, y = index % 3 * width, 34 + index // 3 * (height + header)
        draw.text((x + 8, y + 7), f"{key} | {transforms[key]['status']}", fill="white")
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
                    overlay.rectangle((x0 * sx, y0 * sy, x1 * sx, y1 * sy), outline=COLORS[box["label"]], width=2)
            canvas.paste(photo, (x + side * half + (half - photo.width) // 2, y + header))
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=91)
    target = root / "results/check_gt" / CONTACT_NAME
    write_new(target, output.getvalue())
    return target


def run(root):
    data = root / "data"
    records = train_records(data / "raw")
    splits = load_splits(data / "splits", records)
    transforms = {}
    boxes = {}
    for key in records:
        transforms[key] = json.loads((data / "transforms" / f"{key}.json").read_text(encoding="utf-8"))
        if not (data / "images_pre" / key).is_file():
            raise FileNotFoundError(f"Thiếu ảnh tiền xử lý: {key}")
        boxes[key] = transformed_boxes(records[key], transforms[key]["matrix"])
    decision, differences, report = compare(splits["train"], boxes, transforms)
    policy = {"source_split": "train", "different": len(differences), "total": len(splits["train"]),
              "deskew_gt": decision, "deskew_a": decision, "deskew_b": False}
    write_new(root / "logs/join_policy.json", (json.dumps(policy, indent=2) + "\n").encode())
    # Sau khi chốt từ train, thống kê toàn bộ chỉ để mô tả, không đổi quyết định.
    remaining = [key for split in ("val", "test") for key in splits[split]]
    all_different = len(differences) + sum(
        fields_for(boxes[key]) != fields_for(boxes[key], deskew=True, image_center=center(transforms[key]))
        for key in remaining
    )
    report.append(f"Toàn bộ sau chốt (chỉ mô tả): {all_different}/{len(records)} ảnh "
                  f"({all_different / len(records):.2%}).")
    print("\n".join(report))
    write_new(root / "logs/join_compare_train.md", ("\n".join(report) + "\n").encode())
    for split, ids in splits.items():
        rows = [{"image_id": key, "fields": fields_for(boxes[key], deskew=decision,
                                                       image_center=center(transforms[key])),
                 "boxes": boxes[key], "quality": records[key]["quality"]} for key in ids]
        text = "\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows) + "\n"
        write_new(data / "gt" / f"gt_{split}.jsonl", text.encode())
        print(f"GT {split}: {len(rows)} ảnh")
    keys = select_examples(splits["train"], transforms)
    target = contact_sheet(root, keys, records, boxes, transforms)
    print(f"Ảnh kiểm tra: {target} | {dict(Counter(transforms[key]['status'] for key in keys))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().drive_root)


if __name__ == "__main__":
    main()
