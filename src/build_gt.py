"""Đo cách ghép dòng trên train, tạo JSONL và ảnh kiểm tra nhãn chuẩn."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

from .config import DRIVE_ROOT, FIELDS, SEED
from .prepare_data import TOTAL_GROUPS, classify_total, fields_for, load_splits, train_records, write_new
from .preprocess import transform_polygon

COLORS = dict(zip(FIELDS, ("#e63946", "#2878fa", "#1aa866", "#b15eff"), strict=True))
CONTACT_NAME = f"check_gt_train_seed{SEED}.jpg"
REVIEW_CASES = ("uagtj", "udhjy", "ztmap", "lisnd", "qozsl", "ahfqj", "aisfu", "aedmq")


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
    samples = []
    named_examples = []
    counts = Counter()
    for key in train:
        lines = [box["text"] for box in boxes[key] if box["label"] == "TOTAL_COST"]
        eligible = classify_total(lines) == TOTAL_GROUPS[0]
        short_id = Path(key).stem[-5:]
        field = "TIMESTAMP" if short_id == "crgek" else "TOTAL_COST"
        named = short_id in {"aqosh", "crgek", "dnwxv"}
        if not eligible and not named:
            continue
        plain = fields_for(boxes[key])
        aligned = fields_for(boxes[key], deskew=True, image_center=center(transforms[key]))
        if eligible:
            a, b = plain["TOTAL_COST"], aligned["TOTAL_COST"]
            bad_a, bad_b = a[0].isdigit(), b[0].isdigit()
            counts.update(a=int(bad_a), b=int(bad_b), total=1)
            samples.append((bad_a == bad_b, a == b, key, a, b))
        if named:
            named_examples.append(f"- {key} {field}: (a)={plain[field]!r} | (b)={aligned[field]!r}")
    gap = (counts['a'] - counts['b']) / counts['total'] if counts['total'] else 0.0
    decision = counts['a'] > counts['b'] and 100 * (counts['a'] - counts['b']) >= counts['total']
    report = [
        f"D | Train: {counts['total']} ảnh TOTAL_COST có dòng từ khóa và dòng số riêng. "
        f"Bắt đầu bằng số: (a)={counts['a']}, (b)={counts['b']}; chênh (a)-(b)={gap:.2%} số ảnh.",
        f"Chốt {'(b) với GT/A có quad, (a) với B' if decision else '(a) cho GT/A/B'}.",
        "Ví dụ TOTAL_COST, ưu tiên các ca đổi kết quả bắt đầu bằng số:",
    ]
    report.extend(f"- {key}: (a)={plain!r} | (b)={aligned!r}"
                  for _, _, key, plain, aligned in sorted(samples)[:5])
    report.extend(["Ca leader yêu cầu kiểm tra lại trên train:", *named_examples])
    return decision, counts, report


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
    draw.text((12, 10), f"TRAIN | left: original  right: preprocessed + GT | seed {SEED}", fill="white")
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
    decision, counts, report = compare(splits["train"], boxes, transforms)
    policy = {"source_split": "train", "digit_first": dict(counts),
              "deskew_gt": decision, "deskew_a": decision, "deskew_b": False}
    write_new(output_root / "logs/join_policy.json", (json.dumps(policy, indent=2) + "\n").encode())
    print("\n".join(report))
    write_new(output_root / "logs/join_compare_train.md", ("\n".join(report) + "\n").encode())
    for split, ids in splits.items():
        rows = [{"image_id": key, "fields": fields_for(boxes[key], deskew=decision,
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
    target = contact_sheet(output_root, keys, records, boxes, transforms, "check_gt_review_8.jpg", columns=2)
    print(f"E | Ảnh kiểm tra 8 ca cũ: {target}")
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
