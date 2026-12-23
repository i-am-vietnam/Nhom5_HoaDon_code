"""Quy ước MC-OCR gt_v2, chỉ tính thống kê khi chạy trực tiếp bằng -m."""
import argparse
from collections import Counter
from pathlib import Path
import re

from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl
from .review_audit import tone_style
from .text_utils import clean


def punctuation(value):
    if value is None:
        return None
    text = re.sub(r"\s+([.,:;)])", r"\1", value)
    # Giữ dấu phân cách giờ giữa hai chữ số, ví dụ 12:08:03.
    return re.sub(r"(?:(?<!\d):|:(?!\d)|;)\s*(?=[^\W_])",
                  lambda m: m[0][0] + " ", text)


def normalize(value):
    return tone_style(punctuation(value))


def statistics(records):
    counts = Counter()
    for record in records.values():
        for field in FIELDS:
            value = record["fields"][field]
            a = punctuation(value)
            b = tone_style(a)
            counts["R-a"] += value != a
            counts["R-b"] += clean(a) != clean(b)
            counts["total"] += value != b
    return dict(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    args = parser.parse_args(argv)
    for split, size in (("train", 924), ("val", 116), ("test", 115)):
        name = "gt_train.jsonl" if split == "train" else f"gt_{split}_v1.jsonl"
        records = load_jsonl(args.root/"data/gt"/name)
        if len(records) != size:
            raise ValueError(f"{split} cần {size} ảnh")
        print(split, len(records), statistics(records))


if __name__ == "__main__":
    main()
