"""Chuẩn hóa trường thô và xuất JSON/CSV nghiệp vụ sau khi chấm."""

import argparse
import csv
from datetime import date, time
from io import StringIO
import json
from pathlib import Path
import re
import unicodedata

from .config import DRIVE_ROOT, FIELDS

DATE = re.compile(r"(?<![\d/.-])(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?!\d|[/.-]\d)")
TIME = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])")
NUMBER = re.compile(r"(?<!\d)[-−+]?\d+(?:[.,]\d+)*")
TRIM = " \u200b\ufeff|_~*•;,:.!?\"'“”"


def tidy(value):
    return " ".join(unicodedata.normalize("NFC", value or "").split()).strip(TRIM) or None


def normalize_date(value):
    dates = set()
    for match in DATE.finditer(value):
        day, _, month, year = match.groups()
        try:
            dates.add(date(int(year) + (2000 if len(year) == 2 else 0), int(month), int(day)))
        except ValueError:
            return None
    return dates.pop().isoformat() if len(dates) == 1 else None


def normalize_time(value):
    for match in TIME.finditer(value):
        hour, minute, seconds = match.groups()
        try:
            return time(int(hour), int(minute), int(seconds or 0)).isoformat(timespec="minutes")
        except ValueError:
            continue
    return None


def normalize_amount(value):
    # Một dấu phân cách nghìn xuyên suốt. Phần lẻ chỉ được bỏ nếu là 00
    # và dùng dấu khác với dấu phân cách nghìn (nếu có).
    numbers = NUMBER.findall(value)
    if not numbers:
        return None
    token = numbers[-1]
    sign = -1 if token[0] in "-−" else 1
    token = token.lstrip("-−+")
    if re.fullmatch(r"(?:\d+|\d{1,3}(?P<sep>[.,])\d{3}(?:(?P=sep)\d{3})*)", token):
        return sign * int(re.sub(r"[.,]", "", token))
    if re.fullmatch(r"(?:\d+[.,]|\d{1,3}(?:,\d{3})+\.|\d{1,3}(?:\.\d{3})+,)00", token):
        return sign * int(re.sub(r"[.,]", "", token[:-3]))
    return None


def normalize(record):
    raw = {field: record["fields"].get(field) for field in FIELDS}
    timestamp, cost = tidy(raw["TIMESTAMP"]), tidy(raw["TOTAL_COST"])
    day = normalize_date(timestamp or "")
    hour = normalize_time(timestamp or "")
    amount = normalize_amount(cost or "")
    flags = []
    if timestamp and day is None:
        flags.append("date_ambiguous")
    if cost and amount is None:
        flags.append("amount_uncertain")
    return {"image_id": record["image_id"], "seller": tidy(raw["SELLER"]), "address": tidy(raw["ADDRESS"]),
            "date": day, "time": hour, "total_cost_vnd": amount, "raw": raw, "flags": flags}


def csv_content(rows):
    with StringIO(newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return target.getvalue().encode("utf-8-sig")


def export_contents(stem, rows):
    csv_rows = [{**row, "raw": json.dumps(row["raw"], ensure_ascii=False),
                 "flags": json.dumps(row["flags"])} for row in rows]
    return {
        stem.with_suffix(".json"): (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        stem.with_suffix(".csv"): csv_content(csv_rows),
    }


def main():
    from .evaluate import load_jsonl
    from .prepare_data import write_new

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, help="Mặc định exports/<tên tệp dự đoán không có đuôi>.")
    args = parser.parse_args()
    rows = [normalize(row) for row in load_jsonl(args.pred).values()]
    if not rows:
        parser.error("Tệp dự đoán rỗng.")
    stem = args.output_stem or args.drive_root / "exports" / args.pred.stem
    contents = export_contents(stem, rows)
    for path, content in contents.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3: {path}")
    for path, content in contents.items():
        write_new(path, content)
    print(f"BAO CAO | {len(rows)} ảnh | {' | '.join(map(str, contents))}")


if __name__ == "__main__":
    main()
