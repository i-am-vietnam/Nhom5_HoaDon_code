"""Gán nguyên dòng OCR cho bốn trường của phương pháp A."""

import re
from statistics import mean

from .config import FIELDS
from .evaluate import without_diacritics
from .text_utils import join_lines, vertical_overlap

DATE = re.compile(r"(?<!\d)\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}(?!\d)")
CLOCK = re.compile(r"\b(?:[01]?\d|2[0-3])\s*:\s*[0-5]\d\b")
TIME_KEY = re.compile(r"\b(?:ngay|gio(?:\s+(?:vao|ra|in))?|thoi\s+gian|time|date)\b")
TOTAL_KEY = re.compile(r"\b(?:tong(?:\s+(?:tien|cong|thanh\s+toan))?|thanh\s+toan|total|cong)\b")
EXCLUDE_COST = re.compile(r"\b(?:tien\s+(?:khach|thua|thoi|mat)|giam\s+gia|chiet\s+khau)\b")
AMOUNT = re.compile(r"(?<!\d)(?:\d{1,3}(?:[., ]\d{3})+|\d{4,})(?!\d)")
AMOUNT_ONLY = re.compile(r"\s*[:=]?\s*\d+(?:[., ]\d+)*(?:\s*(?:d|vnd|₫))?\s*")
ADDRESS = re.compile(r"\b(?:dia\s+chi|d/c|dc|duong|phuong|quan|tinh|huyen|thanh\s+pho|xa)\b|"
                     r"\b(?:p|q|tp)\s*\.|\bso\s+\d+\b")
NOT_SELLER = re.compile(r"\b(?:m[aã]\s+so\s+thue|mst|sdt|dien\s+thoai|tel|hotline|hoa\s+don|"
                        r"receipt|invoice|phieu|ma\s+hd|so\s+hd|website)\b|https?://|\b\d{7,}\b")


def bbox(quad):
    x, y = zip(*quad)
    return [min(x), min(y), max(x), max(y)]


def assign_fields(lines, image_size):
    width, height = image_size
    candidates = [dict(line, bbox=bbox(line["polygon"]), search=without_diacritics(line["text"]).casefold())
                  for line in lines if line["text"].strip()]
    candidates.sort(key=lambda item: (mean(item["bbox"][1::2]), item["bbox"][0]))

    def ypos(line):
        return mean(line["bbox"][1::2]) / height

    def has_amount(line):
        text = line["search"]
        return AMOUNT.search(text) or AMOUNT_ONLY.fullmatch(text)

    eligible_cost = [line for line in candidates if not EXCLUDE_COST.search(line["search"])
                     and not DATE.search(line["search"]) and not CLOCK.search(line["search"])]
    keys = [line for line in eligible_cost if TOTAL_KEY.search(line["search"])]
    amounts = [line for line in eligible_cost if AMOUNT_ONLY.fullmatch(line["search"])]
    total = []
    if keys:
        key = max(keys, key=lambda line: (bool(has_amount(line)), ypos(line) >= 0.5, ypos(line)))
        total.append(key)
        if not has_amount(key):
            _, top, _, bottom = key["bbox"]
            nearby = [line for line in amounts if abs(ypos(line) - ypos(key)) <= 0.08]
            if nearby:
                total.append(min(nearby, key=lambda line: (
                    -vertical_overlap(top, bottom, line["bbox"][1], line["bbox"][3]),
                    abs(ypos(line) - ypos(key)), -line["bbox"][0])))
    else:
        bottom_amounts = [line for line in amounts if AMOUNT.search(line["search"]) and ypos(line) >= 0.5]
        if bottom_amounts:
            total.append(bottom_amounts[-1])
    time = [line for line in candidates if line not in total and
            (DATE.search(line["search"]) or CLOCK.search(line["search"]) or TIME_KEY.search(line["search"]))]
    address = [line for line in candidates if ypos(line) <= 0.40 and line not in total and line not in time
               and ADDRESS.search(line["search"])]
    header = [line for line in candidates[:8] if ypos(line) <= 0.35 and line not in total and line not in time
              and line not in address and not NOT_SELLER.search(line["search"])
              and sum(char.isalpha() for char in line["text"]) >= 3]
    seller = sorted(header[:4], key=lambda line: not line["text"].isupper())[:2]
    groups = dict(zip(FIELDS, (seller, address, time, total), strict=True))
    fields = {label: join_lines(items, quad=[line["polygon"] for line in items], image_center=(width / 2, height / 2))
              for label, items in groups.items()}
    boxes = [{"label": field, "bbox": line["bbox"], "polygon": line["polygon"],
              "text": line["text"], "conf": line["score"]}
             for field, items in groups.items() for line in items]
    return fields, boxes
