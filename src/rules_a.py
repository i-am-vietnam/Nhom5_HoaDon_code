"""Gán nguyên dòng OCR cho bốn trường của phương pháp A."""

import re
from statistics import mean

from rapidfuzz import fuzz, process

from .config import FIELDS
from .evaluate import without_diacritics
from .text_utils import clean, join_lines, vertical_overlap

DATE = re.compile(r"(?<!\d)\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}(?!\d)")
CLOCK = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3])\s*[:h.]\s*[0-5]\d(?!\d)")
TIME_KEY = re.compile(r"\b(?:ngay|gio|thoi\s+gian|time|date)\b")
TOTAL_KEYS = ("tong thanh toan", "tong tien thanh toan", "tong cong", "tong tien", "phai thanh toan", "phai t toan",
              "tong gia tri", "thanh toan", "grand total", "total", "tong", "cong")
EXCLUDED = ("tien khach", "khach tra", "tien mat", "tra lai", "giam", "chiet khau", "thua", "tien thoi", "tien nhan")
NEGATIVE_CUE = re.compile(r"\b(?:khach|tien mat|tra lai|giam|chiet khau|thua|thoi|tien nhan)\b")
AMOUNT = re.compile(r"(?<!\d)(?:\d{1,3}(?:[., ]\d{3})+|\d{4,})(?!\d)")
AMOUNT_ONLY = re.compile(r"\s*[:=]?\s*\d+(?:[., ]\d+)*(?:\s*(?:d|vnd|₫))?\s*")
ADDRESS = re.compile(r"\b(?:dia\s+chi|d/c|dc|duong|phuong|quan|tinh|huyen|thanh\s+pho|xa)\b|"
                     r"\b(?:p|q|tp)\s*\.|\bso\s+\d+\b")
HEADER_STOP = re.compile(r"\b(?:ma\s+so\s+thue|mst|sdt|dien\s+thoai|tel|hotline|hoa\s+don|"
                         r"receipt|invoice)\b|(?<!\d)(?:\+?84|0)(?:[ .-]*\d){8,11}(?!\d)")
ADDRESS_ROUND2 = re.compile(r"\b(?:vm\+|qnh\b|so\s*#|qh\b|kp\b|thon\b|hem\b)")
TIMESTAMP_PREFIX = re.compile(r"\b(?:ngay|thoi\s+gian|gio)\b")


def normalized(text):
    return clean(without_diacritics(text).lower()) or ""


def line_prefix(text):
    return " ".join(re.sub(r"[^a-z ]+", " ", re.split(r"\d", text, maxsplit=1)[0]).split())


def phrase(pattern):
    return re.compile(r"\b" + re.escape(pattern) + r"\b")


def bbox(quad):
    x, y = zip(*quad)
    return [min(x), min(y), max(x), max(y)]


def same_row(first, second):
    return vertical_overlap(*first["bbox"][1::2], *second["bbox"][1::2]) >= 0.5


def address_pattern(text):
    return ADDRESS.search(text) or ADDRESS_ROUND2.search(text)


def trim_timestamp(text):
    folded, offsets = [], []
    for index, char in enumerate(text):
        letters = without_diacritics(char).lower()
        folded.append(letters)
        offsets.extend([index] * len(letters))
    token = TIMESTAMP_PREFIX.search("".join(folded))
    return text[offsets[token.start()]:] if token and text[:offsets[token.start()]].strip() else text


def dictionary_seller(items, names, excluded):
    choices = tuple(names)
    matches = []
    for item in items:
        if item in excluded or HEADER_STOP.search(item["search"]):
            continue
        hit = process.extractOne(item["search"], choices, scorer=fuzz.ratio, score_cutoff=80)
        if hit is not None:
            matches.append((hit[1], item))
    return max(matches, key=lambda match: match[0])[1] if matches else None


def total_lines(lines, height, profile):
    positive = [phrase(key) for key in profile.get("priority", TOTAL_KEYS)]
    negative = [phrase(key) for key in profile.get("exclude", EXCLUDED)]
    usable = [line for line in lines if not any(rule.search(line["keyword"]) for rule in negative)]
    amounts = [line for line in usable if AMOUNT_ONLY.fullmatch(line["search"])]
    for rule in positive:
        keys = [line for line in usable if rule.search(line["keyword"])]
        if not keys:
            continue
        key = max(keys, key=lambda line: (bool(AMOUNT.search(line["search"])), line["y"] >= height / 2, line["y"]))
        if (AMOUNT.search(key["search"]) or re.search(r"\b\d+\s*(?:d|vnd|₫)?\s*$", key["search"])) and not DATE.search(key["search"]):
            return [key]
        right = [line for line in amounts if line["bbox"][0] >= key["bbox"][2] - 2 and same_row(key, line)]
        if right:
            return [key, min(right, key=lambda line: line["bbox"][0])]
        following = [line for line in lines if line["y"] > key["y"] and not same_row(key, line)]
        if following:
            first = following[0]
            gap = max(0, first["bbox"][1] - key["bbox"][3])
            line_height = key["bbox"][3] - key["bbox"][1]
            below = [line for line in amounts if same_row(first, line)]
            if below and gap <= max(2 * line_height, 0.04 * height):
                return [key, max(below, key=lambda line: line["bbox"][0])]
        return [key]
    bottom = [line for line in amounts if AMOUNT.search(line["search"]) and line["y"] >= height / 2]
    return bottom[-1:]


def assign_fields(lines, image_size, profile=None):
    width, height = image_size
    items = [dict(line, bbox=bbox(line["polygon"]), search=normalized(line["text"]))
             for line in lines if line["text"].strip()]
    for line in items:
        line["y"] = mean(line["bbox"][1::2])
        line["keyword"] = " ".join(re.sub(r"[^a-z0-9]+", " ", line["search"]).split())
    items.sort(key=lambda line: (line["y"], line["bbox"][0]))
    total = total_lines(items, height, profile or {})
    numeric = [line for line in items if line not in total and (DATE.search(line["search"]) or CLOCK.search(line["search"]))]
    time = numeric + [line for line in items if line not in total and TIME_KEY.search(line["search"])
                      and not re.search(r"\d", line["search"]) and any(same_row(line, other) for other in numeric)]
    round2 = profile is not None and "seller_dictionary" in profile
    seller = None
    if round2:
        seller = dictionary_seller(items, profile["seller_dictionary"], time + total)
        if seller is None:
            seller = next((line for line in items if line["y"] <= 0.25 * height and line not in time and line not in total
                           and not HEADER_STOP.search(line["search"]) and not address_pattern(line["search"])
                           and any(char.isalpha() for char in line["text"])), None)

    address = []
    for line in items:
        if line["y"] > 0.42 * height or HEADER_STOP.search(line["search"]):
            break
        if line is seller:
            continue
        if line in time or line in total:
            if address:
                break
            continue
        if address:
            previous = address[-1]["bbox"]
            gap = line["bbox"][1] - previous[3]
            if gap > max(1.5 * (previous[3] - previous[1]), 0.03 * height):
                break
        if address or (address_pattern(line["search"]) if round2 else ADDRESS.search(line["search"])):
            address.append(line)

    if not round2:
        seller = next((line for line in items if line["y"] <= 0.25 * height and line not in address
                       and line not in time and line not in total and not HEADER_STOP.search(line["search"])
                       and any(char.isalpha() for char in line["text"])), None)
    else:
        time = [dict(line, text=trim_timestamp(line["text"])) for line in time]
    groups = dict(zip(FIELDS, ([seller] if seller else [], address, time, total), strict=True))
    fields = {field: join_lines(group, quad=[line["polygon"] for line in group], image_center=(width / 2, height / 2))
              for field, group in groups.items()}
    boxes = [{"label": field, "bbox": line["bbox"], "polygon": line["polygon"], "text": line["text"], "conf": line["score"]}
             for field, group in groups.items() for line in group]
    return fields, boxes
