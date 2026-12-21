"""Lọc trùng và phân công. Không dùng dự đoán B/C để quyết định nhóm."""
import csv
from collections import Counter, defaultdict
from io import StringIO
from itertools import combinations
import unicodedata

import cv2
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .evaluate import load_jsonl
from .normalize_business import normalize
from .prepare_data import write_new
from .preprocess import read_image
from .text_utils import clean

PEOPLE = ("Thành", "Hậu", "Ly", "Trà")


def csv_new(path, columns, rows):
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(columns)
    writer.writerows(rows)
    write_new(path, out.getvalue().encode("utf-8-sig"))


def fingerprint(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, :-1] > small[:, 1:]
    return int("".join("1" if v else "0" for v in bits.flat), 2)


def transaction(record):
    norm = normalize(record)
    if norm["date"] and norm["total_cost_vnd"] is not None:
        return norm["date"], norm["total_cost_vnd"]
    return None


def components(keys, edges):
    parent = {k: k for k in keys}

    def find(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in edges:
        parent[find(b)] = find(a)
    groups = defaultdict(list)
    for key in sorted(parent):
        groups[find(key)].append(key)
    return list(groups.values())


def internal(items, predictions, dest):
    sales = {k: transaction(predictions[k]) for k in items}
    names = {k: (normalize(predictions[k])["seller"] or "").casefold() for k in items}
    edges = []
    for a, b in combinations(sorted(items), 2):
        distance = (items[a]["raw_hash"] ^ items[b]["raw_hash"]).bit_count()
        cer = None
        if sales[a] and sales[a] == sales[b] and names[a] and names[b]:
            # Không có nhãn chuẩn ở hai phía. Chọn chuỗi dài hơn làm mẫu số đối xứng.
            cer = Levenshtein.normalized_distance(names[a], names[b])
        if distance <= 2 or (cer is not None and cer <= .3):
            edges.append((a, b, distance, cer))
    groups = components(items, ((a, b) for a, b, _, _ in edges))
    keep = {}
    for group in groups:
        best = min(group, key=lambda k: (-items[k]["sharpness"], k))
        keep.update(dict.fromkeys(group, best))
    csv_new(dest / "trung_noi_bo.csv",
            ["giu", "anh_1", "anh_2", "hamming", "cer_cung_ngay_tien", "net_1", "net_2"],
            ((keep[a], a, b, d, cer, items[a]["sharpness"], items[b]["sharpness"])
             for a, b, d, cer in edges))
    return sorted(set(keep.values()))


def mc_index(root):
    # Chỉ đối chiếu trùng. Không xuất nội dung nhãn hay dùng để gán nhãn mới.
    seen = set()
    for split, count in (("train", 924), ("val_v1", 116), ("test_v1", 115)):
        gt = load_jsonl(root / f"data/gt/gt_{split}.jsonl")
        if len(gt) != count or seen.intersection(gt):
            raise ValueError(f"Thiếu hoặc trùng ảnh MC-OCR trong {split}.")
        seen.update(gt)
        for key, record in gt.items():
            image = read_image(root / "data/images_pre" / key)
            yield key, fingerprint(image), transaction(record)


def external(keys, items, predictions, reference, dest):
    sales = {k: transaction(predictions[k]) for k in keys}
    matches, excluded = [], set()
    for ref, code, sale in reference:
        for k in keys:
            distance = (items[k]["pre_hash"] ^ code).bit_count()
            same = sale is not None and sale == sales[k]
            if distance <= 6 or same:
                excluded.add(k)
                matches.append((k, items[k]["folder"], ref, distance, int(same)))
    csv_new(dest / "trung_mcocr.csv", ["image_id", "thu_muc", "mcocr_id", "hamming", "cung_ngay_tien"], matches)
    return sorted(set(keys)-excluded)


def store_name(value):
    text = "".join(" " if unicodedata.category(c).startswith("P") else c
                   for c in (clean(value) or "").lower())
    return " ".join(text.split())


def assign(keys, items, predictions):
    names = {k: store_name(predictions[k]["fields"]["SELLER"]) for k in keys}
    edges = ((a, b) for a, b in combinations(sorted(keys), 2)
             if names[a] and names[b] and fuzz.ratio(names[a], names[b]) >= 85)
    groups = sorted(components(keys, edges), key=lambda g: (-len(g), g[0]))
    workload = Counter(dict.fromkeys(PEOPLE, 0))
    assignments = {}
    for i, group in enumerate(groups, 1):
        owner = min(PEOPLE, key=workload.get)
        workload[owner] += len(group)
        for k in group:
            assignments[k] = (f"CH{i:03}", owner, len(group))
    order = sorted(keys, key=lambda k: (items[k]["folder"] != "Tien_suu_tam", -assignments[k][2],
                                        assignments[k][0], k))
    return {k: assignments[k][:2] for k in order}, len(groups), dict(workload)
