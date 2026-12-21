"""Lọc trùng và phân công. Không dùng dự đoán B/C để quyết định nhóm."""
import csv
import hashlib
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


def file_md5(path):
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fingerprint(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, :-1] > small[:, 1:]
    return int("".join("1" if v else "0" for v in bits.flat), 2)


def transaction(record):
    norm = normalize(record)
    return norm["date"], norm["total_cost_vnd"], (norm["seller"] or "").casefold()


def compare_sale(left, right, *, reference=False):
    day, amount, seller = left
    other_day, other_amount, other_seller = right
    same_day = day is not None and day == other_day
    same_sale = same_day and amount is not None and amount == other_amount
    cer = None
    if same_sale and seller and other_seller:
        # Nội bộ dùng mẫu số đối xứng. Với MC-OCR dùng độ dài tên chuẩn.
        length = len(other_seller) if reference else max(len(seller), len(other_seller))
        cer = Levenshtein.distance(seller, other_seller) / length
    return same_day, same_sale, cer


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
    edges, rows = [], []
    for a, b in combinations(sorted(items), 2):
        distance = (items[a]["raw_hash"] ^ items[b]["raw_hash"]).bit_count()
        same_md5 = bool(items[a].get("md5")) and items[a]["md5"] == items[b].get("md5")
        _, _, cer = compare_sale(sales[a], sales[b])
        certain = same_md5 or (cer is not None and cer <= .3)
        if certain:
            edges.append((a, b))
        if certain or distance <= 2:
            rows.append(("loai_chac_chan" if certain else "nghi_trung", a, b, distance, int(same_md5), cer))
    keep = {}
    for group in components(items, edges):
        best = min(group, key=lambda k: (-items[k]["sharpness"], k))
        keep.update(dict.fromkeys(group, best))
    csv_new(dest / "trung_noi_bo.csv",
            ["loai", "anh_1", "anh_2", "hamming", "cung_md5", "cer_cung_ngay_tien",
             "net_1", "net_2", "giu_1", "giu_2"],
            ((kind, a, b, d, md5, cer, items[a]["sharpness"], items[b]["sharpness"], keep[a], keep[b])
             for kind, a, b, d, md5, cer in rows))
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
            path = root / "data/images_pre" / key
            yield key, fingerprint(read_image(path)), transaction(record), file_md5(path)


def external(keys, items, predictions, reference, dest):
    sales = {k: transaction(predictions[k]) for k in keys}
    matches, excluded = defaultdict(list), set()
    for ref, code, sale, *digest in reference:
        ref_md5 = digest[0] if digest else None
        for k in keys:
            distance = (items[k]["pre_hash"] ^ code).bit_count()
            same_day, same_sale, cer = compare_sale(sales[k], sale, reference=True)
            same_md5 = bool(ref_md5) and items[k].get("pre_md5") == ref_md5
            certain = same_md5 or (cer is not None and cer <= .5)
            if certain:
                excluded.add(k)
            if certain or distance <= 6:
                kind = "loai_chac_chan" if certain else "nghi_trung_mcocr"
                matches[k].append((distance, ref, kind, int(same_day), int(same_sale), cer, int(same_md5)))
    # Quyết định trên toàn bộ MC-OCR trước khi giới hạn ba dòng gần nhất.
    csv_new(dest / "trung_mcocr.csv",
            ["image_id", "thu_muc", "bi_loai", "hamming", "mcocr_id", "loai", "cung_ngay",
             "cung_ngay_tien", "cer_seller", "cung_md5"],
            ((k, items[k]["folder"], int(k in excluded), *row)
             for k in sorted(matches) for row in sorted(matches[k])[:3]))
    return sorted(set(keys)-excluded)


def review_pairs(dest):
    """Đếm ảnh giữ lại theo từng bước, không đếm lặp khi một ảnh có nhiều cặp."""
    local, mc = defaultdict(set), defaultdict(list)
    with (dest / "trung_noi_bo.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a, b = row["giu_1"], row["giu_2"]
            if row["loai"] == "nghi_trung" and a != b:
                local[a].add(b)
                local[b].add(a)
    with (dest / "trung_mcocr.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["bi_loai"] == "0" and row["loai"] == "nghi_trung_mcocr":
                mc[row["image_id"]].append(row["mcocr_id"])
    return local, mc


def waves(assignments):
    counts = Counter()
    result = {}
    for key, (_, owner) in assignments.items():
        counts[owner] += 1
        result[key] = 1 if counts[owner] <= 75 else 2
    return result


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
