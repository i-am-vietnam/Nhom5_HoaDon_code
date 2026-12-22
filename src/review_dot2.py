"""Rà nhãn đợt 2 cho lượt học đầy đủ, giữ bản chốt để đối chiếu lượt thử."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .build_dot2 import AUDIT, LOG, TRAIN
from .build_gt_moi import json_bytes
from .config import DRIVE_ROOT
from .evaluate import load_jsonl
from .moi_filter import csv_new, store_name
from .test_v21 import digest, shop_counts
from .text_utils import clean

BAD = "data/moi/loai_tru_dot2_nhan_hong.csv"
PENDING = "data/moi/kiem_lai_dot2_c21.csv"


def large_chain(seller):
    name = store_name(seller)
    return bool(re.search(r"\b(?:ph[uú]c long|co ?op(?:food|mart|xtra)?|hako|circle ?k)\b", name))


def review(rows, warnings):
    identical = set(warnings.get("trung_C21_ca_4", []))
    distribution = Counter()
    invalid, pending, kept = {}, [], {}
    for key, row in rows.items():
        fields = row["fields"]
        bad = [f for f in ("TIMESTAMP", "TOTAL_COST")
               if clean(fields[f]) and not re.search(r"\d", fields[f])]
        if bad:
            invalid[key] = bad
        if key in identical:
            seller = clean(fields["SELLER"])
            distribution[seller or "(trống)"] += 1
            if not large_chain(seller):
                pending.append(key)
                continue
        if not bad:
            kept[key] = row
    if not kept:
        raise ValueError("Không còn ảnh huấn luyện đợt 2.")
    info = dict(sellers=dict(distribution), invalid=invalid, pending=sorted(pending),
                removed=len(rows)-len(kept), full_sha256=sha256(json_bytes(kept)).hexdigest())
    return kept, info


def full_rows(rows, report):
    kept, info = review(rows, report["warnings"])
    if info != report.get("review") or len(kept) != report["train"]:
        raise ValueError("Chưa rà nhãn đợt 2 hoặc nhật ký khác dữ liệu. Chạy python -m src.review_dot2.")
    return kept


def run(root, apply=False):
    log = root/LOG
    original = log.read_bytes()
    report = json.loads(original)
    if digest(root/TRAIN) != report["train_sha256"] or digest(root/AUDIT) != report["audit_sha256"]:
        raise ValueError("Khác dữ liệu đợt 2 đã chốt.")
    rows = load_jsonl(root/TRAIN)
    if len(rows) != report.get("train_before_review", report["train"]):
        raise ValueError("Sai số ảnh trước khi rà nhãn.")
    kept, info = review(rows, report["warnings"])
    if "review" in report:
        full_rows(rows, report)
    print("Trùng C21 cả 4 trường theo SELLER", sum(info["sellers"].values()))
    for name, count in Counter(info["sellers"]).most_common():
        print(name, count)
    print("Nhãn hỏng", len(info["invalid"]), "Tạm loại", len(info["pending"]), *info["pending"])
    print("Đợt 2", len(rows), "→", len(kept))
    if not apply:
        return
    csv_new(root/BAD, ["image_id", "truong_khong_so"],
            ((k, "|".join(v)) for k, v in sorted(info["invalid"].items())))
    csv_new(root/PENDING, ["image_id", "ly_do"],
            ((k, "TRUNG_C21_CA_4_CAN_KIEM") for k in info["pending"]))
    report.update(train_before_review=len(rows), train=len(kept), review=info,
                  long_chau_train=shop_counts(kept)["Long Châu"])
    if log.read_bytes() != original:
        raise RuntimeError("Nhật ký vừa thay đổi, dừng cập nhật.")
    if original != json_bytes(report):
        log.write_bytes(json_bytes(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--apply", action="store_true", help="Ghi hai CSV và cập nhật nhật ký đợt 2.")
    args = parser.parse_args()
    run(args.root, args.apply)


if __name__ == "__main__":
    main()
