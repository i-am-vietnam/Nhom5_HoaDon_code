"""Chỉ công nhận gt_moi_v1 khi đã kiểm đủ từng trường của cả hai tập."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from openpyxl import load_workbook

from .build_gt_moi import displayed, json_bytes
from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl
from .kiem_tra_nhan_test_moi import COLUMNS, FORM, PLAN, TESTS, preliminary
from .moi_filter import PEOPLE, csv_new
from .prepare_data import write_new

MARKER = "logs/gt_moi_v1.json"
REPORT = "results/do_chinh_xac_nhan_ai.csv"
FILES = {s: f"data/gt/gt_moi_{s}.jsonl" for s in TESTS}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_review(root, groups):
    receipt = json.loads((root/PLAN).read_bytes())
    plan = receipt["rows"]
    if receipt["source"] != digest(root/"logs/gt_moi.json") or set(plan) != set().union(*groups.values()):
        raise ValueError("Phân công không khớp bản chốt.")
    ws = load_workbook(root/FORM)["kiem_tra"]
    if [c.value for c in ws[1]] != COLUMNS:
        raise ValueError("Sai tiêu đề phiếu kiểm.")
    corrected, correct = {}, Counter()
    for i, cells in enumerate(ws.iter_rows(min_row=2), 2):
        if all(c.value is None for c in cells):
            continue
        key, link, split, reviewer = cells[:4]
        k = key.value
        if k not in plan or k in corrected or any(c.data_type in ("f", "e") for c in cells):
            raise ValueError(f"Dòng {i} có mã lạ, trùng, công thức hoặc lỗi ô.")
        meta = plan[k]
        if (split.value != meta["tap"] or k not in groups[split.value]
                or reviewer.value != meta["nguoi_kiem"] or reviewer.value not in PEOPLE
                or reviewer.value == meta["nguoi_gan"]):
            raise ValueError(f"Sai tập hoặc người kiểm ở dòng {i}.")
        if (link.hyperlink.target if link.hyperlink else link.value) != meta["link"]:
            raise ValueError(f"Sai liên kết ảnh ở dòng {i}.")
        fields = groups[split.value][k]["fields"].copy()
        for j, field in enumerate(FIELDS):
            ai, decision, correction = cells[4+4*j:7+4*j]
            if displayed(ai) != fields[field]:
                raise ValueError(f"Nhãn sơ bộ bị sửa ở {ai.coordinate}.")
            value = displayed(correction)
            if decision.value == "DUNG" and value is None:
                correct[field] += 1
            elif decision.value == "SAI" and value:
                value = None if value == "TRONG" else value
                if value == fields[field]:
                    raise ValueError(f"Giá trị sửa không thay đổi ở {correction.coordinate}.")
                fields[field] = value
            else:
                raise ValueError(f"Kiểm tra {decision.coordinate} và {correction.coordinate} ({field}). "
                                 "DUNG để trống ô sửa, SAI cần giá trị đúng hoặc TRONG.")
        corrected[k] = fields
    if corrected.keys() != plan.keys():
        raise ValueError(f"Thiếu {len(plan)-len(corrected)} ảnh trong phiếu kiểm.")
    return corrected, correct


def manifest(root, n):
    paths = ["logs/gt_moi.json", PLAN, REPORT, *FILES.values()]
    return json_bytes(dict(version="gt_moi_v1", checked=n*len(FIELDS),
                           files={p: digest(root/p) for p in paths}))


def verified_gt(root):
    if not (root/MARKER).is_file():
        raise ValueError("Chưa có gt_moi_v1. Cần kiểm đủ hai tập và chạy apply_kiem_tra_test.")
    groups = preliminary(root)
    if (root/MARKER).read_bytes() != manifest(root, sum(map(len, groups.values()))):
        raise ValueError("Dữ liệu khác bản gt_moi_v1 đã kiểm.")
    reviewed = {s: load_jsonl(root/FILES[s]) for s in TESTS}
    if any(list(reviewed[s]) != list(groups[s]) for s in TESTS):
        raise ValueError("Danh sách ảnh khác bản chốt.")
    return reviewed


def apply(root):
    groups = preliminary(root)
    corrected, correct = read_review(root, groups)
    n = len(corrected)
    stats = [(f, correct[f], n) for f in FIELDS] + [("TONG", sum(correct.values()), n*len(FIELDS))]
    for split, rows in groups.items():
        write_new(root/FILES[split], b"".join(json_bytes(dict(row, fields=corrected[k]))
                                               for k, row in rows.items()))
    csv_new(root/REPORT, ["truong", "dung", "sai", "tong", "ty_le_dung_pct"],
            [(f, count, total-count, total, round(100*count/total, 4)) for f, count, total in stats])
    write_new(root/MARKER, manifest(root, n))
    verified_gt(root)
    print("gt_moi_v1", n, "ảnh. Độ chính xác nhãn sơ bộ sau lượt xem lại ban đầu.")
    print((root/REPORT).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    apply(parser.parse_args().root)


if __name__ == "__main__":
    main()
