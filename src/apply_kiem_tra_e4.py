"""Áp dụng phiếu E4 và chấm lại từ dự đoán lưu sẵn, không chạy mô hình."""
import argparse
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path

from openpyxl import load_workbook

from .config import DRIVE_ROOT
from .eval_e4 import CONDITIONS, details, labels, summary
from .evaluate import load_jsonl, paired_images, write_csv
from .kiem_tra_nhan_e4 import FIELDS, representatives


def reviewed(source, form):
    original = representatives(source)
    header, *rows = load_workbook(form)["kiem_tra"].values
    expected = ("receipt_id", "link_anh", *FIELDS, *(f"ket_luan_{f}" for f in FIELDS),
                *(f"gia_tri_dung_{f}" for f in FIELDS), "ghi_chu")
    if header != expected or len(rows) != len(original) or {r[0] for r in rows} != set(original):
        raise ValueError("Kiểm tra tiêu đề và sáu mã hóa đơn.")
    changes, values = [], {}
    for rid, _, *cells in rows:
        if tuple(cells[:4]) != original[rid]:
            raise ValueError(f"{rid} đã thay đổi cột nhãn gốc.")
        for i, field in enumerate(FIELDS):
            old, verdict, fix = cells[i], cells[i+4], cells[i+8]
            if verdict == "DUNG" and fix is None:
                new = old
            elif verdict == "SAI" and (
                (i < 2 and isinstance(fix, str) and fix.strip() and not fix.startswith("="))
                or (i == 2 and isinstance(fix, datetime) and fix == datetime.combine(fix.date(), datetime.min.time()))
                or (i == 3 and type(fix) is int)
            ) and fix != old:
                new = fix
            else:
                raise ValueError(f"{rid} {field}: kiểm tra kết luận và giá trị sửa.")
            values[rid, i] = new
            changes.append(dict(receipt_id=rid, field=field, ket_luan=verdict,
                                thay_doi=int(old != new), so_anh=len(CONDITIONS) if old != new else 0))
    book = load_workbook(source)
    for row in book["test_image"].iter_rows(min_row=2):
        for i in range(4):
            row[i+3].value = values[row[1].value, i]
    data = BytesIO()
    book.save(data)
    return data.getvalue(), changes


def score(root, truth):
    totals, groups = [], []
    for method in ("A", "B", "C", "C21"):
        pred = load_jsonl(root / f"preds/{method}_e4.jsonl")
        rows = list(details(method, truth, pred))
        if method == "C21":
            saved = json.loads((root / "exports/v22_e4.json").read_text(encoding="utf-8-sig"))
            business = {r["image_id"]: r for r in saved}
            if len(business) != len(saved):
                raise ValueError("Trùng ảnh v2.2.")
            # Giữ điểm hai trường văn bản và trạng thái lỗi của C21.
            combined = {r["image_id"]: dict(r, method="v2.2") for r in rows}
            for key, gt, rec in paired_images(truth, business):
                if rec["raw"] != pred[key]["fields"]:
                    raise ValueError(f"{key} khác chuỗi thô C21.")
                for field, col in (("TIMESTAMP", "date"), ("TOTAL_COST", "total_cost_vnd")):
                    if combined[key][field+"_ok"] is not None:
                        combined[key][field+"_ok"] = int(rec[col] == gt[field])
        totals.append(dict(method=method, **summary(rows)))
        groups.extend(by_condition(method, rows))
    rows = list(combined.values())
    totals.append(dict(method="v2.2", **summary(rows)))
    groups.extend(by_condition("v2.2", rows))
    return totals, groups


def by_condition(method, rows):
    for c in CONDITIONS:
        yield dict(method=method, condition=c, **summary([r for r in rows if r["condition"] == c]))


def run(root):
    source = root / "data/e4/raw/test_image.xlsx"
    target = root / "data/e4/test_image_v2.xlsx"
    paths = [root / f"results/e4_{name}_v2labels.csv" for name in ("tong", "dieu_kien", "chenh_lech")]
    for path in [target, *paths]:
        if path.exists():
            raise FileExistsError(path)
    data, changes = reviewed(source, root / "sheets/kiem_tra_nhan_e4.xlsx")
    totals, groups = score(root, labels(data))
    with target.open("xb") as out:
        out.write(data)
    for path, rows in zip(paths, (totals, groups, changes)):
        write_csv(path, rows, exclusive=True)
    print("Số nhãn thay đổi", sum(r["thay_doi"] for r in changes), "/", len(changes))
    print(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
