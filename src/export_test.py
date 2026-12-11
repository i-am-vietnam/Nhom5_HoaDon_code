"""Xuất nghiệp vụ sau chấm từ ba tệp dự đoán test v1.0 đã lưu."""

import argparse
from pathlib import Path

from .config import DRIVE_ROOT
from .evaluate import ratio
from .normalize_business import csv_content, export_contents, normalize
from .post_test import load_test
from .prepare_data import write_new

OUTPUT_FIELDS = {
    "seller": "SELLER",
    "address": "ADDRESS",
    "date": "TIMESTAMP",
    "time": "TIMESTAMP",
    "total_cost_vnd": "TOTAL_COST",
}
BUSINESS_FIELDS = ("date", "time", "total_cost_vnd")


def normalization_rates(method, rows):
    for field, raw_field in OUTPUT_FIELDS.items():
        count_raw = sum(bool((row["raw"][raw_field] or "").strip()) for row in rows)
        count_normalized = sum(row[field] is not None for row in rows)
        yield {"phuong_phap": method, "truong": field, "so_anh": len(rows),
               "co_chuoi_tho": count_raw, "chuan_hoa_duoc": count_normalized,
               "ty_le_tren_anh": ratio(count_normalized, len(rows)),
               "ty_le_khi_co_chuoi_tho": ratio(count_normalized, count_raw)}


def accuracy_rates(method, rows, truth):
    for field in BUSINESS_FIELDS:
        eligible = [row for row in rows if truth[row["image_id"]][field] is not None]
        correct = sum(row[field] == truth[row["image_id"]][field] for row in eligible)
        yield {"phuong_phap": method, "truong": field, "gt_chuan_hoa_duoc": len(eligible),
               "du_doan_dung": correct, "ty_le_dung": ratio(correct, len(eligible))}


def export_test(root):
    gt, predictions = load_test(root)
    truth = {key: normalize(row) for key, row in gt.items()}
    contents, normalization, accuracy = {}, [], []
    for method, predictions_by_id in predictions.items():
        rows = [normalize(record) for record in predictions_by_id.values()]
        contents.update(export_contents(root / "exports" / f"{method}_test", rows))
        normalization.extend(normalization_rates(method, rows))
        accuracy.extend(accuracy_rates(method, rows, truth))

    contents[root / "results/chuan_hoa.csv"] = csv_content(normalization)
    contents[root / "results/dung_gia_tri_nghiep_vu.csv"] = csv_content(accuracy)
    report = ["=== BAO CAO ===", f"GĐ7 | {len(gt)} ảnh | GT v1 | A/B/C | JSON + CSV UTF-8 BOM",
              "Chuẩn hóa được trên tổng số ảnh | xem results/chuan_hoa.csv"]
    report.extend(f"{row['phuong_phap']} {row['truong']}: {row['chuan_hoa_duoc']}/{row['so_anh']}"
                  for row in normalization)
    report.append("Chỉ số phụ đúng giá trị nghiệp vụ | mẫu số là số ảnh GT chuẩn hóa được")
    report.extend(f"{row['phuong_phap']} {row['truong']}: {row['du_doan_dung']}/{row['gt_chuan_hoa_duoc']}"
                  for row in accuracy)
    report.append("Xem results/dung_gia_tri_nghiep_vu.csv. Tệp xuất trong exports/.")
    summary = "\n".join(report) + "\n"
    contents[root / "logs/export_test.md"] = summary.encode("utf-8")
    for path, content in contents.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3: {path} đang có nội dung khác.")
    for path, content in contents.items():
        write_new(path, content)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    args = parser.parse_args(argv)
    print(export_test(args.drive_root), end="", flush=True)


if __name__ == "__main__":
    main()
