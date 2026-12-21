"""Chỉ đọc kết quả kiểm thử đã lưu. Không tải mô hình."""
import argparse
import json
from pathlib import Path

from .analyze_test import e3_scores, read_csv
from .config import DRIVE_ROOT, FIELDS
from .donut_v11 import repeated
from .evaluate import evaluate, validate_method, load_jsonl
from .normalize_business import csv_content, normalize
from .prepare_data import write_new
from .test_v21 import digest

ATTR = {"TIMESTAMP": "date", "TOTAL_COST": "total_cost_vnd"}


def analyze(method, gt, pred):
    validate_method(pred, method)
    scores = evaluate(gt, pred)
    detail = scores["detail"]
    loops = {r["image_id"] for r in detail if repeated(r["pred"])}
    loop_edits = sum(r["distance"] for r in detail if r["image_id"] in loops)
    rows = []
    for item in scores["per_field"]:
        field = item["field"]
        valid = [r for r in detail if r["field"] == field and r["gt"] is not None]
        soft = sum(r["distance"]*10 <= len(r["gt"]) for r in valid)
        normalized = []
        if field in ATTR:
            attr = ATTR[field]
            for r in valid:
                key = r["image_id"]
                expected = normalize(gt[key])[attr]
                if expected is not None:
                    normalized.append((normalize(pred[key])[attr] == expected, r["match"]))
        rows.append(dict(method=method, field=field, f1=item["f1"], co_nhan=len(valid),
                         khop_mem=soft, khop_mem_pct=100*soft/len(valid) if valid else None,
                         bo_trong=sum(r["pred"] is None for r in valid),
                         chuan_hoa_duoc=len(normalized) if field in ATTR else None,
                         dung_gia_tri=sum(ok for ok, _ in normalized) if field in ATTR else None,
                         dung_gia_tri_sai_chuoi=sum(ok and not match for ok, match in normalized)
                         if field in ATTR else None, anh_lap=len(loops), loi_ky_tu_anh_lap=loop_edits,
                         tong_loi_ky_tu=scores["summary"]["edit_distance_sum"]))
    return rows


def markdown(rows):
    lines = ["# Vì sao F1 của Donut còn thấp trên MC-OCR?",
             "F1 yêu cầu khớp toàn bộ chuỗi sau làm sạch tối thiểu. Khớp mềm tính trên các trường có nhãn, với CER ≤ 0,1.",
             "", "| Bản | Trường | F1 | Khớp mềm | Bỏ trống | Đúng giá trị | Đúng giá trị nhưng sai chuỗi |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        value = diff = "—"
        if r["field"] in ATTR:
            value = f"{r['dung_gia_tri']}/{r['chuan_hoa_duoc']}"
            diff = r["dung_gia_tri_sai_chuoi"]
        pct = f"{r['khop_mem_pct']:.1f}%" if r["co_nhan"] else "—"
        lines.append((f"| {r['method']} | {r['field']} | {r['f1']:.4f} | {pct} | "
                      f"{r['bo_trong']}/{r['co_nhan']} | {value} | {diff} |").replace(".", ","))
    lines += ["", "Ngày và tiền chỉ xét nhãn chuẩn hóa được. Đúng ngày vẫn có thể sai giờ, từ khóa hoặc định dạng. "
              "Đúng số tiền vẫn có thể sai phần chữ. Các trường sai chuỗi đều mất điểm khớp tuyệt đối.",
              "", "## Ảnh có từ lặp ít nhất bốn lần liên tiếp trong một trường"]
    for r in rows:
        if r["field"] == FIELDS[0]:
            lines.append(f"- {r['method']} có {r['anh_lap']} ảnh, chiếm {r['loi_ky_tu_anh_lap']}"
                         f"/{r['tong_loi_ky_tu']} phép sửa ký tự.")
    lines += ["", "Mỗi ảnh chỉ đếm một lần. Tổng phép sửa gồm cả bốn trường của ảnh có lặp, "
              "không quy mọi lỗi của ảnh cho chuỗi lặp. Ba cột cuối trong CSV là số toàn mô hình, không cộng theo dòng."]
    return "\n".join(lines)+"\n"


def run(root):
    done = json.loads((root/"logs/test_v2.1_done.json").read_bytes())
    if digest(root/"preds/C21_test.jsonl") != done["test"]:
        raise ValueError("Dự đoán khác biên bản v2.1.")
    lock = json.loads((root/"logs/test_lock_v1.0.json").read_bytes())
    if digest(root/lock["gt_path"]) != lock["sha256"][lock["gt_path"]]:
        raise ValueError("Nhãn MC-OCR khác bản khóa.")
    gt = load_jsonl(root/lock["gt_path"])
    preds = {m: load_jsonl(root/f"preds/{m}_test.jsonl") for m in ("C", "C21")}
    rows = [r for m, pred in preds.items() for r in analyze(m, gt, pred)]
    e3 = e3_scores(gt, preds, read_csv(root/"data/gt/dieu_kien_test.csv"))
    for name, table in [("phan_tich_c21", rows), ("e3_c21", e3)]:
        write_new(root/f"results/{name}.csv", csv_content(table))
    write_new(root/"results/phan_tich_c21.md", markdown(rows).encode())
    print(markdown(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
