"""Đối chiếu E4 từ dự đoán đã lưu. Không gọi mô hình."""
import argparse
import csv
from io import StringIO
from pathlib import Path
import re

from .config import DRIVE_ROOT
from .eval_e4 import labels
from .evaluate import load_jsonl, paired_images, validate_method
from .normalize_business import normalize
from .prepare_data import write_new
from .text_utils import clean


def compare(gt, predictions, train):
    sellers = {clean(r["fields"]["SELLER"]) for r in train.values()} - {None}
    for method, pred in predictions.items():
        validate_method(pred, method)
        paired_images(gt, pred)
    rows, years, stores = [], 0, 0
    for key, truth in gt.items():
        raw = predictions["C"][key]["fields"]
        years += bool(re.search(r"(?<!\d)(?:2019|2020|2021)(?!\d)", raw["TIMESTAMP"] or ""))
        stores += clean(raw["SELLER"]) in sellers
        business = {m: normalize(predictions[m][key]) for m in "ABC"}
        row = {"image_id": key, "Điều kiện": truth["condition"]}
        for label, field, attr in (("SELLER", "SELLER", None), ("Ngày", "TIMESTAMP", "date"),
                                   ("Tiền (đ)", "TOTAL_COST", "total_cost_vnd")):
            row[label+" nhãn"] = truth[field]
            for m in "ABC":
                row[label+" "+m] = business[m][attr] if attr else predictions[m][key]["fields"][field]
        rows.append(row)
    note = (f"Trên {len(rows)} ảnh, Donut sinh năm 2019–2021 trong TIMESTAMP ở {years} ảnh "
            f"và SELLER trùng nhãn train MC-OCR ở {stores} ảnh (khớp nguyên chuỗi sau NFC và gộp khoảng trắng).")
    return rows, note


def export(root):
    gt = labels((root / "data/e4/raw/test_image.xlsx").read_bytes())
    train = load_jsonl(root / "data/gt/gt_train.jsonl")
    if len(train) != 924:
        raise ValueError("Thiếu nhãn train.")
    preds = {m: load_jsonl(root / f"preds/{m}_e4.jsonl") for m in "ABC"}
    rows, note = compare(gt, preds, train)
    header = list(rows[0])
    buf = StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(header)
    for row in rows:
        writer.writerow(["'"+v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                         for v in row.values()])
    writer.writerow(["Thống kê", note] + [""]*(len(header)-2))

    def line(values):
        return "| " + " | ".join(str(v if v is not None else "—").replace("|", r"\|").replace("\n", " ")
                                  for v in values) + " |"

    md = ["# Đối chiếu E4 trên 25 ảnh được phép minh họa", "",
          "Tên cửa hàng giữ nguyên văn bản. Ngày và tiền đã chuẩn hóa. Dấu — chỉ giá trị thiếu.",
          "", line(header), line(["---"]*len(header))]
    md.extend(line(r.values()) for r in rows if not r["image_id"].startswith("hd3_"))
    md.extend(["", note, "", "Hai số đếm là dấu hiệu cần kiểm tra trên ảnh, chưa chứng minh mô hình tự thêm nội dung."])
    write_new(root / "results/e4_so_sanh.csv", buf.getvalue().encode("utf-8-sig"))
    write_new(root / "results/e4_so_sanh.md", ("\n".join(md)+"\n").encode())
    print(note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    export(parser.parse_args().root)


if __name__ == "__main__":
    main()
