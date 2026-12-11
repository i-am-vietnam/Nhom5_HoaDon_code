"""Lập E3, phân tích TOTAL_COST và tổng hợp báo cáo từ kết quả v1.0 đã lưu."""

import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
import re

from .config import DRIVE_ROOT, FIELDS
from .donut_val_report import classify, metrics_row, words
from .evaluate import evaluate, load_jsonl, make_run_dir, validate_method
from .normalize_business import csv_content, normalize_amount
from .official_val import digest, replace_with_backup
from .prepare_data import write_new

GROUPS = ("RO", "MO_NGHIENG", "LOA_BONG", "PHAI_MUC+NHAU_GAP")
VAL_TABLE = Path("results/runs/C_v2_val_20261211T054618953513Z/G8_20261211T054619235159Z/val_so_sanh_ABC_v0_v1.csv")
SCORE_KEYS = ("macro_f1", "micro_f1", "cer", "cer_without_diacritics", *(f"em_{field}" for field in FIELDS),
              "receipt_accuracy")
SCORE_HEADERS = ("Macro F1", "Micro F1", "CER", "CER bỏ dấu", *(f"EM {field}" for field in FIELDS),
                 "Receipt Accuracy")
COST_LABELS = {
    "dung": "Khớp",
    "sai_so_tien": "Sai số tiền",
    "sai_tu_khoa_dinh_dang": "Sai từ khóa hoặc định dạng",
    "nghi_ao_giac": "Nghi ảo giác",
    "thieu": "Thiếu",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def e3_scores(gt, predictions, conditions):
    keys = [row["image_id"] for row in conditions]
    if len(set(keys)) != len(keys) or set(keys) != gt.keys():
        raise ValueError("Danh sách điều kiện E3 phải khớp từng ảnh test, mỗi ảnh đúng một dòng.")
    if {row["nhom_E3"] for row in conditions} != set(GROUPS):
        raise ValueError("Danh sách điều kiện E3 phải có đúng bốn nhóm đã duyệt.")
    results = []
    for group in GROUPS:
        subset = {row["image_id"]: gt[row["image_id"]] for row in conditions if row["nhom_E3"] == group}
        for method, pred in predictions.items():
            scores = evaluate(subset, {key: pred[key] for key in subset})
            results.append({"nhom_E3": group, "so_anh": len(subset), **metrics_row(method, scores),
                            "em": scores["summary"]["exact_match"],
                            "ghi_chu": "Chỉ mang tính tham khảo (14 ảnh)." if len(subset) == 14 else ""})
    return results


def cost_flags(expected, actual, evidence):
    flags = dict.fromkeys(COST_LABELS, False)
    if expected == actual:
        return {**flags, "dung": True}, ""
    if not actual:
        return {**flags, "thieu": True}, "C không trích được trường."

    gold_amount, pred_amount = normalize_amount(expected or ""), normalize_amount(actual)
    flags["thieu"] = bool(gold_amount is not None and not re.search(r"\d", actual))
    flags["sai_so_tien"] = gold_amount is not None and pred_amount is not None and gold_amount != pred_amount
    reasons = []
    if flags["thieu"]:
        reasons.append("C có văn bản nhưng thiếu phần số tiền.")
    if flags["sai_so_tien"]:
        reasons.append("Hai số tiền chuẩn hóa được có giá trị khác nhau.")

    def adjacent_words(value):
        tokens = words(value).split()
        return Counter(zip(tokens, tokens[1:]))

    observed = adjacent_words(expected)
    for line in evidence:
        observed |= adjacent_words(line)
    repeated = any(count >= 3 and count - observed[pair] >= 2 for pair, count in adjacent_words(actual).items())
    result = classify("TOTAL_COST", expected, actual, None, False, None, evidence)
    flags["nghi_ao_giac"] = bool(evidence and (repeated or result["loai_loi"] == "nghi_ao_giac"))
    if flags["nghi_ao_giac"]:
        reasons.append("C lặp cụm từ nhiều hơn nội dung đối chiếu." if repeated else result["ly_do"])
    if (gold_amount is not None and pred_amount == gold_amount) or not any(flags.values()):
        flags["sai_tu_khoa_dinh_dang"] = True
        reasons.append("Chuỗi khác nhãn. Kiểm tra từ khóa, dấu, thứ tự hoặc cách trình bày.")
    return flags, " ".join(reasons)


def cost_analysis(gt, predictions, scores):
    cost = {method: {row["image_id"]: row for row in scores[method]["detail"] if row["field"] == "TOTAL_COST"}
            for method in ("B", "C")}
    ranked = sorted(gt, key=lambda key: (-cost["C"][key]["distance"], key))
    rows = []
    for key in ranked:
        b, c = cost["B"][key], cost["C"][key]
        evidence = [box["text"] for record in (gt[key], predictions["A"][key], predictions["B"][key])
                    for box in record.get("boxes", []) if box.get("text")]
        flags, reason = cost_flags(c["gt"], c["pred"], evidence)
        rows.append({"image_id": key, "gt": c["gt"], "pred_C": c["pred"], "pred_B": b["pred"],
                     "so_tien_gt_vnd": normalize_amount(c["gt"] or ""),
                     "so_tien_C_vnd": normalize_amount(c["pred"] or ""),
                     "so_tien_B_vnd": normalize_amount(b["pred"] or ""),
                     "khoang_cach_C": c["distance"], "khoang_cach_B": b["distance"],
                     "chenh_lech_C_tru_B": c["distance"] - b["distance"], "cer_C": c["cer"], "cer_B": b["cer"],
                     "loai_loi_C": ", ".join(category for category, matched in flags.items() if matched),
                     **{category: int(matched) for category, matched in flags.items()}, "ghi_chu": reason})
    return rows


def val_scores(root, versions, val_table):
    receipt = json.loads((root / "logs/C_v2_val_g8.json").read_bytes())
    pred_path = root / "preds/C_val.jsonl"
    if (receipt["checkpoint_run"], receipt["checkpoint_epoch"]) != ("train_20261211T011644651847Z", 8) or (
        digest(pred_path.read_bytes()) != receipt["pred_sha256"]
    ):
        raise ValueError("Dự đoán C val khác biên bản G8 epoch 8.")
    preds = {"C": load_jsonl(pred_path)}
    if not val_table:
        preds = {**{method: load_jsonl(root / "preds" / f"{method}_val.jsonl") for method in ("A", "B")}, **preds}
        legacy = root / "logs/C_val_g8.json"
        old_path = root / receipt["run"] / "backup_before_g3/C_val.jsonl"
        if not old_path.is_file() and legacy.is_file():
            old_path = root / json.loads(legacy.read_bytes())["run"] / "C_val.jsonl"
        if old_path.is_file():
            if digest(old_path.read_bytes()) != receipt["old_pred_sha256"]:
                raise ValueError("Bản C cũ khác biên bản G8.")
            preds["C cũ"] = load_jsonl(old_path)
    for method, pred in preds.items():
        validate_method(pred, "C" if method == "C cũ" else method)
    result, comparisons = {}, []
    approved_pairs = {
        "gt_v0": {"A": (0.1672, 0.4896), "B": (0.2277, 0.2951), "C": (0.5221, 0.2236)},
        "gt_v1": {"A": (0.1716, 0.4475), "B": (0.2363, 0.2504), "C": (0.5408, 0.1836)},
    }
    for row in val_table:
        approved = approved_pairs.get(row["gt_version"], {}).get(row["method"])
        if approved and tuple(round(float(row[key]), 4) for key in ("macro_f1", "cer")) != approved:
            raise ValueError(f"Bảng val lưu sẵn khác quyết định G8 cho {row['method']} {row['gt_version']}.")
    for name, path, expected in (
        ("gt_v0", root / "data/gt/gt_val.jsonl", versions.get("gt_v0_sha256", {}).get("val")),
        ("gt_v1", root / "data/gt/gt_val_v1.jsonl", versions["sha256"]["val"]),
    ):
        if expected and digest(path.read_bytes()) != expected:
            raise ValueError(f"Nhãn val {name} khác biên bản G3.")
        gt = load_jsonl(path)
        for method, pred in preds.items():
            scores = evaluate(gt, pred)
            row = metrics_row(method, scores)
            approved = approved_pairs[name].get(method)
            if approved and tuple(round(row[key], 4) for key in ("macro_f1", "cer")) != approved:
                raise ValueError(f"Số liệu {method} val {name} khác quyết định G8.")
            comparisons.append({"gt_version": name, **row})
            if method == "C":
                result[name] = next(row for row in scores["per_field"] if row["field"] == "TOTAL_COST")
    return val_table or comparisons, result


def metric(value, digits=4):
    return f"{float(value):.{digits}f}" if value not in ("", None) else "—"


def table(headers, rows):
    def render(values):
        clean = (str(value).replace("|", r"\|").replace("\n", " ") if value is not None else "—" for value in values)
        return "| " + " | ".join(clean) + " |"

    return "\n".join((render(headers), render(["---"] * len(headers)), *(render(row) for row in rows)))


def build_report(scores, devices, detection, val_rows, costs, val_costs):
    main = []
    per_field = []
    for method, result in scores.items():
        summary = result["summary"]
        row = metrics_row(method, result)
        receipt = f"{metric(row['receipt_accuracy'])} ({summary['correct_receipts']}/{summary['eligible_receipts']})"
        main.append((method, summary["images"], *(metric(row[key]) for key in SCORE_KEYS[:-1]), receipt,
                     metric(summary["latency_mean_ms"], 1), metric(summary["latency_median_ms"], 1), devices[method]))
        for field, supplemental in zip(result["per_field"], result["supplemental"][1:], strict=True):
            per_field.append((method, field["field"], field["gt_fields"],
                              *(metric(field[key]) for key in ("precision", "recall", "f1", "cer", "exact_match")),
                              *(metric(supplemental[key]) for key in ("cer_without_diacritics", "soft_exact_match"))))
    detection_rows = [(row["field"], row["gt_boxes"], row["pred_boxes"],
                       *(metric(row[key]) for key in ("mean_iou", "precision_at_50", "recall_at_50", "ap50", "ap50_95")))
                      for row in detection]
    validation = [(row["gt_version"], row["method"], *(metric(row[key]) for key in SCORE_KEYS)) for row in val_rows]
    test_costs = {method: next(row for row in scores[method]["per_field"] if row["field"] == "TOTAL_COST")
                  for method in ("B", "C")}
    counts = {key: sum(row[key] for row in costs) for key in COST_LABELS}
    top = [row for row in costs[:5] if row["khoang_cach_C"]]
    top_rows = [(row["image_id"], row["gt"], row["pred_C"], row["pred_B"], row["khoang_cach_C"],
                 row["khoang_cach_B"], ", ".join(label for key, label in COST_LABELS.items() if row[key]))
                for row in top]
    return "\n\n".join((
        "# Kết quả thực nghiệm Nhóm 5",
        "## Test v1.0 trên gt_v1",
        table(("Phương pháp", "Số ảnh", *SCORE_HEADERS, "Độ trễ TB (ms)", "Trung vị (ms)", "Thiết bị"), main),
        ("A đo trên CPU (ONNX Runtime). B và C đo trên GPU T4. Batch 1, làm nóng bằng 10 ảnh val. "
         "Độ trễ tính từ lúc đọc ảnh đã tiền xử lý đến khi có trường thô."),
        "## Kết quả test theo trường",
        table(("Phương pháp", "Trường", "Số nhãn có giá trị", "Precision", "Recall", "F1", "CER", "EM",
               "CER bỏ dấu", "Khớp mềm"), per_field),
        "## Khoanh vùng YOLOv8 trên test",
        table(("Trường", "Số hộp GT", "Số hộp dự đoán", "IoU TB trên cặp khớp", "Precision@0,5", "Recall@0,5",
               "AP@0,5", "AP@0,5:0,95"), detection_rows),
        "Dòng ALL ghi mAP. Các số liệu lấy từ bảng khoanh vùng đã lưu của lượt test v1.0.",
        "## Đối chiếu val theo phiên bản nhãn",
        table(("Nhãn", "Phương pháp", *SCORE_HEADERS), validation),
        ("C cũ là Donut epoch 12 với tokenizer ban đầu. C là Donut v2 epoch 8."
         if any(row["method"] == "C cũ" for row in val_rows) else "C là Donut v2 epoch 8."),
        "## Điều kiện ảnh E3",
        "Xem [bảng E3](e3_dieu_kien.csv). Nhóm PHAI_MUC+NHAU_GAP gồm 14 ảnh và chỉ mang tính tham khảo.",
        "## Phân tích TOTAL_COST trên test",
        table(("Tập và phương pháp", "F1", "CER", "Tổng khoảng cách chỉnh sửa", "Số ký tự GT"),
              [(f"Test gt_v1, {method}", *(metric(row[key]) for key in ("f1", "cer")),
                row["edit_distance_sum"], row["gt_characters"]) for method, row in test_costs.items()]
              + [(f"Val {version}, C", *(metric(row[key]) for key in ("f1", "cer")),
                  row["edit_distance_sum"], row["gt_characters"]) for version, row in val_costs.items()]),
        ("F1 đếm số lần khớp trường, CER tính tổng số ký tự phải sửa chia cho tổng số ký tự nhãn. "
         "Vài chuỗi sai dài có thể làm CER tăng mạnh."),
        table(("Phân loại sơ bộ C", "Số ảnh"), [(label, counts[key]) for key, label in COST_LABELS.items()]),
        ("Một ảnh có thể mang nhiều mã sơ bộ. Nghi ảo giác gồm nội dung chưa tìm thấy trong bằng chứng đã lưu "
         "hoặc cụm từ lặp nhiều lần so với nhãn và hộp OCR. "
         "H1 cần mở ảnh để xác minh các trường hợp này."),
        f"{len(top)} ảnh có khoảng cách chỉnh sửa của C lớn nhất đóng góp "
        f"{sum(row['khoang_cach_C'] for row in top)}/{test_costs['C']['edit_distance_sum']} ký tự lỗi của C.",
        table(("Image ID", "GT", "C", "B", "Khoảng cách C", "Khoảng cách B", "Phân loại C"), top_rows),
        "Xem [chi tiết theo ảnh](c_total_cost_test.csv).",
    )) + "\n"


def save_outputs(root, outputs, confirm_g3):
    previous = {path: path.read_bytes() for path in outputs if path.exists()}
    changed = {path for path, old in previous.items() if old != outputs[path]}
    if changed and not confirm_g3:
        raise FileExistsError("CẦN XÁC NHẬN – G3 trước khi ghi đè: " + ", ".join(str(path) for path in sorted(changed)))
    backup = make_run_dir(root / "results/runs", "phan_tich_test_backup_before_g3") if changed else None
    for path, content in outputs.items():
        if path in changed:
            replace_with_backup(path, content, previous[path], backup / path.name)
        else:
            write_new(path, content)


ADDENDA_START = "<!-- buoc-8.1:start -->"
ADDENDA_END = "<!-- buoc-8.1:end -->"


def report_addenda(root):
    from .post_test import E2_APPENDIX, E2_PATH

    results = root / "results"
    e2_path = root / E2_PATH
    appendix_path = root / E2_APPENDIX
    business_path = results / "dung_gia_tri_nghiep_vu.csv"
    e2_rows = read_csv(e2_path) if e2_path.is_file() else []
    e2 = ["Chờ kết quả VietOCR trên hộp GT từ `10_e2_test.ipynb`."]
    if e2_rows and "excluded_fields" in e2_rows[0]:
        e2 = [
            ("GT v1 sửa chữ nhưng giữ hộp v0. Bảng chính loại cùng các cặp ảnh–trường có chữ đổi giữa v0 và v1 "
             "ở cả hai cột. CER vẫn lấy tổng số phép sửa chia cho số ký tự GT của các cặp còn lại."),
            table(("Trường", "Cặp giữ lại", "Cặp bị loại", "CER hộp GT", "CER hộp YOLO"), [
                (row["field"], row["field_pairs"], row["excluded_fields"],
                 metric(row["cer_gt_crops"]), metric(row["cer_yolo_crops"])) for row in e2_rows
            ]),
        ]
        if appendix_path.is_file():
            e2.extend((
                "### Phụ lục E2 · Bảng chưa lọc",
                ("Bảng dưới giữ kết quả cũ trên toàn bộ gt_v1. Ở các trường đã sửa chữ, hộp v0 có thể chứa "
                 "nội dung khác nhãn mới. Ví dụ hộp TOTAL_COST của `mwhyh` và `uqtmx` bao cả hóa đơn."),
                table(("Trường", "Số ảnh", "CER hộp GT", "CER hộp YOLO"), [
                    (row["field"], row["images"], metric(row["cer_gt_crops"]), metric(row["cer_yolo_crops"]))
                    for row in read_csv(appendix_path)
                ]),
            ))
    elif e2_rows:
        e2 = [table(("Trường", "Số ảnh", "CER hộp GT", "CER hộp YOLO"), [
            (row["field"], row["images"], metric(row["cer_gt_crops"]), metric(row["cer_yolo_crops"]))
            for row in e2_rows
        ])]
    business_labels = {"date": "Ngày", "time": "Giờ", "total_cost_vnd": "Tiền (VND)"}
    business = table(("Phương pháp", "Giá trị", "Đúng", "GT chuẩn hóa được", "Tỷ lệ đúng"), [
        (row["phuong_phap"], business_labels[row["truong"]], row["du_doan_dung"], row["gt_chuan_hoa_duoc"],
         f"{float(row['ty_le_dung']):.2%}" if row["ty_le_dung"] else "—")
        for row in read_csv(business_path)
    ]) if business_path.is_file() else "Chờ bảng `results/dung_gia_tri_nghiep_vu.csv` từ bước 7."
    return "\n\n".join((
        ADDENDA_START,
        "## E2 · VietOCR trên hộp GT và hộp YOLO",
        ("So trên cùng 115 ảnh test và nhãn gt_v1. VietOCR đọc hộp GT với trọng số đã khóa, lề "
         "ngang 3 px, dọc 2 px, chuyển BGR sang RGB, ghép dòng theo trục ngang (a). "
         "CER hộp YOLO lấy từ dự đoán B đã lưu. Đây là phép chẩn đoán ảnh hưởng của hộp vùng."),
        *e2,
        "## Lặp từ khi Donut giải mã tham lam (greedy)",
        ("Donut lặp “tiền hàng” ở `bxoir` và `wbfza`, lặp “cộng” và “T.Quảng” ở `vwnco`. "
         "Khoảng cách chỉnh sửa của C/B trên ba ảnh lần lượt là 160/10, 116/0 và 78/44. "
         "Năm ảnh có khoảng cách lớn nhất chiếm 402/823 phép sửa TOTAL_COST của C. "
         "Một số nhãn test cũng lặp từ, chẳng hạn nhãn `bxoir` có “Cộng tiền hàng tiền hàng”. "
         "Nhãn test đã khóa nên giữ nguyên."),
        ("Hướng phát triển sau v1.0 gồm thử `no_repeat_ngram_size`, `repetition_penalty` và "
         "rà soát nhãn lặp từ trong tập train. Kết quả v1.0 dùng giải mã tham lam và nhãn đã khóa."),
        "## Chỉ số phụ · Đúng giá trị nghiệp vụ",
        ("Chuẩn hóa GT và dự đoán bằng cùng hàm. Mẫu số của từng dòng là số ảnh có GT chuẩn hóa được. "
         "Bảng này báo riêng theo R2."),
        business,
        ADDENDA_END,
    ))


def update_report_addenda(root):
    path = root / "results/bang_bao_cao.md"
    original = path.read_bytes()
    document = original.decode("utf-8")
    start = document.find(ADDENDA_START)
    end = document.find(ADDENDA_END)
    block = report_addenda(root)
    if start < 0 and end < 0:
        updated = f"{document.rstrip()}\n\n{block}\n"
    elif 0 <= start < end:
        updated = document[:start] + block + document[end + len(ADDENDA_END):]
    else:
        raise ValueError("Mốc khối bổ sung 8.1 trong báo cáo không hợp lệ.")
    if updated.encode() != original:
        backup = root / "results/runs" / f"bang_bao_cao_backup_before_e2_{digest(original)}.md"
        replace_with_backup(path, updated.encode(), original, backup)
    return path


def run(root, val_table=None, *, confirm_g3=False):
    from .post_test import load_test

    gt, predictions = load_test(root)
    scores = {method: evaluate(gt, pred) for method, pred in predictions.items()}
    results = root / "results"
    conditions = root / "data/gt/dieu_kien_test.csv"
    versions = json.loads((root / "logs/gt_version.json").read_bytes())
    condition_sha = versions.get("dieu_kien_test_sha256")
    if condition_sha and digest(conditions.read_bytes()) != condition_sha:
        raise ValueError("Bảng điều kiện ảnh khác biên bản G3.")
    e3 = e3_scores(gt, predictions, read_csv(conditions))
    costs = cost_analysis(gt, predictions, scores)
    official = read_csv(results / "bang_chinh.csv")
    devices = {row["method"]: row["device"] for row in official}
    if devices.keys() != scores.keys() or len(official) != len(scores) or any(
        not isclose(scores[row["method"]]["summary"][key], float(row[key]))
        for row in official for key in ("macro_f1", "cer", "latency_mean_ms", "latency_median_ms")
    ):
        raise ValueError("Dự đoán test đã lưu khác bảng kết quả khóa v1.0.")
    detection = read_csv(results / "bang_detection.csv")
    val_path = val_table or root / VAL_TABLE
    val_rows, val_costs = val_scores(root, versions, read_csv(val_path) if val_table or val_path.is_file() else [])
    required_val = {(version, method) for version in ("gt_v0", "gt_v1") for method in predictions}
    if not required_val <= {(row["gt_version"], row["method"]) for row in val_rows}:
        raise ValueError("Bảng G8 thiếu dòng A/B/C cho val gt_v0 hoặc gt_v1.")
    report = build_report(scores, devices, detection, val_rows, costs, val_costs)
    report += "\n" + report_addenda(root) + "\n"
    total_cost = {method: next(row for row in scores[method]["per_field"] if row["field"] == "TOTAL_COST")
                  for method in ("B", "C")}
    counts = {key: sum(row[key] for row in costs) for key in COST_LABELS}
    lines = ["=== BAO CAO ===", "E3 | " + ", ".join(
        f"{row['nhom_E3']}={row['so_anh']}" for row in e3 if row["method"] == "A"),
        "TOTAL_COST | " + ", ".join(
            f"{method} test F1={metric(row['f1'])}, CER={metric(row['cer'])}" for method, row in total_cost.items()),
        "CER TOTAL_COST C val | " + ", ".join(f"{key}={metric(row['cer'])}" for key, row in val_costs.items()),
        "Phân loại sơ bộ C | " + ", ".join(f"{label}={counts[key]}" for key, label in COST_LABELS.items()),
        "Các ảnh có nhiều ký tự lỗi C nhất (C/B) | " + ", ".join(
            f"{row['image_id']} {row['khoang_cach_C']}/{row['khoang_cach_B']}"
            for row in costs[:5] if row["khoang_cach_C"]),
        f"Kết quả tại {results}"]
    short_report = "\n".join(lines) + "\n"
    save_outputs(root, {
        results / "e3_dieu_kien.csv": csv_content(e3),
        results / "c_total_cost_test.csv": csv_content(costs),
        results / "bang_bao_cao.md": report.encode(),
        root / "logs/phan_tich_test.md": short_report.encode(),
    }, confirm_g3)
    print(short_report, end="", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--val-table", type=Path, help="Đường dẫn bảng so sánh val đã duyệt ở G8.")
    parser.add_argument("--confirm-g3", action="store_true", help="Cho phép sao lưu và cập nhật báo cáo đã có.")
    args = parser.parse_args(argv)
    run(args.drive_root, args.val_table, confirm_g3=args.confirm_g3)


if __name__ == "__main__":
    main()
