"""Báo cáo G8 của Donut và bảng so sánh từ các dự đoán val chính thức."""

import csv
from collections import Counter
import json
from pathlib import Path
import re

from rapidfuzz.fuzz import ratio

from .config import FIELDS
from .donut_prepare import TAGS
from .evaluate import evaluate, load_jsonl, make_run_dir, paired_images, validate_method, without_diacritics, write_csv
from .official_val import B_CONFIG, approved_predictions, digest, latest, prediction_path, publish, stage
from .prepare_data import write_new

REVIEW_FIELDS = ("ADDRESS", "TOTAL_COST")
TOKENS = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
KEYWORDS = {
    "ADDRESS": re.compile(r"\b(?:dia chi|d c|dc|duong|phuong|quan|huyen|thi xa|thanh pho|tp|tinh|so)\b"),
    "TOTAL_COST": re.compile(r"\b(?:tong so tien thanh toan|tong tien phai thanh toan|tong tien phai t t toan|"
                             r"tong tien thanh toan|tong thanh toan|tong tien|tong cong|thanh toan|total|vnd|d)\b"),
}
TRUNCATED = re.compile(r"<[^>]*$")


def words(value):
    return " ".join(TOKENS.findall(without_diacritics(value).casefold()))


def classify(field, gt, pred, raw, hit_limit, error, evidence):
    expected, actual = words(gt), words(pred)
    start, end = TAGS[FIELDS.index(field)]
    raw = raw or ""
    unclosed = raw.rfind(start) > raw.rfind(end)
    tail = raw.rsplit(start, 1)[-1].split("<", 1)[0] if unclosed else ""
    partial = words(tail)
    gt_kw, pred_kw = Counter(KEYWORDS[field].findall(expected)), Counter(KEYWORDS[field].findall(actual))
    gt_content = " ".join(KEYWORDS[field].sub(" ", expected).split())
    pred_content = " ".join(KEYWORDS[field].sub(" ", actual).split())
    def label(kind, reason):
        return {"loai_loi": kind, "ly_do": reason, "xac_minh_ao_giac": ""}

    if ((unclosed and (hit_limit or (partial and len(partial) < len(expected) and expected.startswith(partial))))
            or (hit_limit and actual and expected.startswith(actual) and actual != expected)
            or (hit_limit and raw.endswith(start[:-1]) and TRUNCATED.search(raw))):
        return label("cat_cut", "Chuỗi sinh hoặc nội dung trường bị dừng ở phần đầu giá trị.")
    if error:
        return label("parse_fail" if error == "parse_fail" else "loi_suy_luan", error)
    if not actual:
        return label("thieu_gia_tri", "Trường dự đoán không có nội dung.")
    if expected != actual and Counter(expected.split()) == Counter(actual.split()):
        return label("dao_thu_tu", "Cùng các thành phần nhưng khác thứ tự.")
    if gt_content and gt_content == pred_content and gt_kw != pred_kw:
        missing, extra = bool(gt_kw - pred_kw), bool(pred_kw - gt_kw)
        kind = "thieu_va_thua_tu_khoa" if missing and extra else "thieu_tu_khoa" if missing else "thua_tu_khoa"
        return label(kind, "Phần giá trị trùng sau khi bỏ các từ khóa đã định nghĩa.")
    if len(actual.split()) >= 2 and expected.startswith(actual + " "):
        return label("cat_cut", "Giá trị khớp phần đầu của nhãn và thiếu phần cuối.")
    if expected and (ratio(expected, actual) >= 80 or (
        field == "TOTAL_COST" and re.search(r"\d", expected) and re.search(r"\d", actual)
        and re.sub(r"\d+(?: \d+|[.,]\d+)*", "#", expected) == re.sub(r"\d+(?: \d+|[.,]\d+)*", "#", actual)
    )):
        return label("sai_so_ky_tu", "Dạng giá trị hoặc phần lớn ký tự trùng, nhưng khác chữ, số hoặc dấu.")

    image_text = " ".join(words(line) for line in evidence).strip()
    if image_text and f" {actual} " in f" {image_text} ":
        return label("khac", "Giá trị xuất hiện trong chữ OCR của ảnh nhưng khác nhãn trường.")
    if image_text and set(pred_content.split()) - set(f"{expected} {image_text}".split()):
        return label("nghi_ao_giac", "Có nội dung mới chưa thấy trong OCR và nhãn. Cần mở ảnh để xác minh.")
    return label("can_doi_chieu_anh", "Chưa đủ bằng chứng để kết luận nội dung có xuất hiện trong ảnh hay không.")


def official_ab(root):
    receipt = root / "logs/val_official.json"
    if receipt.exists():
        return approved_predictions(root)
    # Repo cũ có thể đã công bố tệp đúng mà chưa ghi biên bản. Đối chiếu trực tiếp với hai lượt đã khóa.
    runs = root / "results/runs"
    references = {"A": latest(runs, "A_round2_val_*/A_val.jsonl"),
                  "B": latest(runs, f"B_margin_val_*/{B_CONFIG}/B_val.jsonl")}
    paths = {method: prediction_path(root, method) for method in references}

    def contents(path):
        return {key: {name: value for name, value in row.items() if name != "latency_ms"}
                for key, row in load_jsonl(path).items()}

    mismatches = [method for method, path in paths.items() if not path.is_file()
                  or contents(path) != contents(references[method])]
    if mismatches:
        raise FileNotFoundError(f"CẦN XÁC NHẬN – G3: bản A/B tại preds/ chưa khớp lượt đã khóa "
                                f"({', '.join(mismatches)}).")
    return paths


def metrics_row(method, scores):
    summary = scores["summary"]
    supplemental = next(row for row in scores["supplemental"] if row["field"] == "ALL")
    return {"method": method, **{key: summary[key] for key in ("macro_f1", "micro_f1", "cer")},
            "cer_without_diacritics": supplemental["cer_without_diacritics"],
            **{f"em_{row['field']}": row["exact_match"] for row in scores["per_field"]},
            "receipt_accuracy": summary["receipt_accuracy"]}


def save_examples(path, columns, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analysis_rows(root, gt, predictions, generations, detail):
    ocr_path = root / "cache/ppocr_val.jsonl"
    ocr = load_jsonl(ocr_path) if ocr_path.is_file() else {}
    examples, classified = [], []
    seen = Counter()
    for score in detail:
        if score["match"]:
            continue
        key, field = score["image_id"], score["field"]
        gold = gt[key]["fields"][field]
        row = predictions[key]
        generated = generations[key]
        example = {"image_id": key, "field": field, "gt": gold, "pred": row["fields"][field],
                   "raw_sequence": generated["raw_sequence"], "generated_tokens": generated["generated_tokens"],
                   "hit_token_limit": generated["hit_token_limit"], "error": row["error"]}
        if seen[field] < 5:
            examples.append(example)
            seen[field] += 1
        if field in REVIEW_FIELDS:
            evidence = [item["text"] for item in ocr.get(key, {}).get("lines", []) if item.get("text")]
            decision = classify(field, gold, example["pred"], example["raw_sequence"], example["hit_token_limit"],
                                row["error"], evidence)
            classified.append({**example, **decision, "ocr_text": " | ".join(evidence),
                               "image_path": str(root / "data/images_pre" / key)})
    return examples, classified


EXAMPLE_COLUMNS = ("image_id", "field", "gt", "pred", "raw_sequence", "generated_tokens", "hit_token_limit", "error")


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def report(root, generation_path, *, confirm_g3_ab=False):
    gt_path = root / "data/gt/gt_val.jsonl"
    gt = load_jsonl(gt_path)
    predictions = load_jsonl(prediction_path(root, "C"))
    generations = load_jsonl(generation_path)
    validate_method(predictions, "C")
    paired_images(predictions, generations)
    scores = evaluate(gt, predictions)
    output = make_run_dir(root / "results/runs", "G8_C_val")
    for name, rows in scores.items():
        write_csv(output / f"C_val_{name}.csv", [rows] if name == "summary" else rows, exclusive=True)
    examples, classified = analysis_rows(root, gt, predictions, generations, scores["detail"])
    save_examples(output / "C_val_vi_du_sai.csv", EXAMPLE_COLUMNS, examples)
    save_examples(output / "C_val_phan_loai.csv",
                  (*EXAMPLE_COLUMNS, "loai_loi", "ly_do", "xac_minh_ao_giac", "ocr_text", "image_path"), classified)
    counts = Counter((row["field"], row["loai_loi"]) for row in classified)
    save_examples(output / "C_val_dem_loi.csv", ("field", "loai_loi", "count"),
                  [{"field": field, "loai_loi": kind, "count": n} for (field, kind), n in sorted(counts.items())])
    parse_fail = sum(row["error"] == "parse_fail" for row in predictions.values())
    summary = scores["summary"]
    short = [f"C | {len(gt)} ảnh | parse_fail={parse_fail} | lỗi suy luận khác={summary['images_with_error'] - parse_fail}",
             f"C | macro F1={fmt(summary['macro_f1'])} | CER={fmt(summary['cer'])}"]
    try:
        try:
            ab = official_ab(root)
        except FileNotFoundError:
            if not confirm_g3_ab:
                raise
            publish(root, stage(root, None, None), confirmed=True)
            ab = official_ab(root)
        compare = []
        for method, path in ab.items():
            rows = load_jsonl(path)
            validate_method(rows, method)
            compare.append(metrics_row(method, evaluate(gt, rows)))
        compare.append(metrics_row("C", scores))
    except (OSError, ValueError) as error:
        short.append(f"Bảng A/B/C đang chờ dự đoán A/B chính thức: {error}")
        compare = []
    else:
        table = output / "val_so_sanh_ABC.csv"
        write_csv(table, compare, exclusive=True)
        short.append(f"Bảng A/B/C: {table}")
        for row in compare:
            short.append(f"{row['method']} | macro F1={fmt(row['macro_f1'])} | micro F1={fmt(row['micro_f1'])} "
                         f"| CER={fmt(row['cer'])} | CER bỏ dấu={fmt(row['cer_without_diacritics'])} "
                         f"| Receipt Accuracy={fmt(row['receipt_accuracy'])}")
    short.extend(f"{field}: " + (", ".join(f"{kind}={n}" for (name, kind), n in sorted(counts.items()) if name == field)
                                or "0 trường sai") for field in REVIEW_FIELDS)
    short.append(f"Báo cáo đầy đủ: {output / 'bao_cao.md'}")
    short.append("CẦN XÁC NHẬN – G8: chờ leader xem kết quả val của C.")
    state_path = root / "logs/gt_version.json"
    version = json.loads(state_path.read_text(encoding="utf-8")).get("version") if state_path.is_file() else "chưa ghi"
    if version == "gt_v1":
        version = "gt_v0"  # Notebook G8 vẫn chấm gt_val.jsonl. gt_val_v1.jsonl do bước 1.7 chấm riêng.
    lines = ["=== BAO CAO ===", *short, "", f"GT: {version} | SHA-256: {digest(gt_path.read_bytes())}",
             f"Chuỗi sinh thô đủ mọi ảnh: {generation_path}",
             "Nghi ảo giác là cờ sàng lọc theo OCR. Cột xac_minh_ao_giac để trống cho đối chiếu trực tiếp trên ảnh."]
    if compare:
        columns = tuple(compare[0])
        lines.extend(("", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"))
        for row in compare:
            lines.append("| " + " | ".join(str(row[key]) if key == "method" else fmt(row[key]) for key in columns) + " |")
    for field in FIELDS:
        lines.extend(("", field))
        lines.extend(f"- {row['image_id']} | GT={row['gt']!r} | pred={row['pred']!r} | chuỗi sinh={row['raw_sequence']!r}"
                     for row in examples if row["field"] == field)
    content = ("\n".join(lines) + "\n").encode()
    write_new(output / "bao_cao.md", content)
    write_new(root / "logs" / f"{output.name}.md", content)
    print("\n".join(("=== BAO CAO ===", *short)), flush=True)
