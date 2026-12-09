"""Chấm trích xuất hóa đơn theo mục 8.1–8.3 và tổng hợp độ trễ đã ghi."""

import argparse
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean, median
import unicodedata

from rapidfuzz.distance import Levenshtein

if __package__:
    from .config import DRIVE_ROOT, FIELDS
    from .text_utils import clean
else:
    from config import DRIVE_ROOT, FIELDS
    from text_utils import clean


def load_jsonl(path):
    records = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON không hợp lệ: {exc.msg}") from exc
            key = row.get("image_id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{path}:{line_no}: image_id phải là chuỗi có giá trị.")
            if key in records:
                raise ValueError(f"{path}:{line_no}: trùng image_id {key!r}.")
            records[key] = row
    return records


def paired_images(gt, pred):
    missing = sorted(gt.keys() - pred.keys())
    extra = sorted(pred.keys() - gt.keys())
    issues = []
    if missing:
        issues.append(f"Thiếu {len(missing)} ảnh trong pred: {', '.join(missing[:10])}")
    if extra:
        issues.append(f"Thừa {len(extra)} ảnh trong pred: {', '.join(extra[:10])}")
    if issues:
        raise ValueError(". ".join(issues))
    if not gt:
        raise ValueError("GT không có ảnh để chấm.")
    return ((key, truth, pred[key]) for key, truth in gt.items())


def validate_method(pred, method):
    for key, record in pred.items():
        if record.get("method") != method:
            raise ValueError(f"{key}: method trong pred là {record.get('method')!r}, cần {method!r}.")


def cleaned_fields(record, context):
    values = record.get("fields")
    if not isinstance(values, dict) or set(values) != set(FIELDS):
        raise ValueError(f"{context}: fields phải chứa đúng bốn trường {', '.join(FIELDS)}.")
    for field, value in values.items():
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{context}: {field} phải là chuỗi hoặc null.")
    return {field: clean(value) for field, value in values.items()}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def precision_recall(tp, fp, fn):
    return ratio(tp, tp + fp) or 0.0, ratio(tp, tp + fn) or 0.0


def summarize(rows):
    has_truth = sum(row["gt"] is not None for row in rows)
    tp = sum(row["gt"] is not None and row["match"] for row in rows)
    fp = sum(row["pred"] is not None and not row["match"] for row in rows)
    fn = has_truth - tp
    edits = sum(row["distance"] for row in rows)
    truth_chars = sum(len(row["gt"] or "") for row in rows)
    precision, recall = precision_recall(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": ratio(2 * tp, 2 * tp + fp + fn) or 0.0, "exact_match": ratio(tp, has_truth),
            "cer": ratio(edits, truth_chars), "edit_distance_sum": edits, "gt_characters": truth_chars,
            "gt_fields": has_truth}


def without_diacritics(text):
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(char for char in unicodedata.normalize("NFD", text) if unicodedata.category(char) != "Mn")


def supplementary(field, rows):
    pairs = [(without_diacritics(row["gt"]), without_diacritics(row["pred"])) for row in rows]
    errors = sum(Levenshtein.distance(gt, pred) for gt, pred in pairs)
    gt_chars = sum(len(gt) for gt, _ in pairs)
    soft = None
    if field in ("SELLER", "ADDRESS"):
        with_gt = [row for row in rows if row["gt"] is not None]
        soft = ratio(sum(row["distance"] * 10 <= len(row["gt"]) for row in with_gt), len(with_gt))
    return {"field": field, "cer_without_diacritics": ratio(errors, gt_chars), "soft_exact_match": soft}


def evaluate(gt, pred):
    details = []
    latencies = []
    full_gt = correct_receipts = failures = 0
    for key, truth_row, pred_row in paired_images(gt, pred):
        truth = cleaned_fields(truth_row, f"{key} (GT)")
        predictions = cleaned_fields(pred_row, f"{key} (pred)")
        error = pred_row.get("error")
        if "error" not in pred_row or (error is not None and not isinstance(error, str)):
            raise ValueError(f"{key}: pred.error phải là chuỗi hoặc null.")
        if error is not None:
            if any(value is not None for value in pred_row["fields"].values()):
                raise ValueError(f"{key}: ảnh có error phải ghi cả bốn trường pred là null.")
            failures += 1
        latency = pred_row.get("latency_ms")
        if "latency_ms" not in pred_row or (
            latency is not None and (type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0)
        ):
            raise ValueError(f"{key}: latency_ms phải là số hữu hạn không âm hoặc null khi chưa đo.")
        if latency is not None:
            latencies.append(latency)
        if all(value is not None for value in truth.values()):
            full_gt += 1
            correct_receipts += truth == predictions
        for field in FIELDS:
            expected, actual = truth[field], predictions[field]
            distance = Levenshtein.distance(expected or "", actual or "")
            details.append({"image_id": key, "field": field, "gt": expected, "pred": actual,
                            "distance": distance, "cer": ratio(distance, len(expected or "")),
                            "match": expected == actual})
    groups = {field: [row for row in details if row["field"] == field] for field in FIELDS}
    per_field = [{"field": field, **summarize(rows)} for field, rows in groups.items()]
    summary = summarize(details)
    summary.update(micro_f1=summary.pop("f1"), macro_f1=mean(row["f1"] for row in per_field),
                   receipt_accuracy=ratio(correct_receipts, full_gt), eligible_receipts=full_gt,
                   correct_receipts=correct_receipts, images=len(gt), images_with_error=failures,
                   latency_mean_ms=mean(latencies) if latencies else None,
                   latency_median_ms=median(latencies) if latencies else None)
    return {"summary": summary, "per_field": per_field, "detail": details,
            "supplemental": [supplementary("ALL", details),
                             *(supplementary(field, rows) for field, rows in groups.items())]}


def write_csv(path, rows, *, exclusive=False):
    with StringIO(newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x" if exclusive else "w", encoding="utf-8-sig", newline="") as output:
            output.write(target.getvalue())


def make_run_dir(parent, stem):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = parent / f"{stem}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def score_files(method, split, gt_path, pred_path, parent):
    gt, pred = load_jsonl(gt_path), load_jsonl(pred_path)
    validate_method(pred, method)
    result = evaluate(gt, pred)
    stem = f"{method}_{split}"
    output = make_run_dir(parent, stem)
    for name, rows in result.items():
        destination = output / f"{stem}_{name}.csv"
        write_csv(destination, [rows] if name == "summary" else rows)
        print(destination)
    return output, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("A", "B", "C"), required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--gt", type=Path, help="Ghi rõ tệp GT nếu ở ngoài data/gt.")
    parser.add_argument("--pred", type=Path, help="Ghi rõ tệp dự đoán nếu ở ngoài preds.")
    parser.add_argument("--output-dir", type=Path, help="Thư mục cha của các lượt, mặc định DRIVE_ROOT/results/runs.")
    args = parser.parse_args(argv)
    stem = f"{args.method}_{args.split}"
    score_files(args.method, args.split, args.gt or args.drive_root / "data/gt" / f"gt_{args.split}.jsonl",
                args.pred or args.drive_root / "preds" / f"{stem}.jsonl",
                args.output_dir or args.drive_root / "results/runs")


if __name__ == "__main__":
    main()
