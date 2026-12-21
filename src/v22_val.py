"""Chọn luật và đo cờ trên val, không đọc nhãn hoặc dự đoán test MC-OCR."""
import argparse
from datetime import datetime
from pathlib import Path
from statistics import mean

from .build_gt_moi import VN
from .c21_val import labels
from .config import DRIVE_ROOT
from .evaluate import load_jsonl, paired_images, validate_method
from .normalize_business import csv_content, normalize
from .prepare_data import write_new
from .v22_rules import RULES, FLAGS, DAY, MONEY, combine


def load_predictions(root, split, gt):
    if split not in ("val", "val_moi"):
        raise ValueError("Chỉ chấp nhận hai tập val.")
    selected = {}
    for method in ("A", "B", "C21"):
        suffix = "moi" if split == "val_moi" and method != "C21" else split
        data = load_jsonl(root/f"preds/{method}_{suffix}.jsonl")
        if suffix == "moi":
            data = {k: data[k] for k in gt}
        paired_images(gt, data)
        validate_method(data, method)
        selected[method] = data
    return {k: {m: rows[k] for m, rows in selected.items()} for k in gt}


def pct(count, n):
    return 100*count/n if n else None


def evaluate_rule(rule, datasets, today):
    row = dict(rule=rule)
    cases = []
    for split, (gt, predictions) in datasets.items():
        rows = [(normalize(gt[k]), combine(predictions[k], rule, today)) for k in gt]
        cases.extend((split, target, out) for target, out in rows)
        for field in (DAY, MONEY):
            valid = [out[field] == target[field] for target, out in rows if target[field] is not None]
            if not valid:
                raise ValueError(f"Không có nhãn chuẩn hóa được cho {field} ở {split}.")
            prefix = split+"_"+field
            row[prefix+"_n"] = len(valid)
            row[prefix+"_correct"] = sum(valid)
            row[prefix+"_pct"] = pct(sum(valid), len(valid))
    row["score"] = mean(v for k, v in row.items() if k.endswith("_pct"))
    return row, cases


def flag_stats(cases, rule, today, *, splits=("val", "val_moi", "chung")):
    """Tỷ lệ ảnh dùng mọi ảnh. P/R đếm từng (ảnh, trường) có nhãn chuẩn hóa được."""
    for split in splits:
        rows = [(gt, out) for s, gt, out in cases if s == split or split == "chung"]
        for name in (*FLAGS, "gop"):
            active = FLAGS if name == "gop" else {name: FLAGS[name]}
            images = fired = errors = tp = eligible = 0
            for gt, out in rows:
                marked = {active[f] for f in out["flags"] if f in active}
                images += bool(marked)
                for field in set(active.values()):
                    if gt[field] is None:
                        continue
                    eligible += 1
                    wrong = gt[field] != out[field]
                    fired += field in marked
                    errors += wrong
                    tp += wrong and field in marked
            yield dict(rule=rule, ngay_danh_gia=today.isoformat(), split=split, flag=name,
                       images=len(rows), flagged_images=images, image_pct=pct(images, len(rows)),
                       eligible_fields=eligible, flagged_fields=fired, wrong_fields=errors, tp=tp,
                       precision_pct=pct(tp, fired), recall_pct=pct(tp, errors))


def run(root):
    today = datetime.now(VN).date()
    datasets = {s: (gt, load_predictions(root, s, gt)) for s, gt in labels(root).items()}
    results = [evaluate_rule(rule, datasets, today) for rule in RULES]
    winner, cases = max(results, key=lambda result: result[0]["score"])
    table = [r for r, _ in results]
    flags = list(flag_stats(cases, winner["rule"], today))
    for name, data in [("luat", table), ("co", flags)]:
        write_new(root/f"results/v22_val_{name}.csv", csv_content(data))
    print("BAO CAO", today, "Đề xuất", winner["rule"], "Chưa khóa.")
    print(csv_content(table).decode("utf-8-sig"))
    print(csv_content([r for r in flags if r["split"] == "chung"]).decode("utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
