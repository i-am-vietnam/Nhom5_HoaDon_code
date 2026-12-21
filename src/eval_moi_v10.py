"""Chấm một lần từ dự đoán v1.0 đã lưu. Không có đường chạy mô hình."""
import argparse
from pathlib import Path
import json

from .build_gt_moi import verify
from .config import DRIVE_ROOT
from .evaluate import evaluate, load_jsonl, ratio, validate_method, write_csv
from .normalize_business import normalize
from .prepare_data import write_new


def scores(split, method, gt, pred):
    selected = {k: pred[k] for k in gt}
    validate_method(selected, method)
    result = evaluate(gt, selected)
    s = result["summary"]
    row = dict(split=split, method=method, images=len(gt), errors=s["images_with_error"],
               macro_f1=s["macro_f1"], cer=s["cer"])
    row.update({"f1_"+r["field"]: r["f1"] for r in result["per_field"]})
    norm = [(normalize(gt[k]), normalize(selected[k])) for k in gt]
    for attr in ("date", "total_cost_vnd"):
        valid = [a[attr] == b[attr] for a, b in norm if a[attr] is not None]
        row[attr+"_n"] = len(valid)
        row[attr+"_pct"] = ratio(sum(valid)*100, len(valid))
    return row


def run(root):
    target = root / "results/moi_v10.csv"
    if target.exists():
        print("Đã có kết quả, không chấm lại.", target)
        return
    lock = json.loads((root/"logs/test_v1.0_started.json").read_text(encoding="utf8"))
    if lock["tag"] != "v1.0" or lock["C"]["epoch"] != 8:
        raise ValueError("Sai bản khóa.")
    gt = {}
    for split in ("test_seen", "test_unseen"):
        verify(root, split)
        gt[split] = load_jsonl(root/f"data/gt/gt_moi_{split}.jsonl")
    pred = {m: load_jsonl(root/f"preds/{m}_moi.jsonl") for m in "ABC"}
    for m, rows in pred.items():
        validate_method(rows, m)
        if any(truth.keys()-rows.keys() for truth in gt.values()):
            raise ValueError(f"Thiếu dự đoán {m}. Không chấm thiếu ảnh.")
    with (root/"logs/moi_v10_started.json").open("x", encoding="utf8") as out:
        out.write((root/"logs/gt_moi.json").read_text(encoding="utf8"))
    results = [scores(split, m, truth, pred[m]) for split, truth in gt.items() for m in "ABC"]
    write_csv(target, results, exclusive=True)
    write_new(root/"logs/moi_v10.csv", target.read_bytes())
    print(target.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
