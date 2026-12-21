"""Chấm một lần R3 đã khóa, chỉ dùng dự đoán có sẵn."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, date
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess

from .apply_kiem_tra_test import verified_gt
from .build_gt_moi import VN, json_bytes
from .config import DRIVE_ROOT
from .eval_e4 import labels
from .evaluate import load_jsonl, paired_images, validate_method
from .normalize_business import csv_content, export_contents, normalize
from .test_v21 import CODE, digest, publish
from .v22_rules import DAY, MONEY, FLAGS, combine
from .v22_val import flag_stats, pct

LOCK = CODE/"logs/test_lock_v2.2.json"
SPLITS = ("test", "test_seen", "test_unseen", "e4")
METHODS = ("A", "B", "C", "C21")


def verify(root):
    def git(*args):
        return subprocess.run(["git", *args], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip()

    commit = git("rev-parse", "refs/tags/v2.2^{commit}")
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--", "src", "logs/test_lock_v2.2.json"):
        raise ValueError("Cần mã sạch đúng thẻ v2.2.")
    lock = json.loads(LOCK.read_bytes())
    if lock["rule"] != "R3" or list(FLAGS) != lock["flags"]:
        raise ValueError("Sai luật hoặc cờ.")
    for name, expected in lock["code_sha256"].items():
        if sha256((CODE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Mã nguồn đã đổi ở {name}.")
    for name, expected in lock["sha256"].items():
        if digest(root/name) != expected:
            raise ValueError(f"Khác bản khóa ở {name}.")
    return commit, lock


def targets(root):
    groups = {"test": load_jsonl(root/"data/gt/gt_test_v1.jsonl"), **verified_gt(root)}
    truth = {s: {k: normalize(r) for k, r in rows.items()} for s, rows in groups.items()}
    with redirect_stdout(StringIO()):
        e4 = labels((root/"data/e4/raw/test_image.xlsx").read_bytes())
    truth["e4"] = {k: {DAY: None if r["status"] == "unreadable_timestamp" else r["TIMESTAMP"],
                       MONEY: None if r["status"] == "unreadable_total_cost" else r["TOTAL_COST"]}
                   for k, r in e4.items()}
    if [len(truth[s]) for s in SPLITS] != [115, 41, 39, 30]:
        raise ValueError("Sai số ảnh.")
    return truth


def predictions(root, groups):
    data = {}
    for split in SPLITS:
        preds = {}
        for method in METHODS:
            suffix = split
            if split.startswith("test_"):
                suffix = "moi_"+split if method == "C21" else "moi"
            rows = load_jsonl(root/f"preds/{method}_{suffix}.jsonl")
            if suffix == "moi":
                rows = {k: rows[k] for k in groups[split]}
            validate_method(rows, method)
            paired_images(groups[split], rows)
            preds[method] = rows
        data[split] = {k: {m: preds[m][k] for m in METHODS} for k in groups[split]}
    return data


def evaluate_once(groups, data, today, rule):
    table, warnings, exports, all_cases = [], [], {}, []
    for split, truth in groups.items():
        pred = data[split]
        combined = {k: combine(pred[k], rule, today) for k in truth}
        exports[split] = list(combined.values())
        cases = [(split, truth[k], combined[k]) for k in truth]
        all_cases.extend(cases)
        stats = list(flag_stats(cases, rule, today, splits=(split,)))
        warnings.extend(stats)
        summary = stats[-1]
        for method in (*METHODS, "v2.2"):
            fused = method == "v2.2"
            rows = combined if fused else {k: normalize(pred[k][method]) for k in truth}
            row = dict(split=split, method=method, images=len(rows))
            for attr in (DAY, MONEY):
                valid = [rows[k][attr] == gt[attr] for k, gt in truth.items() if gt[attr] is not None]
                row[attr+"_n"] = len(valid)
                row[attr+"_correct"] = sum(valid)
                row[attr+"_pct"] = pct(sum(valid), len(valid))
            for key in ("flagged_images", "image_pct", "flagged_fields", "wrong_fields", "tp",
                        "precision_pct", "recall_pct"):
                row[key] = summary[key] if fused else None
            table.append(row)
    warnings.extend(flag_stats(all_cases, rule, today, splits=("chung",)))
    return dict(table=table, warnings=warnings, exports=exports)


def outputs(root, result):
    files = {root/"results/bang_v22.csv": csv_content(result["table"]),
             root/"results/co_v22_test.csv": csv_content(result["warnings"])}
    for split, rows in result["exports"].items():
        files.update(export_contents(root/f"exports/v22_{split}", rows))
    return files


def run(root):
    commit, lock = verify(root)
    logs = root/"logs"
    start = logs/"test_v2.2_started.json"
    done = logs/"test_v2.2_done.json"
    cache = root/"exports/.v22_checkpoint.json"
    if done.exists():
        for path, h in json.loads(done.read_bytes())["files"].items():
            if digest(root/path) != h:
                raise ValueError(f"Kết quả đã đổi {path}. Không chấm lại.")
        print("Đã hoàn tất, không chấm lại.")
    else:
        if not start.exists():
            if cache.exists() or any((root/"exports").glob("v22_*")) or any(
                    (root/"results"/p).exists() for p in ("bang_v22.csv", "co_v22_test.csv")):
                raise ValueError("Đã có tệp đầu ra ngoài biên bản.")
            groups = targets(root)
            data = predictions(root, groups)
            stamp = dict(commit=commit, lock=digest(LOCK), day=datetime.now(VN).date().isoformat())
            with start.open("xb") as f:
                f.write(json_bytes(stamp))
            result = evaluate_once(groups, data, date.fromisoformat(stamp["day"]), lock["rule"])
            publish(cache, json.dumps(result, ensure_ascii=False, allow_nan=False).encode())
        else:
            stamp = json.loads(start.read_bytes())
            if stamp["commit"] != commit or stamp["lock"] != digest(LOCK) or not cache.exists():
                raise RuntimeError("Lượt đã bắt đầu nhưng thiếu kết quả hợp lệ. Không tự chấm lại.")
            result = json.loads(cache.read_bytes())
        files = outputs(root, result)
        for path, content in files.items():
            publish(path, content)
            if path.read_bytes() != content:
                raise IOError(path)
        publish(done, json_bytes(dict(**stamp, files={p.relative_to(root).as_posix(): digest(p) for p in files})))
    print("BAO CAO", (root/"results/bang_v22.csv").read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--run", action="store_true", help="Chấm đúng một lượt đã xác nhận")
    args = parser.parse_args()
    if args.run:
        run(args.root)
    else:
        verify(args.root)
        predictions(args.root, targets(args.root))
        print("Đủ dữ liệu, chưa chấm.")


if __name__ == "__main__":
    main()
