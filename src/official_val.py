"""Tạo và công bố A/B val theo quyết định G8 ngày 09/12/2026."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import DRIVE_ROOT
from .evaluate import load_jsonl, make_run_dir, score_files
from .method_a_ppocr import apply_rules, cached_split, save_rows
from .prepare_data import write_new

B_CONF = 0.40
B_MARGIN_X = 3
B_MARGIN_Y = 2
B_IMGSZ = 960
B_CONFIG = f"h{B_MARGIN_X}px_v{B_MARGIN_Y}_conf{B_CONF:.2f}"
G8_SCORES = {"A": (0.1672, 0.4896), "B": (0.2277, 0.2951)}
METHODS = tuple(G8_SCORES)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def prediction_path(root, method):
    return root / "preds" / f"{method}_val.jsonl"


def approved_predictions(root):
    record = json.loads((root / "logs/val_official.json").read_text(encoding="utf-8"))
    paths = {method: prediction_path(root, method) for method in METHODS}
    if any(digest(path.read_bytes()) != record["pred_sha256"][method] for method, path in paths.items()):
        raise ValueError("Tệp dự đoán chính thức đã đổi kể từ khi công bố.")
    return paths


def latest(parent, pattern):
    paths = sorted(parent.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"Không thấy lượt G8 ở {parent / pattern}")
    return paths[-1]


def stage(root, a_profile, b_cache):
    runs = root / "results/runs"
    a_profile = a_profile or latest(runs, "A_round2_val_*/rules_from_train.json")
    b_cache = b_cache or latest(runs, f"B_margin_val_*/{B_CONFIG}/B_val.jsonl")
    if b_cache.parent.name != B_CONFIG:
        raise ValueError(f"Cache B phải ở thư mục cấu hình {B_CONFIG}.")
    output = make_run_dir(runs, "AB_val_official")
    profile = a_profile.read_bytes()
    write_new(output / "rules_from_train.json", profile)
    ids, cache = cached_split(root, "val", create=False)
    apply_rules(cache, ids, output / "A_val.jsonl", profile=json.loads(profile), include_cached_latency=False)
    boxes = load_jsonl(b_cache)
    if set(ids) != boxes.keys() or any(box["conf"] <= B_CONF for row in boxes.values() for box in row["boxes"]):
        raise ValueError("Cache B khác tập val hoặc ngưỡng đã duyệt.")
    save_rows(output / "B_val.jsonl", [dict(boxes[key], latency_ms=None) for key in ids])
    summary = []
    gt = root / "data/gt/gt_val.jsonl"
    for method in METHODS:
        _, result = score_files(method, "val", gt, output / f"{method}_val.jsonl", output)
        scores = result["summary"]
        actual = scores["macro_f1"], scores["cer"]
        if tuple(round(value, 4) if value is not None else None for value in actual) != G8_SCORES[method]:
            raise ValueError(f"Điểm {method} khác G8: {actual}. Kiểm tra nguồn ở {output}.")
        summary.append(f"{method}: macro F1={actual[0]:.4f}, CER={actual[1]:.4f}, lỗi ảnh={scores['images_with_error']}")
    manifest = {"run": str(output), "A_profile": str(a_profile), "A_profile_sha256": digest(profile),
                "B_cache": str(b_cache),
                "pred_sha256": {method: digest((output / f"{method}_val.jsonl").read_bytes()) for method in METHODS}}
    write_new(output / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    report = "\n".join(("=== BAO CAO ===", *summary, f"Lượt chính thức: {output}")) + "\n"
    write_new(root / "logs" / f"{output.name}.md", report.encode())
    print(report, end="", flush=True)
    return output


def replace_with_backup(target, content, original, backup):
    write_new(backup, original)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        temporary.write(content)
        path = Path(temporary.name)
    try:
        if target.read_bytes() != original:
            raise FileExistsError(f"Tệp vừa thay đổi: {target}.")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)


def publish(root, output, confirmed):
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = root / "logs/val_official.json"
    if receipt.exists() and json.loads(receipt.read_bytes())["pred_sha256"] != manifest["pred_sha256"]:
        raise FileExistsError(f"CẦN XÁC NHẬN – G3: đã có lượt chính thức khác ở {receipt}.")
    items = []
    for method in METHODS:
        target = prediction_path(root, method)
        content = (output / f"{method}_val.jsonl").read_bytes()
        if digest(content) != manifest["pred_sha256"][method]:
            raise ValueError(f"Nội dung dự đoán {method} khác bản đã chấm.")
        original = target.read_bytes() if target.exists() else None
        items.append((target, content, original))
    conflicts = [target for target, content, old in items if old is not None and old != content]
    if conflicts and not confirmed:
        raise FileExistsError(f"CẦN XÁC NHẬN – G3: {', '.join(map(str, conflicts))}. "
                              f"Sau khi duyệt, dùng --publish-run {output} --confirm-g3.")
    for target, content, old in items:
        if target not in conflicts:
            write_new(target, content)
            continue
        replace_with_backup(target, content, old, output / "backup_before_g3" / target.name)
    if not receipt.exists():
        write_new(receipt, manifest_path.read_bytes())
    print(f"BAO CAO | Đã công bố preds/A_val.jsonl và preds/B_val.jsonl | {receipt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--a-profile", type=Path, help="Tệp rules_from_train.json từ lượt A vòng 2 đã duyệt.")
    parser.add_argument("--b-cache", type=Path, help=f"B_val.jsonl trong cấu hình {B_CONFIG}.")
    parser.add_argument("--publish-run", type=Path, help="Thư mục AB_val_official đã chấm và được duyệt.")
    parser.add_argument("--confirm-g3", action="store_true")
    args = parser.parse_args()
    if args.confirm_g3 and not args.publish_run:
        parser.error("--confirm-g3 cần đi kèm --publish-run của bản đã xem.")
    root = args.drive_root
    output = args.publish_run or stage(root, args.a_profile, args.b_cache)
    publish(root, output, args.confirm_g3)


if __name__ == "__main__":
    main()
