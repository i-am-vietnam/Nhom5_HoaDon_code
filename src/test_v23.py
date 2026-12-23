"""10.6c. Một lượt C23, khôi phục theo từng ảnh, không chạy lại A/B/C/C21."""
import argparse
from contextlib import redirect_stdout
from datetime import date, datetime
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import subprocess

from . import eval_e4
from .apply_kiem_tra_test import verified_gt
from .build_gt_moi import VN, json_bytes
from .config import DRIVE_ROOT, FIELDS
from .donut_train import predict_fields
from .evaluate import cleaned_fields, load_jsonl, paired_images, validate_method
from .method_c_donut import load_checkpoint
from .run_test import measured_rows, warm_model
from .test_v21 import CODE, FOLDERS, digest, publish
from .test_v22 import predictions, SPLITS
from .v22_rules import FLAGS

LOCK = CODE/"logs/test_lock_v2.3.json"
START = "logs/test_v2.3_started.json"
DONE = "logs/test_v2.3_done.json"
PROGRESS = "preds/C23_progress"


def suffix(split):
    return "moi_"+split if split.startswith("test_") else split


def output(split):
    return f"preds/C23_{suffix(split)}.jsonl"


def verify(root, torch):
    def git(*args):
        return subprocess.run(["git", *args], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip()

    commit = git("rev-parse", "refs/tags/v2.3^{commit}")
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--", "src", "logs/test_lock_v2.3.json",
                                                "requirements.txt", "requirements-nodeps.txt"):
        raise RuntimeError("Cần bản mã sạch đúng thẻ v2.3.")
    lock = json.loads(LOCK.read_bytes())
    if (lock["tag"] != "v2.3" or lock["rule"] != "R3" or lock["flags"] != list(FLAGS)
            or lock["epoch"] != 4 or lock["size"] != [1920, 1440] or lock["max_length"] != 191
            or lock["num_beams"] != 1 or lock["do_sample"] or lock["batch_size"] != 1):
        raise ValueError("Cấu hình khác bản đã duyệt.")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != lock["gpu"]:
        raise RuntimeError("Cần GPU Tesla T4.")
    for package, expected in lock["versions"].items():
        if version(package) != expected:
            raise RuntimeError(f"Cần {package}=={expected}, đang có {version(package)}.")
    for path, expected in lock["code_sha256"].items():
        if sha256((CODE/path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Luật đã đổi ở {path}.")
    folder = root/lock["checkpoint"]
    if {p.name for p in folder.iterdir()} != {Path(k).name for k in lock["sha256"]
                                              if k.startswith(lock["checkpoint"]+"/")}:
        raise ValueError("Sai danh sách tệp vòng 4.")
    for path, expected in lock["sha256"].items():
        if digest(root/path) != expected:
            raise ValueError(f"Khác SHA-256 đã khóa ở {path}.")
    state = json.loads((folder/"state.json").read_bytes())
    if any(lock[k] != state[k] for k in state):
        raise ValueError("Trạng thái vòng 4 khác bản khóa.")
    publish(root/"logs"/LOCK.name, LOCK.read_bytes())
    return commit, lock


def targets(root, lock, *, check_images=True):
    groups = {"test": load_jsonl(root/"data/gt/gt_test_v1.jsonl"), **verified_gt(root)}
    if groups["test"].keys() != set((root/"data/splits/test.txt").read_text(encoding="utf-8-sig").split()):
        raise ValueError("Sai danh sách MC-OCR.")
    with redirect_stdout(StringIO()):
        groups["e4"] = eval_e4.labels((root/"data/e4/test_image_v2.xlsx").read_bytes())
    if {s: len(rows) for s, rows in groups.items()} != lock["splits"]:
        raise ValueError("Khác số ảnh đã khóa.")
    for split, rows in groups.items():
        folder = root/FOLDERS[suffix(split)]
        if any(Path(k).name != k or (check_images and not (folder/k).is_file()) for k in rows):
            raise ValueError(f"Thiếu ảnh tiền xử lý {split}.")
    return groups


def predictor(root, lock, torch, method="C23"):
    model, processor, size, length = load_checkpoint(root/lock["checkpoint"])
    if list(size) != lock["size"] or length != lock["max_length"]:
        raise ValueError("Sai cấu hình suy luận.")
    model.eval().to("cuda")
    sync = torch.cuda.synchronize

    def predict(folder, key):
        fields, ok = predict_fields(torch, model, processor, folder, key, size, length)
        return (fields, [], None) if ok else (dict.fromkeys(FIELDS), [], "parse_fail")

    warm = (root/"data/splits/val.txt").read_text(encoding="utf-8-sig").split()
    warm_model(warm, method, lambda k: predict(root/"data/images_pre", k), sync)
    return lambda folder, key: next(measured_rows([key], method, lambda k: predict(folder, k), sync))


def collect(root, split, truth, get_predictor, method="C23"):
    path = root/f"preds/{method}_{suffix(split)}.jsonl"
    if not path.exists():
        directory = root/f"preds/{method}_progress"/split
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for key in truth:
            item = directory/(key+".json")
            claim = directory/(key+".started")
            row = None
            if item.exists():
                row = json.loads(item.read_bytes())
            elif claim.exists():
                for tmp in directory.glob(item.name+".*.part"):
                    try:
                        row = json.loads(tmp.read_bytes())
                        break
                    except (UnicodeError, ValueError):
                        continue
                if row is None:
                    # Không thể biết GPU đã chạy xong chưa. Giữ ảnh lỗi thay vì suy luận lần hai.
                    row = dict(image_id=key, method=method, fields=dict.fromkeys(FIELDS),
                               boxes=[], latency_ms=None, error="interrupted_before_save")
                    print("Ngắt khi xử lý", key, "giữ ảnh lỗi, không chạy lại.", flush=True)
            else:
                infer = get_predictor()
                with claim.open("xb") as f:
                    f.write(method.encode())
                row = infer(root/FOLDERS[suffix(split)], key)
            if row["image_id"] != key or row["method"] != method or row["boxes"] != []:
                raise ValueError(f"Sai dự đoán đã lưu {key}.")
            cleaned_fields(row, key)
            if row["error"] != "interrupted_before_save" and not isinstance(row["latency_ms"], (int, float)):
                raise ValueError(f"Thiếu độ trễ {key}.")
            content = json_bytes(row)
            if not item.exists():
                publish(item, content)
            rows.append(content)
            if len(rows) % 20 == 0:
                print(split, len(rows), "/", len(truth), flush=True)
        publish(path, b"".join(rows))
    pred = load_jsonl(path)
    validate_method(pred, method)
    paired_images(truth, pred)
    return pred


def execute(root, commit, groups, previous, get_predictor):
    from .report_v23 import report

    start = root/START
    if not start.exists():
        if (root/DONE).exists() or any((root/"preds").glob("C23_*")) or (root/"results/bang_v23.csv").exists():
            raise ValueError("Có đầu ra C23 thiếu biên bản. Không chạy lại.")
        with start.open("xb") as stream:
            stream.write(json_bytes(dict(commit=commit, lock=digest(LOCK), day=datetime.now(VN).date().isoformat())))
    stamp = json.loads(start.read_bytes())
    if stamp["commit"] != commit or stamp["lock"] != digest(LOCK):
        raise ValueError("Lượt đang chạy khác bản khóa.")
    done = root/DONE
    if done.exists():
        saved = json.loads(done.read_bytes())
        if saved["start"] != stamp or any(digest(root/k) != h for k, h in saved["files"].items()):
            raise ValueError("Kết quả khác biên bản hoàn tất. Không chạy lại.")
        print("Đã hoàn tất, không chạy lại.")
        return
    pred = {s: collect(root, s, groups[s], get_predictor) for s in SPLITS}
    checks = {output(s): digest(root/output(s)) for s in SPLITS}
    publish(root/"logs/C23_predictions.json", json_bytes(checks))
    checks.update(report(root, groups, previous, pred, date.fromisoformat(stamp["day"])))
    errors = {s: sum(bool(r["error"]) for r in rows.values()) for s, rows in pred.items()}
    publish(done, json_bytes(dict(start=stamp, files=checks, errors=errors)))
    print("BAO CAO", errors)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = args.root
    commit, lock = verify(root, torch)
    groups = targets(root, lock)
    previous = predictions(root, groups)
    print("Đã kiểm bản khóa", commit, lock["splits"])
    if args.run:
        from functools import lru_cache

        @lru_cache(maxsize=1)
        def get_predictor():
            return predictor(root, lock, torch)

        execute(root, commit, groups, previous, get_predictor)


if __name__ == "__main__":
    main()
