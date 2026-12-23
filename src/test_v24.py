"""10.9 – khóa và chạy C24 một lượt, chấm lại độc lập trên CPU."""
import argparse
from datetime import date, datetime
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

from . import test_v23 as base
from .apply_gt_v2 import labels_bytes, review, revised
from .build_gt_moi import VN, json_bytes
from .config import DRIVE_ROOT
from .evaluate import load_jsonl, paired_images, validate_method
from .export_gt_v2 import METHODS, OUTPUT, select_rows
from .test_v21 import CODE, digest, publish
from .test_v22 import predictions, SPLITS
from .v22_rules import FLAGS

LOCK = CODE/"logs/test_lock_v2.4.json"
START = "logs/test_v2.4_started.json"
DONE = "logs/test_v2.4_done.json"
RAW = "logs/C24_predictions.json"
GT2 = "data/gt/gt_test_v2.jsonl"


def check_code():
    def git(*args):
        return subprocess.run(["git", *args], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip()

    commit = git("rev-parse", "refs/tags/v2.4^{commit}")
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--", "src",
            "logs/test_lock_v2.4.json", "requirements.txt", "requirements-nodeps.txt"):
        raise RuntimeError("Cần mã sạch đúng thẻ v2.4.")
    return commit


def verify_files(root, lock, cpu):
    if (lock["tag"] != "v2.4" or lock["rule"] != "R3" or lock["flags"] != list(FLAGS)
            or lock["epoch"] != 3 or lock["size"] != [1920, 1440] or lock["max_length"] != 193
            or lock["num_beams"] != 1 or lock["do_sample"] or lock["batch_size"] != 1
            or lock["validation"]["delta"] < .005 or lock["smoke"]):
        raise ValueError("Cấu hình khác bản đã duyệt.")
    for path, expected in lock["code_sha256"].items():
        if sha256((CODE/path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Luật đã đổi ở {path}.")
    for path, expected in lock["sha256"].items():
        if path == GT2 and not (root/path).exists():
            continue
        if cpu and path.startswith("models/"):
            continue
        if digest(root/path) != expected:
            raise ValueError(f"Khác SHA-256 đã khóa ở {path}.")
    if not cpu:
        folder = root/lock["checkpoint"]
        if {p.name for p in folder.iterdir()} != {Path(k).name for k in lock["sha256"]
                                                   if k.startswith(lock["checkpoint"]+"/")}:
            raise ValueError("Sai danh sách tệp vòng 3.")
        state = json.loads((folder/"state.json").read_bytes())
        if any(lock[k] != v for k, v in state.items()):
            raise ValueError("Trạng thái vòng 3 khác bản khóa.")


def load_inputs(root, lock, cpu):
    verify_files(root, lock, cpu)
    groups = base.targets(root, lock, check_images=not cpu)
    previous = predictions(root, groups)
    for split, gt in groups.items():
        saved = load_jsonl(root/base.output(split))
        validate_method(saved, "C23")
        paired_images(gt, saved)
        for k in gt:
            previous[split][k]["C23"] = saved[k]
    path = root/GT2
    if not path.exists():
        if digest(root/OUTPUT) != lock["review_sha256"]:
            raise ValueError("Phiếu G4 khác bản đã duyệt.")
        models = {m: {k: r[m] for k, r in previous["test"].items()} for m in METHODS}
        edits, _ = review(root/OUTPUT, select_rows(groups["test"], models))
        data = labels_bytes(revised(groups["test"], edits))
        if sha256(data).hexdigest() != lock["sha256"][GT2]:
            raise ValueError("Nhãn dựng lại khác gt_v2 đã khóa.")
        publish(path, data)
    if digest(path) != lock["sha256"][GT2]:
        raise ValueError("Sai mã băm gt_v2.")
    gt2 = load_jsonl(path)
    paired_images(groups["test"], gt2)
    return groups, previous, gt2


def output(split):
    return f"preds/C24_{base.suffix(split)}.jsonl"


def execute(root, commit, inputs, get_predictor=None):
    from .report_v24 import report

    groups, previous, gt2 = inputs
    cpu = get_predictor is None
    start = root/START
    if not cpu and (root/DONE).exists():
        raise FileExistsError("Đã hoàn tất v2.4. Chỉ dùng --score để chấm lại.")
    if not (root/RAW).exists():
        if (any((root/"exports").glob("C24_*")) or any((root/"exports").glob("v24_*"))
                or any((root/"results").glob("*v24*test*")) or (root/"results/bang_v24.csv").exists()
                or (root/"results/bang_tong_hop_buoi2_v24.md").exists()):
            raise ValueError("Đã có kết quả v2.4 nhưng thiếu biên bản dự đoán. Không chạy lại.")
    if not start.exists():
        if cpu or (root/RAW).exists() or any((root/"preds").glob("C24_*")):
            raise ValueError("Thiếu biên bản khởi chạy. Không suy luận.")
        start.parent.mkdir(parents=True, exist_ok=True)
        with start.open("xb") as stream:
            stream.write(json_bytes(dict(commit=commit, lock=digest(LOCK), day=datetime.now(VN).date().isoformat())))
    stamp = json.loads(start.read_bytes())
    if stamp["commit"] != commit or stamp["lock"] != digest(LOCK):
        raise ValueError("Khác bản khóa của lượt đang chạy.")
    if cpu or (root/RAW).exists():
        checks = {output(s): digest(root/output(s)) for s in SPLITS}
        if json.loads((root/RAW).read_bytes()) != checks:
            raise ValueError("Dự đoán C24 khác biên bản.")
        pred = {s: load_jsonl(root/output(s)) for s in SPLITS}
    else:
        pred = {s: base.collect(root, s, groups[s], get_predictor, "C24") for s in SPLITS}
        checks = {output(s): digest(root/output(s)) for s in SPLITS}
        publish(root/RAW, json_bytes(checks))
    for s in SPLITS:
        validate_method(pred[s], "C24")
        paired_images(groups[s], pred[s])
    checks.update(report(root, groups, gt2, previous, pred, date.fromisoformat(stamp["day"])))
    errors = {s: sum(bool(r["error"]) for r in rows.values()) for s, rows in pred.items()}
    publish(root/DONE, json_bytes(dict(start=stamp, files=checks, errors=errors)))
    print("BAO CAO", errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--score", action="store_true")
    args = parser.parse_args(argv)
    root = args.root
    commit = check_code()
    lock = json.loads(LOCK.read_bytes())
    if not args.score:
        if (root/DONE).exists():
            raise FileExistsError("v2.4 đã hoàn tất. Từ chối chạy lần hai.")
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != lock["gpu"]:
            raise RuntimeError("Cần GPU Tesla T4.")
        for package, expected in lock["versions"].items():
            if version(package) != expected:
                raise RuntimeError(f"Cần {package}=={expected}, đang có {version(package)}.")
    inputs = load_inputs(root, lock, args.score)
    publish(root/"logs"/LOCK.name, LOCK.read_bytes())
    print("Đã kiểm bản khóa", commit, lock["splits"])
    if args.score:
        execute(root, commit, inputs)
    elif args.run:
        @lru_cache(maxsize=1)
        def get_predictor():
            return base.predictor(root, lock, torch, "C24")
        execute(root, commit, inputs, get_predictor)


if __name__ == "__main__":
    main()
