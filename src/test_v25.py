"""G5. Một lượt sau khi có thẻ v2.5 và biên bản khóa do người làm chính duyệt."""
import argparse
from collections import defaultdict
from datetime import datetime, date
from functools import lru_cache
import math
from importlib.metadata import version
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from . import prf_levels as prf
from .build_gt_moi import VN, json_bytes
from .config import DRIVE_ROOT
from .demo import load_policy
from .donut_v25_train import PROJECT, THRESHOLD, SIZE
from .evaluate import load_jsonl
from .normalize_v25 import normalize_v25, r3_v25
from .test_v21 import CODE, digest, publish
from .test_v23 import predictor
from .thay_data import extract, match, sale_key, source
from .thay_test import git
from .thay_worker import collect
from .v25_data import BASE, prepare_image

LOCK = CODE/"logs/test_lock_v2.5.json"
DONE = "logs/test_v2.5_done.json"
START = "logs/test_v2.5_started.json"


def check(root):
    commit = git(CODE, "rev-parse", "refs/tags/v2.5^{commit}")
    if git(CODE, "rev-parse", "HEAD") != commit or git(CODE, "status", "--porcelain", "--", "src", "logs"):
        raise ValueError("Cần bản sạch tại thẻ v2.5")
    best = root/PROJECT/"best.json"
    if not LOCK.is_file() or best.read_bytes() != LOCK.read_bytes():
        raise ValueError("Chưa có biên bản khóa v2.5 trùng best.json")
    lock = json.loads(LOCK.read_bytes())
    folder = root/lock["checkpoint"]
    if (lock["tag"] != "v2.5" or lock["rule"] != "R3" or not lock["eligible"]
            or lock["threshold"] != THRESHOLD or lock["smoke"]
            or not math.isfinite(lock["metrics"]["mean_macro_f1"])
            or lock["metrics"]["mean_macro_f1"] < THRESHOLD or tuple(lock["size"]) != SIZE
            or folder.parent != root/PROJECT or digest(root/BASE/"train_teacher.jsonl") != lock["teacher"]):
        raise ValueError("Không đủ điều kiện test")
    history = [json.loads((root/f"logs/donut_v25_epoch_{n:02}.json").read_bytes()) for n in range(1, 4)]
    for i, state in enumerate(history, 1):
        m = state["metrics"]
        if (state["epoch"] != i or state["signature"] != lock["signature"] or state["smoke"]
                or not math.isclose(m["mean_macro_f1"], (m["mc_macro_f1"]+m["moi_macro_f1"])/2)):
            raise ValueError("Sai nhật ký chọn vòng")
    best_state = max(history, key=lambda s: s["metrics"]["mean_macro_f1"])
    if any(lock[k] != v for k, v in best_state.items()):
        raise ValueError("Checkpoint không phải vòng có trung bình val cao nhất")
    if {p.name: digest(p) for p in folder.iterdir() if p.is_file()} != lock["sha256"]:
        raise ValueError("Sai mã băm checkpoint")
    for name, expected in lock["versions"].items():
        if version(name) != expected:
            raise ValueError(f"Sai phiên bản {name}")
    return commit, lock


def remaining(root, gt):
    sales = defaultdict(set)
    candidates = {r["filename"]: r for r in json.loads((root/BASE/"candidates.json").read_bytes())}
    train = load_jsonl(root/BASE/"train_teacher.jsonl")
    for k, row in train.items():
        sale = sale_key(row)
        if "verified_values" in row:
            verified = row["verified_values"]
            pair = verified["date"], verified["total_cost_vnd"]
            sales[pair].add((*pair, candidates[k]["sale"][2]))
        for ref in (sale, (*sale[:2], candidates[k]["sale"][2]), tuple(candidates[k]["sale"])):
            sales[ref[:2]].add(ref)
    return {k: r for k, r in gt.items() if k not in train and not match(sale_key(r), sales)}


def score(split, gt, models, old, new, today):
    a, b, c = [], [], []
    fused = {k: r3_v25(models["A"][k], models["B"][k], new[k], today) for k in gt}
    for method in ("A", "B", "C24", "R3_24", "C25", "R3_25"):
        combo = method.startswith("R3")
        updated = method.endswith("25")
        pred = new if updated else models["C24" if combo else method]
        target, actual, times = {}, {}, []
        for k in gt:
            vote = (fused if updated else old)[k] if combo else None
            target[k] = prf.values(gt[k], split, target=True)
            actual[k] = prf.values(pred[k], split, fused=vote)
            if updated and split != prf.TEACHER:
                if split != prf.E4:
                    target[k]["date"] = normalize_v25(gt[k])["date"]
                if not combo:
                    actual[k]["date"] = normalize_v25(pred[k])["date"]
            parts = [pred[k]["latency_ms"]]
            if combo:
                parts.extend(models[m][k]["latency_ms"] for m in ("A", "B"))
            times.append(sum(parts) if None not in parts else None)
        base = dict(split=split, method=method, status="OK")
        if not combo and split not in (prf.E4, prf.TEACHER):
            a.extend(dict(base, **r) for r in prf.raw_scores(gt, pred))
        b.extend(dict(base, **r) for r in prf.value_scores(split, gt, pred, target, actual))
        c.append(dict(base, **prf.receipt(split, gt, pred, target, actual, times)))
    return a, b, c, fused


def run(root, work, mount, torch, commit, lock):
    checked, _ = prf.sources(root)
    inputs = {s: prf.group_inputs(root, s, checked) for s in prf.SIZES if s != prf.TEACHER}
    shared = source(mount, ("Test/test.rar", "test.csv"))
    gt, models, old = prf.teacher_inputs(root, shared/"test.csv")
    gt = remaining(root, gt)
    inputs[prf.TEACHER] = gt, models, old
    archive = work/"test.rar"
    shutil.copyfile(shared/"Test/test.rar", archive)
    metadata = json.loads((root/"logs/thay_data.json").read_bytes())
    if digest(archive) != metadata["sha256"]["Test/test.rar"]:
        raise ValueError("Sai test.rar")
    extract(archive, work/"test")
    policy = load_policy(root)
    for k in gt:
        prepare_image(work/"test"/metadata["test"]["paths"][k], work/"pre"/k, policy, original_test=True)
    folders = {prf.MC: root/"data/images_pre", prf.E4: root/"data/e4/images_pre", prf.TEACHER: work/"pre"}
    stamp = root/START
    day = json.loads(stamp.read_bytes())["day"] if stamp.exists() else datetime.now(VN).date().isoformat()
    lists = {s: list(rows) for s, (rows, _, _) in inputs.items()}
    publish(stamp, json_bytes(dict(commit=commit, lock=digest(LOCK), day=day, lists=lists)))
    get = lru_cache(maxsize=1)(lambda: predictor(root, lock, torch, "C25"))
    tables = [[], [], []]
    for split, (truth, models, old) in inputs.items():
        folder = folders.get(split, root/"data/moi/images_pre")
        cache = root/"preds/C25_progress"/split
        if not truth or any(not (folder/k).is_file() for k in truth):
            raise ValueError(f"Thiếu ảnh {split}")
        collect(cache, "C25", [(folder, k) for k in truth], get)
        pred = {k: json.loads((cache/f"{i}.json").read_bytes()) for i, k in enumerate(truth)}
        publish(root/f"preds/C25_{split}.jsonl", b"".join(map(json_bytes, pred.values())))
        result = score(split, truth, models, old, pred, date.fromisoformat(day))
        publish(root/f"exports/v25_{split}.json", json_bytes(list(result[-1].values())))
        for dest, part in zip(tables, result[:3]):
            dest.extend(part)
    paths = {}
    for name, rows in zip(("prf_cap1", "prf_cap2", "hoa_don"), tables):
        path = root/f"results/v25/bang_{name}.csv"
        publish(path, prf.csv_table(rows))
        paths[name] = digest(path)
    note = ("# Đánh giá v2.5\n\nCấp 2 là đánh giá bổ sung sau khi xem test các bản trước. "
            "Từ phân tích 10.10, v2.5 nhận thêm dấu gạch sát giờ. Giữ nguyên bộ đọc cũ khi so các bản cũ. "
            "Tập thầy dùng parse_thay_timestamp. R3 v2.5 dùng bộ đọc ngày mới khi bỏ phiếu. "
            f"Tập sạch còn {len(gt)} ảnh sau kiểm tra nội dung với train thầy. "
            "Macro-P, R và F1 là trung bình không trọng số của bốn trường, không tính giờ.\n")
    publish(root/"results/v25/BAO_CAO.md", note.encode())
    publish(root/DONE, json_bytes(dict(commit=commit, sha256=paths, sizes={s: len(v) for s, v in lists.items()})))
    print("BAO CAO", (root/DONE).read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--mount", type=Path, default=Path("/content/drive"))
    parser.add_argument("--confirm-g5", action="store_true", required=True)
    args = parser.parse_args()
    if (args.root/DONE).exists():
        raise FileExistsError("Đã có kết quả v2.5")
    commit, lock = check(args.root)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "Tesla T4":
        raise RuntimeError("Cần T4")
    with TemporaryDirectory(dir="/content") as work:
        run(args.root, Path(work), args.mount, torch, commit, lock)


if __name__ == "__main__":
    main()
