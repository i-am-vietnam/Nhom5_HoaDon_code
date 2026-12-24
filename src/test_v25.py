"""10.14. Kiểm thử đúng một lượt từ thẻ v2.5 đã duyệt."""
import argparse
from collections import defaultdict
from datetime import datetime, date
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import prf_levels as prf
from .apply_gt_v2 import revised
from .build_gt_moi import VN, json_bytes
from .compare_val_108 import truths
from .demo import load_policy
from .donut_v25_train import (PROJECT, THRESHOLD, SIZE, TRAIN_TEACHER, TRAIN_MC, PROBE,
                              EPOCHS, REVIEW, LOCK as PREVIOUS)
from .evaluate import load_jsonl, paired_images
from .normalize_v25 import normalize_v25, r3_v25
from .test_v21 import CODE, digest, publish
from .test_v23 import predictor
from .thay_data import extract, match, sale_key, source
from .thay_test import git, checkout, verify_lock, VERSIONS
from .thay_worker import collect
from .v22_rules import combine
from .v25_data import BASE, REPORT, group_data, prepare_image
from .v25_report import finish, FULL, REF, DIAG, CLEAN

LOCK = CODE/"logs/test_lock_v2.5.json"
DONE = "logs/test_v2.5_done.json"
START = "logs/test_v2.5_started.json"
OLD = ("A", "B", "C", "C24")


def read(path):
    return json.loads(path.read_bytes())


def check_history(lock, history):
    if history != lock["validation"] or len(history) != EPOCHS:
        raise ValueError("Nhật ký val khác bản khóa")
    for i, state in enumerate(history, 1):
        m = state["metrics"]
        if (state["epoch"] != i or state["signature"] != lock["signature"] or state["smoke"]
                or not math.isclose(m["mean_macro_f1"], (m["mc_macro_f1"]+m["moi_macro_f1"])/2)):
            raise ValueError("Sai nhật ký chọn vòng")
    best_state = max(history, key=lambda s: s["metrics"]["mean_macro_f1"])
    if any(lock[k] != v for k, v in best_state.items()):
        raise ValueError("Checkpoint không phải vòng có trung bình val cao nhất")


def check_data(root, lock):
    if (read(root/REPORT)["sha256"] != lock["g3_sha256"]
            or read(root/REVIEW)["revisions"] != lock["revisions"]
            or read(root/"logs/v25_chot_phieu_10_13f.json")["revisions"] != lock["revisions"]):
        raise ValueError("Sai nguồn G3 hoặc phiên bản phiếu")
    for name, expected in (lock["g3_sha256"] | lock["g4_sha256"] | lock["teacher_sources_sha256"]).items():
        if digest(root/name) != expected:
            raise ValueError(f"Sai dữ liệu {name}")
    # Dựng lại chữ ký G4 từ dữ liệu đã chốt, không đọc lại phiếu hiện hành.
    _, first, extra = group_data(root)
    del first["00004583.jpg"]
    new = revised(first | extra, {})
    _, val, _ = truths(root)
    inputs = ["v2.5", digest(PREVIOUS), load_jsonl(root/TRAIN_MC), new,
              load_jsonl(root/TRAIN_TEACHER), val, SIZE, EPOCHS, THRESHOLD]
    if (sha256(json_bytes(inputs)).hexdigest() != lock["signature"]
            or read(root/PROBE)["signature"] != lock["signature"]):
        raise ValueError("Chữ ký G4 đã thay đổi")


def check(root):
    commit = git(CODE, "rev-parse", "refs/tags/v2.5^{commit}")
    if git(CODE, "rev-parse", "HEAD") != commit or git(CODE, "status", "--porcelain", "--", "src", "logs"):
        raise ValueError("Cần bản sạch tại thẻ v2.5")
    lock = read(LOCK)
    for name, expected in lock["code_sha256"].items():
        if sha256((CODE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Sai phiên bản {name}")
    best = read(root/PROJECT/"best.json")
    folder = root/lock["checkpoint"]
    if (sha256(json_bytes(best)).hexdigest() != lock["best_sha256"]
            or any(lock[k] != v for k, v in best.items())
            or lock["tag"] != "v2.5" or lock["rule"] != "R3" or not lock["eligible"]
            or lock["threshold"] != THRESHOLD or lock["smoke"] or lock["metrics"]["mean_macro_f1"] < THRESHOLD
            or tuple(lock["size"]) != SIZE or folder.parent != root/PROJECT
            or folder.name != f"epoch_{lock['epoch']:02}_{lock['checkpoint_id']}"
            or lock["g4_sha256"][TRAIN_TEACHER.as_posix()] != lock["teacher"]):
        raise ValueError("Sai best.json hoặc không đủ điều kiện test")
    check_history(lock, [read(root/f"logs/donut_v25_epoch_{n:02}.json") for n in range(1, 4)])
    check_data(root, lock)
    if {p.name: digest(p) for p in folder.iterdir() if p.is_file()} != lock["sha256"]:
        raise ValueError("Sai mã băm checkpoint")
    for name, expected in lock["versions"].items():
        if version(name) != expected:
            raise ValueError(f"Cần {name}=={expected}")
    return commit, lock


def remaining(root, gt):
    sales = defaultdict(set)
    candidates = {r["filename"]: r for r in json.loads((root/BASE/"candidates.json").read_bytes())}
    train = load_jsonl(root/TRAIN_TEACHER)
    for k, row in train.items():
        sale = sale_key(row)
        if "verified_values" in row:
            verified = row["verified_values"]
            pair = verified["date"], verified["total_cost_vnd"]
            sales[pair].add((*pair, candidates[k]["sale"][2]))
        for ref in (sale, (*sale[:2], candidates[k]["sale"][2]), tuple(candidates[k]["sale"])):
            sales[ref[:2]].add(ref)
    return {k: r for k, r in gt.items() if k not in train and not match(sale_key(r), sales)}


def value_cer(target, actual, field):
    """Chỉ số bổ sung trên chuỗi biểu diễn giá trị, cùng phép cộng lỗi như cấp 1."""
    def render(value, f):
        if value is None:
            return ""
        if f == "date":
            return date.fromisoformat(value).strftime("%d/%m/%Y")
        return str(value)

    edits = chars = 0
    for f in prf.VALUE if field == "ALL" else (field,):
        for k in target:
            ref = render(target[k][f], f)
            chars += len(ref)
            edits += prf.Levenshtein.distance(ref, render(actual[k][f], f))
    return prf.ratio(edits, chars)


def score(split, gt, models, old, new, today):
    scope = prf.TEACHER if split in (FULL, CLEAN) else split
    one, two, bills = [], [], []
    fused = {k: r3_v25(models["A"][k], models["B"][k], new[k], today) for k in gt}
    if scope == prf.TEACHER:
        for k in gt:
            fused[k]["time"] = prf.values(new[k], scope)["time"]
    for method in ("A", "B", "C", "C24", "R3_24", "C25", "R3_25", DIAG):
        combo = method.startswith("R3")
        updated = method in ("C25", "R3_25", DIAG)
        source_model = "C24" if method in ("R3_24", DIAG) else method
        raw = new if method in ("C25", "R3_25") else models[source_model]
        pred = {k: raw[k] for k in gt}
        target, actual, times = {}, {}, []
        for k in gt:
            vote = (fused if updated else old)[k] if combo else None
            target[k] = prf.values(gt[k], scope, target=True)
            actual[k] = prf.values(pred[k], scope, fused=vote)
            if updated and scope != prf.TEACHER:
                if scope != prf.E4:
                    target[k]["date"] = normalize_v25(gt[k])["date"]
                if not combo:
                    actual[k]["date"] = normalize_v25(pred[k])["date"]
            parts = [pred[k]["latency_ms"]]
            if combo:
                parts.extend(models[m][k]["latency_ms"] for m in ("A", "B"))
            times.append(sum(parts) if None not in parts else None)
        base = dict(split=split, method=method, status="bổ sung" if method == DIAG else "OK")
        if method != DIAG and scope not in (prf.E4, prf.TEACHER):
            status = "chuỗi thô C"+method[-2:] if combo else "OK"
            one.extend(dict(base, status=status, **r) for r in prf.raw_scores(gt, pred))
        for r in prf.value_scores(scope, gt, pred, target, actual):
            if scope not in (prf.E4, prf.TEACHER):
                r["cer"] = value_cer(target, actual, r["field"])
            two.append(dict(base, **r))
        bill = prf.receipt(scope, gt, pred, target, actual, times)
        if method == DIAG or scope == prf.TEACHER:
            bill = {k: v for k, v in bill.items() if not k.startswith("cap1_")}
        if scope == prf.TEACHER:
            bill = {k: v for k, v in bill.items() if not k.startswith("cap2_")}
        bills.append(dict(base, **bill, errors=sum(bool(row["error"]) for row in pred.values())))
    return one, two, bills, fused


def inputs(root, csv):
    checked, _ = prf.sources(root)
    groups = {s: prf.group_inputs(root, s, checked) for s in prf.SIZES if s != prf.TEACHER}
    reference = load_jsonl(checked("data/gt/gt_test_v1.jsonl"))
    paired_images(groups[prf.MC][0], reference)
    clean, _, old = prf.teacher_inputs(root, csv)
    full = {r["filename"]: dict(image_id=r["filename"], fields=r["raw"])
            for r in prf.labels(csv, test=True)}
    models = {}
    for method in OLD:
        saved = prf.index(root/f"exports/thay_test_{method}.json")
        if not clean.keys() <= saved.keys() <= full.keys():
            raise ValueError(f"Sai tập 10.11a {method}")
        models[method] = {k: dict(image_id=k, fields=r["raw"], latency_ms=r["ms"],
                                  error=r["error"], method=method) for k, r in saved.items()}
    groups[FULL] = full, models, old
    return groups, reference, clean


def schedule(folders, lists):
    # Cùng tệp sau tiền xử lý chỉ nhận một lượt, kể cả khi đổi tên hoặc bộ nhãn.
    jobs, slots, seen = [], {}, {}
    for split, keys in lists.items():
        slots[split] = {}
        for key in keys:
            h = digest(folders[split]/key)
            if h not in seen:
                seen[h] = len(jobs)
                jobs.append((split, key, h))
            slots[split][key] = seen[h]
    return jobs, slots


def missing(groups, slots):
    # Tận dụng cả bản cũ của nhóm nếu ảnh đầu vào trùng byte với ảnh thầy.
    gt, models, _ = groups[FULL]
    jobs = {}
    for m in OLD:
        cache = {slots[s][k]: row for s, (_, pred, _) in groups.items() for k, row in pred[m].items()}
        jobs[m] = {}
        for k in gt:
            if k in models[m]:
                continue
            i = slots[FULL][k]
            if i in cache:
                models[m][k] = dict(cache[i], image_id=k)
            else:
                jobs[m].setdefault(i, []).append(k)
    return jobs


def complete_old(root, work, jobs, models, old, day, session):
    locks = {tag: verify_lock(root, checkout(work, tag), tag) for tag in ("v1.0", "v2.4")}
    for method, items in jobs.items():
        if not items:
            continue
        tag = VERSIONS[method]
        plan = work/f"{method}.json"
        plan.write_bytes(json_bytes(dict(root=str(root), lock=locks[tag], slots=list(items),
                                         session=session, jobs=[(str(work/"pre"), v[0]) for v in items.values()])))
        subprocess.run([sys.executable, str(CODE/"src/thay_worker.py"), str(plan), method, "--v25-test"],
                       cwd=work/tag, check=True)
        for i, names in items.items():
            row = read(root/f"preds/test_v25_missing/{method}/{i}.json")
            for k in names:
                models[method][k] = dict(row, image_id=k)
    for k, c in models["C24"].items():
        if k not in old:
            old[k] = combine(dict(C21=c, A=models["A"][k], B=models["B"][k]), "R3", day)


def run(root, work, mount, torch, commit, lock):
    shared = source(mount, ("Test/test.rar", "test.csv"))
    groups, reference, clean = inputs(root, shared/"test.csv")
    filtered = remaining(root, clean)
    lists = {s: list(v[0]) for s, v in groups.items()}
    sizes = {s: len(v) for s, v in lists.items()} | {REF: len(reference), prf.TEACHER: len(clean)}
    if sizes != lock["splits"]:
        raise ValueError(f"Sai cỡ mẫu {sizes}")
    archive = work/"test.rar"
    shutil.copyfile(shared/"Test/test.rar", archive)
    metadata = read(root/"logs/thay_data.json")
    if digest(archive) != metadata["sha256"]["Test/test.rar"]:
        raise ValueError("Sai test.rar")
    extract(archive, work/"test")
    policy = load_policy(root)
    for k in lists[FULL]:
        prepare_image(work/"test"/metadata["test"]["paths"][k], work/"pre"/k, policy, original_test=True)
    folders = {prf.MC: root/"data/images_pre", prf.E4: root/"data/e4/images_pre", FULL: work/"pre",
               prf.SEEN: root/"data/moi/images_pre", prf.UNSEEN: root/"data/moi/images_pre"}
    jobs, slots = schedule(folders, lists)
    todo = missing(groups, slots)
    stamp = root/START
    day = date.fromisoformat(read(stamp)["day"]) if stamp.exists() else datetime.now(VN).date()
    publish(stamp, json_bytes(dict(commit=commit, lock=digest(LOCK), day=day.isoformat(), lists=lists,
                                  jobs=jobs, slots=slots, missing={m: list(v.items()) for m, v in todo.items()},
                                  filtered=list(filtered), gpu=lock["gpu"], batch=1, warmup=10)))
    session = uuid4().hex
    _, models, old = groups[FULL]
    print("Số lượt C25", len(jobs), "bổ sung", {m: len(v) for m, v in todo.items()}, flush=True)
    complete_old(root, work, todo, models, old, day, session)

    def factory():
        infer = predictor(root, lock, torch, "C25")
        return lambda path, k: dict(infer(path, k), session=session)

    cache = root/"preds/C25_progress"
    collect(cache, "C25", [(folders[s], k) for s, k, _ in jobs], factory)
    rows = [read(cache/f"{i}.json") for i in range(len(jobs))]
    predictions = {s: {k: dict(rows[i], image_id=k) for k, i in indices.items()} for s, indices in slots.items()}
    for s, pred in predictions.items():
        publish(root/f"preds/C25_{s}.jsonl", b"".join(map(json_bytes, pred.values())))
    publish(root/f"preds/C25_{prf.TEACHER}.jsonl", b"".join(json_bytes(predictions[FULL][k]) for k in clean))
    groups[REF] = reference, *groups[prf.MC][1:]
    groups[prf.TEACHER] = clean, models, old
    if len(filtered) != len(clean) and filtered:
        groups[CLEAN] = filtered, models, old
    tables = [[], [], []]
    for split, (truth, models, old) in groups.items():
        src = prf.MC if split == REF else FULL if split in (prf.TEACHER, CLEAN) else split
        result = score(split, truth, models, old, predictions[src], day)
        publish(root/f"exports/v25_{split}.json", json_bytes(list(result[-1].values())))
        for dest, part in zip(tables, result[:3]):
            dest.extend(part)
    finish(root, root/DONE, commit, lock, tables, groups[FULL][1]["C24"], predictions[FULL],
           len(filtered), len(jobs), {m: len(v) for m, v in todo.items()})


def start(root, mount):
    if (root/DONE).exists():
        raise FileExistsError("Đã có kết quả v2.5, xem results/BAO_CAO_10_14.md")
    commit, lock = check(root)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != lock["gpu"]:
        raise RuntimeError("Cần T4")
    with TemporaryDirectory(dir="/content") as work:
        run(root, Path(work), mount, torch, commit, lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount", type=Path, default=Path("/content/drive"))
    parser.add_argument("--confirm-g5", action="store_true", required=True)
    args = parser.parse_args()
    from .drive_project import project_root
    from .drive_trash import drive_service
    start(project_root(drive_service(), args.mount), args.mount)


if __name__ == "__main__":
    main()
