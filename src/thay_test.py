"""10.11 — Đánh giá ngoài mẫu một lượt. Không huấn luyện."""
import argparse
import csv
from datetime import date, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .build_gt_moi import VN, json_bytes
from .config import DRIVE_ROOT
from .normalize_business import csv_content, export_contents
from .test_v21 import CODE, digest, publish
from .thay_data import prepare, source, parsed_record, output_root
from .thay_score import compare_labels, pct, report, table
from .v22_rules import combine, FLAGS

TAGS = {"v1.0": "6f3ad037eb7c07179d6ed69df20345196140b845",
        "v2.3": "75cec82e98e9cb5840ebab66aeac6fe33552746c",
        "v2.4": "c04ac6416b8b3da1c8458ec4e860f6093d379b82"}
V1 = "4dbcac17ac60f45c4beb59d534fbd74a5d8f779f1c8498705f804e191b4c4e2a"
BASE = ("A", "B", "C")
VERSIONS = {**dict.fromkeys(BASE, "v1.0"), "C23": "v2.3", "C24": "v2.4"}
DONE = "logs/thay_done.json"


def git(folder, *args):
    return subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True,
                          check=True).stdout.strip()


def checkout(work, tag):
    dest = work/tag
    git(CODE, "clone", "--quiet", "--no-hardlinks", "--branch", tag, str(CODE), str(dest))
    if git(dest, "rev-parse", "HEAD") != TAGS[tag] or git(dest, "status", "--porcelain"):
        raise ValueError(f"Sai mã nguồn {tag}")
    return dest


def verify_lock(root, dest, tag):
    path = (root if tag == "v1.0" else dest)/f"logs/test_lock_{tag}.json"
    lock = json.loads(path.read_bytes())
    if lock["tag"] != tag:
        raise ValueError(tag)
    if tag == "v1.0" and sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest() != V1:
        raise ValueError("Sai biên bản v1.0")
    for name, expected in lock.get("code_sha256", {}).items():
        if sha256((CODE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Sai luật {tag} {name}")
    for name, expected in lock["versions"].items():
        if version(name) != expected:
            raise ValueError(f"Cần {name}=={expected}, đang có {version(name)}")
    for name, expected in lock["sha256"].items():
        if (name.startswith(("models/", "cache/", "data/gt/gt_moi_test_"))
                or name in (lock.get("a_profile"), "data/splits/val.txt")):
            if digest(root/name) != expected:
                raise ValueError(f"Sai SHA-256 {tag} {name}")
    return lock


def schedule(clean, extended, real, labeled):
    jobs = {}
    for method in VERSIONS:
        rows = extended if method in BASE else clean
        items = [("test", r["filename"]) for r in rows]
        if labeled or method in ("A", "B", "C24"):
            items += [("reality", k) for k in real]
        if len(set(items)) != len(items):
            raise ValueError("Trùng ảnh trong lịch chạy")
        jobs[method] = items
    return jobs


def resume_slots(root, jobs, receipt):
    """Bảo toàn chỉ số của từng (tập, tên ảnh) trong lịch 10.11, cả ảnh đã nhận lượt."""
    old = root/"logs/thay_started.json"
    if output_root(root) == root or not old.exists():
        return {m: list(range(len(items))) for m, items in jobs.items()}
    prior = json.loads(old.read_bytes())
    path = root/"results/thay_test_loc.csv"
    if digest(path) != prior["filter"] or any(prior[k] != receipt[k] for k in ("data", "tags", "locks")):
        raise ValueError("Dữ liệu hoặc bản khóa khác lượt 10.11")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    real = [k for part, k in jobs["A"] if part == "reality"]
    previous = schedule([r for r in rows if r["sach"] == "True"],
                        [r for r in rows if r["mo_rong"] == "True"], real,
                        any(part == "reality" for part, k in jobs["C"]))
    if sha256(json_bytes(previous)).hexdigest() != prior["jobs"]:
        raise ValueError("Không khôi phục được lịch 10.11")
    slots = {}
    for method, items in jobs.items():
        lookup = {item: i for i, item in enumerate(previous[method])}
        slots[method] = [lookup.setdefault(item, len(lookup)) for item in items]
    return slots


def run_once(root, work, jobs, locks):
    out = output_root(root)
    stamp = out/"logs/thay_started.json"
    prior = stamp if stamp.exists() else root/"logs/thay_started.json"
    start = json.loads(prior.read_bytes())["start"] if prior.exists() else datetime.now(VN).isoformat()
    receipt = dict(start=start, tags=TAGS, code=git(CODE, "rev-parse", "HEAD"),
                   data=digest(root/"logs/thay_data.json"), filter=digest(out/"results/thay_test_loc.csv"),
                   locks={tag: sha256(json_bytes(lock)).hexdigest() for tag, lock in locks.items()},
                   checkpoints={name: h for lock in locks.values() for name, h in lock["sha256"].items()
                                if name.endswith((".safetensors", ".pt", ".pth", ".onnx"))
                                and not name.endswith("/training.pt")},
                   counts={m: len(v) for m, v in jobs.items()}, rule="R3(A,B,C24)",
                   jobs=sha256(json_bytes(jobs)).hexdigest(), gpu="Tesla T4", batch=1, warmup=10)
    slots = resume_slots(root, jobs, receipt)
    receipt["slots"] = slots
    publish(stamp, json_bytes(receipt))
    outputs = {"test": {}, "reality": {}}
    for method, items in jobs.items():
        tag = VERSIONS[method]
        plan = work/f"{method}.json"
        plan.write_bytes(json_bytes(dict(root=str(root), lock=locks[tag], slots=slots[method],
                                         jobs=[(str(work/(part+"_pre")), k) for part, k in items])))
        subprocess.run([sys.executable, str(CODE/"src/thay_worker.py"), str(plan), method],
                       cwd=work/tag, check=True)
        for i, (part, k) in zip(slots[method], items, strict=True):
            row = json.loads((root/f"preds/thay_10_11/{method}/{i}.json").read_bytes())
            if row["image_id"] != k or row["method"] != method:
                raise ValueError("Dự đoán khác lịch")
            outputs[part].setdefault(method, {})[k] = row
    return outputs, date.fromisoformat(start[:10])


def business(raw, day):
    result = {m: {k: dict(parsed_record(p), seller=p["fields"]["SELLER"], address=p["fields"]["ADDRESS"],
                          ms=p["latency_ms"], error=p["error"]) for k, p in rows.items()}
              for m, rows in raw.items()}
    fused = result["R3"] = {}
    for k, c in raw.get("C24", {}).items():
        inputs = dict(C21=c, A=raw["A"][k], B=raw["B"][k])
        row = combine(inputs, "R3", day)
        row["time"] = result["C24"][k]["time"]  # Giữ nguyên ngày ISO do R3 chọn.
        times = [p["latency_ms"] for p in inputs.values()]
        fused[k] = dict(row, seller=c["fields"]["SELLER"], address=c["fields"]["ADDRESS"],
                        ms=sum(times) if None not in times else None,
                        error="; ".join(p["error"] for p in inputs.values() if p["error"]) or None)
    return result


def finish(root, data, outputs, day, audit=None):
    rows, clean, extended, actual, real, counts, human = data
    test = business(outputs["test"], day)
    reality = business(outputs["reality"], day)
    for method, records in test.items():
        publish(root/f"exports/thay_test_{method}.json", json_bytes(list(records.values())))
    labels = list(compare_labels(rows, human))
    scores = list(table("thay_test_sach", clean, test))
    scores.extend(table("v10_mo_rong", extended, {m: test[m] for m in BASE}))
    summary = [f"Có {len(real)} ảnh, {len(actual)} ảnh có nhãn. Danh mục riêng trong logs/thay_data.json."]
    if actual:
        scores.extend(table("Reality", actual, reality))
    empty = []
    for m in ("C24", "R3"):
        records = list(reality[m].values())
        for path, content in export_contents(root/f"exports/thay_reality_{m}", records).items():
            publish(path, content)
        row = dict(ban=m, n=len(records), loi=sum(bool(p["error"]) for p in records))
        for f in ("seller", "address", "date", "time", "total_cost_vnd"):
            row[f+"_trong_pct"] = pct(sum(p[f] in (None, "") for p in records), len(records))
        row["co_pct"] = pct(sum(bool(set(p["flags"]) & FLAGS.keys()) if m == "R3" else bool(p["flags"])
                                for p in records), len(records))
        empty.append(row)
        summary.append(f"\n{m} có {row['co_pct']}% ảnh có cờ và {row['loi']} ảnh lỗi. "
                       "Tỷ lệ trống từng trường ở thay_test_reality.csv.")
    files = {}
    for name, content in (("diem", scores), ("nhan", labels), ("reality", empty)):
        files[f"thay_test_{name}.csv"] = csv_content(content)
    files["BAO_CAO_10_11.md"] = report(scores, labels, counts, summary, audit).encode()
    for name, content in files.items():
        publish(root/"results"/name, content)
    done = dict(day=day.isoformat(), finished=datetime.now(VN).isoformat(),
                clean=len(clean), extended=len(extended), reality=len(real),
                labeled=len(actual), common=labels[0]["n"], totals=[r for r in scores if r["theo"] == "all"],
                sha256={n: sha256(b).hexdigest() for n, b in files.items()})
    publish(root/DONE, json_bytes(done))
    print("BAO CAO 10.11")
    print(files["BAO_CAO_10_11.md"].decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--mount", type=Path, default=Path("/content/drive"))
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    root = args.root
    if (root/"logs/thay_timestamp.json").exists() and (output_root(root)/DONE).exists():
        raise FileExistsError("Đã hoàn tất. Xem results/BAO_CAO_10_11.md, không chạy lại.")
    folder = source(args.mount)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("Chọn GPU Tesla T4")
    with TemporaryDirectory(dir="/content", prefix="thay_") as directory:
        work = Path(directory)
        locks = {tag: verify_lock(root, checkout(work, tag), tag) for tag in TAGS}
        data = prepare(root, work, folder)
        _, clean, extended, actual, real, *_ = data
        jobs = schedule(clean, extended, real, bool(actual))
        outputs, day = run_once(root, work, jobs, locks)
        audit = json.loads((root/"logs/thay_timestamp.json").read_bytes())["splits"]
        finish(output_root(root), data, outputs, day, audit)


if __name__ == "__main__":
    main()
