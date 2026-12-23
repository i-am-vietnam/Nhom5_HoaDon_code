"""10.8 – chỉ val, tái dùng từng tệp dự đoán, đối chiếu nhật ký trước G4."""
import argparse
import gc
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from .apply_gt_v2 import labels_bytes, revised
from .config import DRIVE_ROOT, FIELDS
from .donut_train import predict_fields
from .evaluate import evaluate, load_jsonl, validate_method
from .method_c_donut import load_checkpoint
from .normalize_business import csv_content
from .test_v21 import digest, publish

SIZE = (1920, 1440)
SIGNATURE = "c38c8ee867e8c7663046ad8357499dfce575418ce8739434b694ffff4e239bdc"
LABELS = {
    "gt_val_v1.jsonl": "721bb82caad5b9af8896ef9a9ea06c4daf3c04cdee7a9e386ec84860824c091c",
    "gt_val_v2.jsonl": "63f4a800faa8cd6894b2d0498c0fb263d2cbd25c24d5682b31209efb6977f43a",
    "gt_moi_val.jsonl": "6f9ade7124df244c324c7636a82dd472ba8bb1af2b6d3a5bf17949ccaf777124",
}
NEW_HASH = "74c343bcd4635232a3f0dab6452889d8ecb219339adebfa37651ff169cef8e3f"
RUNS = {
    "v23_04": "65bd59fb54224bad9907e0f9f0373736",
    "v24_01": "2ef399208b624b86ac0b76b0eebceb09",
    "v24_02": "0a31452f60b545e5a21e739e31d90712",
    "v24_03": "d4d5de36bd3047f4962e3f3ea55e0603",
}
METRICS = ("mc_macro_f1", "moi_macro_f1", "mean_macro_f1", "mc_cer", "moi_cer")
SUMMARY = "logs/val_10_8.json"


def truths(root):
    folder = root/"data/gt"
    for name, expected in LABELS.items():
        if digest(folder/name) != expected:
            raise ValueError(f"Nhãn val khác bản đã kiểm tra {name}")
    old = dict(mc=load_jsonl(folder/"gt_val_v1.jsonl"), moi=load_jsonl(folder/"gt_moi_val.jsonl"))
    new = dict(mc=load_jsonl(folder/"gt_val_v2.jsonl"), moi=revised(old["moi"], {}))
    if (len(old["mc"]) != 116 or len(old["moi"]) != 25 or new["mc"] != revised(old["mc"], {})
            or sha256(labels_bytes(new["moi"])).hexdigest() != NEW_HASH):
        raise ValueError("Sai bộ nhãn val v2.4.")
    changes = {part: {f: sum(r["fields"][f] != new[part][k]["fields"][f] for k, r in group.items())
                      for f in FIELDS} for part, group in old.items()}
    return old, new, changes


def log_metrics(root, run):
    version, epoch = run.split("_")
    record = json.loads((root/f"logs/donut_{version}_epoch_{epoch}.json").read_bytes())
    if record["epoch"] != int(epoch):
        raise ValueError(f"Sai vòng {run}")
    if version == "v23":
        return record
    if (record["signature"] != SIGNATURE or record["checkpoint_id"] != RUNS[run]
            or tuple(record["size"]) != SIZE or record["max_length"] != 193 or record["smoke"]):
        raise ValueError(f"Sai nhật ký {run}")
    return record["metrics"]


def cache(root, run, part):
    return root/f"preds/val_10_8/{run}_{part}.jsonl"


def infer_missing(root, run, truth):
    missing = [p for p in truth if not cache(root, run, p).exists()]
    if not missing:
        return
    import torch
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Cần T4 để tạo dự đoán còn thiếu.")
    version, epoch = run.split("_")
    path = root/f"models/donut_{version}/epoch_{epoch}_{RUNS[run]}"
    state = json.loads((path/"state.json").read_bytes())
    if (state["checkpoint_id"] != RUNS[run] or state["epoch"] != int(epoch)
            or state["metrics"] != log_metrics(root, run) or state["smoke"]):
        raise ValueError(f"Sai checkpoint {run}")
    if version == "v23":
        lock = json.loads((Path(__file__).resolve().parents[1]/"logs/test_lock_v2.3.json").read_bytes())
        for name, expected in lock["sha256"].items():
            if name.startswith(lock["checkpoint"]+"/") and digest(root/name) != expected:
                raise ValueError(f"Sai tệp đã khóa {name}")
    elif state["signature"] != SIGNATURE:
        raise ValueError(f"Sai bộ dữ liệu {run}")
    model, processor, size, length = load_checkpoint(path)
    if size != SIZE or length != (191 if version == "v23" else 193):
        raise ValueError(f"Sai cấu hình {run}, {size}, {length}")
    model.to("cuda").eval()
    for part in missing:
        folder = root/("data/images_pre" if part == "mc" else "data/moi/images_pre")
        keys = list(truth[part])
        print(run, part, len(keys), size, length, flush=True)
        for key in keys[:10]:
            predict_fields(torch, model, processor, folder, key, size, length)
        records = {}
        for key in keys:
            torch.cuda.synchronize()
            start = perf_counter()
            fields, ok = predict_fields(torch, model, processor, folder, key, size, length)
            torch.cuda.synchronize()
            records[key] = dict(image_id=key, method="C", fields=fields if ok else dict.fromkeys(FIELDS),
                                error=None if ok else "parse_fail", boxes=[], latency_ms=(perf_counter()-start)*1000,
                                checkpoint_id=RUNS[run])
        publish(cache(root, run, part), labels_bytes(records))
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


def score(run, version, gt, predictions):
    row = dict(run=run, labels=version)
    for part, group in gt.items():
        pred = predictions[part]
        validate_method(pred, "C")
        if any(r["checkpoint_id"] != RUNS[run] or r["error"] not in (None, "parse_fail") for r in pred.values()):
            raise ValueError(f"Sai nguồn hoặc lỗi dự đoán {run} {part}")
        summary = evaluate(group, pred)["summary"]
        for metric in ("macro_f1", "cer"):
            row[f"{part}_{metric}"] = summary[metric]
    row["mean_macro_f1"] = mean([row["mc_macro_f1"], row["moi_macro_f1"]])
    return {k: row[k] for k in ("run", "labels", *METRICS)}


def decide(rows, logs):
    indexed = {(r["run"], r["labels"]): r for r in rows}
    for run in RUNS:
        original = indexed[run, "v1" if run == "v23_04" else "v2"]
        for k in METRICS:
            if original[k] != logs[run][k]:
                raise ValueError(f"Dừng G4, {run} {k} chấm lại {original[k]} khác log {logs[run][k]}")
    delta = (Decimal(str(indexed["v24_03", "v2"]["mean_macro_f1"]))
             - Decimal(str(indexed["v23_04", "v2"]["mean_macro_f1"])))
    return float(delta), delta >= Decimal("0.005")


def run_comparison(root, infer=False):
    old, new, changes = truths(root)
    print("Số trường đổi", changes)
    logs = {k: log_metrics(root, k) for k in RUNS}
    rows = []
    for name in RUNS:
        if infer:
            infer_missing(root, name, new)
        pred = {part: load_jsonl(cache(root, name, part)) for part in new}
        if name == "v23_04":
            rows.append(score(name, "v1", old, pred))
        rows.append(score(name, "v2", new, pred))
    print("BAO CAO 10.8")
    print("Phiên bản | Nhãn | MC F1 | Mới F1 | TB | MC CER | Mới CER")
    for row in rows:
        print(row["run"], row["labels"], *(f"{row[k]:.6f}" for k in METRICS), sep=" | ")
    delta, passed = decide(rows, logs)
    verdict = "ĐẠT ngưỡng khóa v2.4 vòng 3" if passed else "Kết quả âm, không khóa v2.4"
    report = dict(changes=changes, rows=rows, delta=delta, threshold=.005, passed=passed,
                  labels=LABELS, moi_v2=NEW_HASH, checkpoints=RUNS, verdict=verdict)
    publish(root/"results/val_10_8.csv", csv_content(rows))
    publish(root/SUMMARY, (json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    print("Khớp cả 4 nhật ký. G4", delta, verdict, "Chưa chạy test. Giữ nguyên checkpoint.")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--infer-missing", action="store_true")
    mode.add_argument("--labels-only", action="store_true")
    args = parser.parse_args(argv)
    if args.labels_only:
        print(LABELS, NEW_HASH, truths(args.root)[2])
    else:
        run_comparison(args.root, args.infer_missing)


if __name__ == "__main__":
    main()
