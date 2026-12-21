"""Chỉ sinh C21 trên hai tập val. Khôi phục từ từng ảnh đã lưu."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from .build_gt_moi import verify, json_bytes
from .config import DRIVE_ROOT
from .evaluate import load_jsonl, paired_images, validate_method
from .test_v21 import LOCK, digest, predictor, publish

SETS = {"val": ("gt_val_v1.jsonl", "data/images_pre", 116),
        "val_moi": ("gt_moi_val.jsonl", "data/moi/images_pre", 25)}


def labels(root):
    verify(root, "val")
    groups = {}
    for split, (file, _, count) in SETS.items():
        gt = load_jsonl(root/"data/gt"/file)
        folder = "data/moi/splits" if split == "val_moi" else "data/splits"
        ids = (root/folder/"val.txt").read_text(encoding="utf-8-sig").splitlines()
        if len(gt) != count or len(ids) != count or gt.keys() != set(ids):
            raise ValueError(f"Sai danh sách {split}")
        groups[split] = gt
    return groups


def run(root):
    import torch
    lock = json.loads(LOCK.read_bytes())
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != lock["gpu"]:
        raise RuntimeError("Chọn GPU T4.")
    for pkg, expected in lock["versions"].items():
        if version(pkg) != expected:
            raise RuntimeError(f"Cần {pkg}=={expected}.")
    for path, expected in lock["sha256"].items():
        if path.startswith("models/") or path in ("data/splits/val.txt", "logs/gt_moi.json"):
            if digest(root/path) != expected:
                raise ValueError(f"Sai bản khóa ở {path}")
    groups = labels(root)
    log = root/"logs/c21_val_inputs.json"
    stamp = dict(model=lock["checkpoint"], gt={s: digest(root/"data/gt"/cfg[0]) for s, cfg in SETS.items()})
    if not log.exists() and any((root/"preds").glob("C21_val*")):
        raise ValueError("Có dự đoán val chưa rõ nguồn, dừng để bảo toàn.")
    publish(log, json_bytes(stamp))
    infer = None
    for split, gt in groups.items():
        folder = root/SETS[split][1]
        out = root/f"preds/C21_{split}.jsonl"
        if not out.exists():
            rows = []
            for key in gt:
                if Path(key).name != key or not (folder/key).is_file():
                    raise ValueError(f"Thiếu ảnh {key}")
                cache = root/"preds/C21_val_progress"/split/(key+".json")
                if not cache.exists():
                    if infer is None:
                        infer = predictor(root, lock, torch)
                    publish(cache, json_bytes(infer(folder, key)))
                row = json.loads(cache.read_bytes())
                if row["image_id"] != key or row["method"] != "C21":
                    raise ValueError(f"Sai dự đoán {key}")
                rows.append(json_bytes(row))
            publish(out, b"".join(rows))
        pred = load_jsonl(out)
        paired_images(gt, pred)
        validate_method(pred, "C21")
        print(split, len(pred), "ảnh, số lỗi", sum(bool(r["error"]) for r in pred.values()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
