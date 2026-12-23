"""10.7b – tiếp tục từ trọng số v2.3 vòng 4, chỉ dùng train và hai val."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from . import donut_v23_train as base
from .apply_gt_v2 import labels_bytes, revised
from .build_gt_moi import json_bytes
from .config import DRIVE_ROOT
from .evaluate import load_jsonl
from .normalize_business import csv_content
from .test_v21 import digest, publish

LOCK = base.LOCK.with_name("test_lock_v2.3.json")
PROJECT = "models/donut_v24"
PROBE = "logs/donut_v24_smoke.json"
EPOCHS = 3
SIZE = (1920, 1440)


def prepare(root, lock):
    if (lock["tag"], lock["epoch"], tuple(lock["size"])) != ("v2.3", 4, SIZE):
        raise ValueError("Cần bản khóa v2.3 vòng 4, 1920 × 1440.")
    source = lock["checkpoint"]
    if source != "models/donut_v23/epoch_04_"+lock["checkpoint_id"]:
        raise ValueError("Sai thư mục trọng số nguồn.")
    for name, expected in lock["sha256"].items():
        if name.startswith(source+"/") and digest(root/name) != expected:
            raise ValueError(f"Sai bản lưu nguồn {name}")
    (mc, new, val, original), _ = base.datasets(root, json.loads(base.LOCK.read_bytes()), full=True)
    if original != lock["signature"] or len(new) != 438:
        raise ValueError("Tập học không khớp v2.3 đã khóa.")
    # Tái tạo trên Drive khi bước 10.7b chạy trên máy cá nhân.
    for split, group in (("train", mc), ("val", val["mc"])):
        path = root/f"data/gt/gt_{split}_v2.jsonl"
        publish(path, labels_bytes(revised(group, {})))
    train = load_jsonl(root/"data/gt/gt_train_v2.jsonl")
    targets = {"mc": load_jsonl(root/"data/gt/gt_val_v2.jsonl"), "moi": revised(val["moi"], {})}
    new = revised(new, {})
    signature = sha256(json_bytes(["v2.4", digest(LOCK), EPOCHS, SIZE, train, new, targets])).hexdigest()
    return train, new, targets, signature


def save_history(torch, root, history, *, just_checked=False):
    if not just_checked:
        base.check_training(torch, *history[-1])
    for _, state in history:
        epoch = state["epoch"]
        publish(root/f"logs/donut_v24_epoch_{epoch:02}.json", json_bytes(state))
        rows = [s["metrics"] for _, s in history[:epoch]]
        # Cố định thứ tự cột cả khi đọc lại state.json đã sắp khóa.
        ordered = [dict(sorted(row.items())) for row in rows]
        publish(root/f"results/donut_v24_val_epoch_{epoch:02}.csv", csv_content(ordered))
    if len(history) == EPOCHS:
        publish(root/"results/donut_v24_val_epochs.csv", csv_content(ordered))


def train(torch, root, data, lock, full, resume):
    project = root/PROJECT
    history = base.completed(project)
    signature = data[-1]
    use_gc = lock["gradient_checkpointing"]
    for folder, state in history:
        if (state["signature"] != signature or tuple(state["size"]) != SIZE or state["smoke"]
                or state["gradient_checkpointing"] != use_gc or state["epoch"] > EPOCHS
                or folder.name != f"epoch_{state['epoch']:02}_{state['checkpoint_id']}"
                or not math.isfinite(state["metrics"]["mean_macro_f1"])):
            raise ValueError("Bản lưu v2.4 không đúng cấu hình.")
    probe = root/PROBE
    if probe.exists():
        if json.loads(probe.read_bytes())["signature"] != signature:
            raise ValueError("Dữ liệu khác lượt thử.")
    elif full or history:
        raise ValueError("Cần chạy thử và duyệt G2 trước.")
    else:
        stats = base.fit(torch, root, lock, data, SIZE, use_gc, True, [],
                         project=PROJECT, epochs=EPOCHS, after_epoch=save_history)
        publish(probe, json_bytes(dict(signature=signature, samples=20, **stats)))
    if not full:
        print("BAO CAO", probe.read_text(encoding="utf-8"), "CẦN XÁC NHẬN – G2")
        return
    if history and not resume:
        raise FileExistsError("Đã lưu vòng v2.4, bật RESUME.")
    if resume and not history:
        raise FileNotFoundError("Không có vòng v2.4 hoàn tất để tiếp tục.")
    project.mkdir(parents=True, exist_ok=True)
    if history:
        save_history(torch, root, history)
    if len(history) < EPOCHS:
        torch.manual_seed(base.SEED)
        base.fit(torch, root, lock, data, SIZE, use_gc, False, history,
                 project=PROJECT, epochs=EPOCHS, after_epoch=save_history)
    if len(history) != EPOCHS:
        raise ValueError("Chưa đủ ba vòng.")
    path, state = max(history, key=lambda item: item[1]["metrics"]["mean_macro_f1"])
    base.readable_weights(path)
    best = dict(path=path.relative_to(root).as_posix(), metrics=state["metrics"])
    publish(project/"best.json", json_bytes(best))
    print("BAO CAO", best, "Chưa khóa v2.4. Không chạy test.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and not args.full:
        parser.error("--resume cần --full")
    import torch
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Chọn GPU T4.")
    lock = json.loads(LOCK.read_bytes())
    data = prepare(args.root, lock)
    print("MC-OCR", len(data[0]), "mới", len(data[1]), "× 2, val", *map(len, data[2].values()))
    train(torch, args.root, data, lock, args.full, args.resume)


if __name__ == "__main__":
    main()
