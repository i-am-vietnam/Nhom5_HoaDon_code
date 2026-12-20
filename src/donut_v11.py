"""Lưới suy luận trên val. Không có tùy chọn test hoặc huấn luyện."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import re
from time import perf_counter

from .config import DRIVE_ROOT, FIELDS
from .evaluate import evaluate, load_jsonl
from .run_test import warm_model


def configs(crops, penalties):
    for penalty, crop, beams, ngram in product(penalties, crops, (1, 3, 5), (0, 4)):
        yield dict(crop=crop, num_beams=beams, no_repeat_ngram_size=ngram, repetition_penalty=penalty)


def bounds(boxes, width, height):
    if not boxes:
        return (0, 0, width, height)
    x, y, right, bottom = zip(*boxes)
    dx, dy = .08 * (max(right) - min(x)), .08 * (max(bottom) - min(y))
    return (max(0, math.floor(min(x)-dx)), max(0, math.floor(min(y)-dy)),
            min(width, math.ceil(max(right)+dx)), min(height, math.ceil(max(bottom)+dy)))


def repeated(value):
    return bool(re.search(r"\b(\w+)(?:\s+\1){3,}\b", value or "", re.I))


def load_predictor(root, need_yolo):
    import torch
    from PIL import Image
    from .demo import checked, load_lock
    from .donut_prepare import parse_sequence
    from .donut_v2_val import CHECKPOINT, check_best
    from .method_c_donut import load_checkpoint

    lock = load_lock(root)
    check_best(root, 8)
    for name in lock["sha256"]:
        if name.startswith(CHECKPOINT.as_posix() + "/"):
            checked(root, lock, name)
    model, processor, size, length = load_checkpoint(root / CHECKPOINT)
    model.eval().to("cuda")
    if need_yolo:
        from ultralytics import YOLO
        from .method_b_yolo_vietocr import detect
        import numpy as np
        from .official_val import B_CONF, B_IMGSZ
        detector = YOLO(str(checked(root, lock, "models/yolo/best.pt")))
        if detector.names != dict(enumerate(FIELDS)):
            raise ValueError("Sai thứ tự lớp YOLO.")
        b = lock["B"]
        if (b["conf"], b["imgsz"]) != (B_CONF, B_IMGSZ):
            raise ValueError("Sai cấu hình YOLO v1.0.")

    @torch.inference_mode()
    def predict(path, crop, **options):
        with Image.open(path) as source:
            image = source.convert("RGB")
        if crop == "yolo":
            bgr = np.asarray(image)[:, :, ::-1].copy()
            boxes = [box for box, _, _ in detect(bgr, detector, b["conf"], b["imgsz"])]
            image = image.crop(bounds(boxes, *image.size))
        with torch.autocast("cuda", dtype=torch.float16):
            pixels = processor.image_processor([image], size=dict(height=size[0], width=size[1]),
                                               return_tensors="pt").pixel_values.to("cuda")
            ids = model.generate(pixel_values=pixels, max_length=None, max_new_tokens=length,
                                 do_sample=False, early_stopping=options["num_beams"] > 1, **options)
        sequence = processor.tokenizer.decode(ids[0, 1:].tolist(), skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
        fields, parsed = parse_sequence(sequence)
        return (fields, [], None) if parsed else (dict.fromkeys(FIELDS), [], "parse_fail")
    return predict


def measure(keys, method, predict, sync):
    for key in keys:
        sync()
        start = perf_counter()
        try:
            fields, boxes, error = predict(key)
        except Exception as exc:
            fields, boxes, error = dict.fromkeys(FIELDS), [], type(exc).__name__
            print(method, key, error, flush=True)
        sync()
        yield dict(image_id=key, method=method, fields=fields, boxes=boxes, error=error,
                   latency_ms=(perf_counter()-start)*1000)


def score(gt, pred):
    scores = evaluate(gt, pred)
    s = scores["summary"]
    return {**{k: s[k] for k in ("macro_f1", "cer", "latency_mean_ms", "latency_median_ms", "images_with_error")},
            **{"f1_"+r["field"]: r["f1"] for r in scores["per_field"]},
            "repeat_images": sum(any(repeated(v) for v in row["fields"].values()) for row in pred.values())}


def rank(row):
    return tuple(float(row[k])*sign for k, sign in (("macro_f1", -1), ("cer", 1), ("latency_mean_ms", 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--crop", choices=["none", "yolo", "both"], default="both")
    parser.add_argument("--continue-grid", action="store_true", help="Chỉ sau khi duyệt 12 cấu hình đầu")
    args = parser.parse_args()
    root = args.root
    import torch
    from .demo import checked, load_lock
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Cần GPU T4.")
    ids = checked(root, load_lock(root), "data/splits/val.txt").read_text(encoding="utf-8-sig").split()
    gt = load_jsonl(root / "data/gt/gt_val_v1.jsonl")
    if len(gt) != 116 or set(ids) != set(gt) or len(ids) != 116:
        raise ValueError("Cần đúng 116 ảnh val gt_v1.")
    path = root / "results/donut_v11_val_grid.csv"
    path.parent.mkdir(exist_ok=True)
    crops = ("none", "yolo") if args.crop == "both" else (args.crop,)
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    def done(cfg):
        return any(all(str(row[k]) == str(v) for k, v in cfg.items()) for row in rows)

    first = list(configs(("none", "yolo"), [1.0]))
    if args.continue_grid and not all(map(done, first)):
        raise ValueError("Chưa đủ 12 cấu hình đầu.")
    if len(rows) == 24 or (len(rows) == 12 and all(map(done, first)) and not args.continue_grid):
        print("BAO CAO", len(rows), "cấu hình đã lưu. Đề xuất", min(rows, key=rank))
        return
    predict = load_predictor(root, "yolo" in crops)
    sync = torch.cuda.synchronize
    # Đo mẫu trên val trước khi quyết định chạy cả lưới.
    start = perf_counter()
    for cfg in configs(crops, [1.0]):
        for key in ids[:3]:
            predict(root / "data/images_pre" / key, **cfg)
    sync()
    minutes = (perf_counter()-start) / (len(crops)*6*3) * 24*126/60
    print(f"Ước tính 24 cấu hình: {minutes:.1f} phút", flush=True)
    gate = root / "logs/donut_v11_limit12.txt"
    if minutes > 60 and not gate.exists():
        with gate.open("x", encoding="utf-8") as f:
            f.write(f"Ước tính {minutes:.1f} phút. Chờ duyệt sau 12 cấu hình.")
    limited = not args.continue_grid and gate.exists()
    for cfg in configs(crops, [1.0] if limited else [1.0, 1.2]):
        if done(cfg):
            continue
        def one(key):
            return predict(root / "data/images_pre" / key, **cfg)
        warm_model(ids, "C11 val", one, sync)
        pred = {r["image_id"]: r for r in measure(ids, "C11", one, sync)}
        row = {**cfg, **score(gt, pred)}
        if any(r["error"] not in (None, "parse_fail") for r in pred.values()):
            raise RuntimeError(f"Lỗi suy luận ở {cfg}, chưa ghi cấu hình này.")
        with path.open("a" if rows else "x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not rows:
                writer.writeheader()
            writer.writerow(row)
        rows.append(row)
        print(len(rows), row, flush=True)
    report = f"BAO CAO val 116 ảnh, {len(rows)} cấu hình. Đề xuất " + json.dumps(min(rows, key=rank))
    if len(rows) < 24:
        report += "\nChưa đủ lưới. Chờ duyệt trước khi chạy tiếp với --continue-grid."
    print(report)
    log = root / f"logs/donut_v11_val_{len(rows)}.txt"
    if not log.exists():
        with log.open("x", encoding="utf-8") as f:
            f.write(report + "\n" + path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    main()
