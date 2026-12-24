"""Tiến trình độc lập nạp src từ đúng thẻ Git trong thư mục làm việc."""
import argparse
import json
from pathlib import Path
import sys


def predictor(root, method, lock):
    import torch
    from src.config import FIELDS, LABEL2ID
    from src.run_test import measured_rows, warm_model

    if method in ("C23", "C24"):
        from src.test_v23 import predictor as donut
        return donut(root, lock, torch) if method == "C23" else donut(root, lock, torch, method)
    if method == "A":
        from src.method_a_ppocr import make_engine, recognize
        from src.rules_a import assign_fields
        engine = make_engine(root/"cache/rapidocr")
        profile = json.loads((root/lock["a_profile"]).read_bytes())

        def predict(folder, key):
            size, lines = recognize(engine, folder/key)
            fields, boxes = assign_fields(lines, size, profile=profile)
            return fields, boxes, None
    elif method == "B":
        from ultralytics import YOLO
        from src.method_b_yolo_vietocr import infer, make_reader
        detector = YOLO(str(root/"models/yolo/best.pt"))
        if detector.names != {i: label for label, i in LABEL2ID.items()}:
            raise ValueError("Sai lớp YOLO")
        reader = make_reader(root/"cache/torch")
        b = lock["B"]

        @torch.inference_mode()
        def predict(folder, key):
            fields, boxes = infer(folder/key, detector, reader, b["conf"], b["margin_x"], b["imgsz"],
                                  vertical_margin=b["margin_y"])
            return fields, boxes, None
    else:
        from src.donut_train import predict_fields
        from src.method_c_donut import load_checkpoint
        model, processor, size, length = load_checkpoint(root/lock["C"]["checkpoint"])
        model.eval().to("cuda")

        def predict(folder, key):
            fields, ok = predict_fields(torch, model, processor, folder, key, size, length)
            return (fields, [], None) if ok else (dict.fromkeys(FIELDS), [], "parse_fail")

    sync = torch.cuda.synchronize
    warm = (root/"data/splits/val.txt").read_text(encoding="utf-8-sig").split()
    warm_model(warm, method, lambda k: predict(root/"data/images_pre", k), sync)
    return lambda folder, key: next(measured_rows([key], method, lambda k: predict(folder, k), sync))


def collect(directory, method, jobs, factory, slots=None):
    from src.config import FIELDS
    from src.prepare_data import write_new

    directory.mkdir(parents=True, exist_ok=True)
    infer = None
    if slots is None:
        slots = range(len(jobs))
    for i, (folder, key) in zip(slots, jobs, strict=True):
        item = directory/f"{i}.json"
        claim = directory/f"{i}.started"
        if item.exists():
            row = json.loads(item.read_bytes())
        elif claim.exists():
            row = dict(image_id=key, method=method, fields=dict.fromkeys(FIELDS),
                       boxes=[], latency_ms=None, error="interrupted_before_save")
        else:
            if infer is None:
                infer = factory()
            with claim.open("xb") as stream:
                stream.write(key.encode())
            row = infer(Path(folder), key)
        if row["image_id"] != key or row["method"] != method:
            raise ValueError("Sai dự đoán đã lưu")
        if not item.exists():
            tmp = directory/f"{i}.part"
            if tmp.exists():
                try:
                    saved = json.loads(tmp.read_bytes())
                    if saved["image_id"] == key and saved["method"] == method:
                        tmp.rename(item)
                except (KeyError, ValueError):
                    pass
            if not item.exists():
                path = item if tmp.exists() else tmp
                write_new(path, (json.dumps(row, ensure_ascii=False)+"\n").encode())
                if path == tmp:
                    tmp.rename(item)
        if (i+1) % 50 == 0:
            print(method, i+1, "/", len(jobs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("method", choices=["A", "B", "C", "C23", "C24"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--v25-labels", action="store_true")
    group.add_argument("--v25-test", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    plan = json.loads(args.plan.read_bytes())
    root = Path(plan["root"])
    method = args.method
    folder = "preds/v25_labels" if args.v25_labels else "preds/thay_10_11"

    def factory():
        infer = predictor(root, method, plan["lock"])
        if args.v25_test:
            return lambda path, k: dict(infer(path, k), session=plan["session"])
        return infer

    if args.v25_test:
        folder = "preds/test_v25_missing"
    collect(root/folder/method, method, plan["jobs"], factory, plan["slots"])


if __name__ == "__main__":
    main()
