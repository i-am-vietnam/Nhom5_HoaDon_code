"""Cache dòng RapidOCR và gán trường hóa đơn theo phương pháp A."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback

from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl
from .prepare_data import write_new
from .preprocess import read_image
from .rules_a import assign_fields


def make_engine(cache):
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

    cache.mkdir(parents=True, exist_ok=True)
    params = {"Global.model_root_dir": str(cache), "Global.use_cls": False,
              "EngineConfig.onnxruntime.use_cuda": False, "Det.lang_type": "ch", "Rec.lang_type": "latin"}
    for stage in ("Det", "Rec"):
        params[f"{stage}.engine_type"] = EngineType.ONNXRUNTIME
        params[f"{stage}.model_type"] = ModelType.MOBILE
        params[f"{stage}.ocr_version"] = OCRVersion.PPOCRV5
    return RapidOCR(params=params)


def recognize(engine, path):
    image = read_image(path)
    height, width = image.shape[:2]
    result = engine(image)
    boxes = result.boxes if result.boxes is not None else ()
    texts = result.txts if result.txts is not None else ()
    scores = result.scores if result.scores is not None else ()
    lines = [{"text": text, "polygon": [[float(x), float(y)] for x, y in quad], "score": float(score)}
             for quad, text, score in zip(boxes, texts, scores, strict=True)]
    return [width, height], lines


def save_rows(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    write_new(path, data.encode("utf-8"))


def run_ocr(root, ids, cache_path):
    try:
        from torch import cuda
    except ImportError:
        cuda = None

    engine = make_engine(root / "cache/rapidocr")
    print("RapidOCR PP-OCRv5 Latin mobile | ONNX Runtime CPU", flush=True)
    sync = cuda.synchronize if cuda is not None and cuda.is_available() else lambda: None
    source = root / "data/images_pre"
    for key in ids[:10]:
        try:
            recognize(engine, source / key)
        except Exception:
            print(f"Lỗi làm nóng OCR: {key}", flush=True)
            traceback.print_exc()
    rows = []
    for index, key in enumerate(ids, 1):
        error = None
        sync()
        start = perf_counter()
        try:
            size, lines = recognize(engine, source / key)
        except Exception as exc:
            print(f"Lỗi OCR {key}: {exc}", flush=True)
            traceback.print_exc()
            size, lines, error = None, [], f"{type(exc).__name__}: {exc}"
        sync()
        rows.append({"image_id": key, "image_size": size, "lines": lines,
                     "latency_ms": (perf_counter() - start) * 1000, "error": error})
        if index % 50 == 0:
            print(f"OCR {index}/{len(ids)} ảnh.", flush=True)
    save_rows(cache_path, rows)
    errors = sum(row["error"] is not None for row in rows)
    print(f"Cache OCR: {cache_path} | {len(rows)} ảnh | {errors} lỗi.")


def apply_rules(cache, ids, output, *, profile=None, include_cached_latency=True):
    rows = []
    for key in ids:
        ocr = cache[key]
        start = perf_counter()
        error = ocr["error"]
        fields, boxes = dict.fromkeys(FIELDS), []
        if error is None:
            try:
                fields, boxes = assign_fields(ocr["lines"], ocr["image_size"], profile=profile)
            except Exception as exc:
                print(f"Lỗi luật {key}: {exc}", flush=True)
                traceback.print_exc()
                error = f"{type(exc).__name__}: {exc}"
        rows.append({"image_id": key, "method": "A", "fields": fields, "boxes": boxes,
                     "latency_ms": ocr["latency_ms"] + (perf_counter() - start) * 1000
                     if include_cached_latency else None, "error": error})
    save_rows(output, rows)
    print(f"Dự đoán A: {output} | {len(rows)} ảnh | {sum(row['error'] is not None for row in rows)} lỗi.")


def cached_split(root, split, *, create=True):
    ids = (root / "data/splits" / f"{split}.txt").read_text(encoding="utf-8-sig").split()
    if not ids or any(Path(key).name != key for key in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Danh sách {split} rỗng, trùng hoặc có ID không hợp lệ.")
    cache_path = root / "cache" / f"ppocr_{split}.jsonl"
    if create and not cache_path.exists():
        run_ocr(root, ids, cache_path)
    cache = load_jsonl(cache_path)
    if set(cache) != set(ids):
        raise ValueError(f"{cache_path} không đủ đúng các ID của {split}.")
    return ids, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--stage", choices=("ocr", "rules", "both"), default="both")
    parser.add_argument("--output", type=Path, help="Tệp dự đoán riêng cho lượt chỉnh luật.")
    args = parser.parse_args()
    root = args.drive_root
    ids, cache = cached_split(root, args.split, create=args.stage != "rules")
    if args.stage in ("rules", "both"):
        apply_rules(cache, ids, args.output or root / "preds" / f"A_{args.split}.jsonl")
    else:
        print(f"Cache đã sẵn sàng: {root / 'cache' / f'ppocr_{args.split}.jsonl'} | {len(cache)} ảnh.")


if __name__ == "__main__":
    main()
