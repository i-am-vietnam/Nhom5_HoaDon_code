"""So luật A vòng 2 và đề xuất cấu hình cắt vùng B trên val ở G8."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
import traceback

from .config import DRIVE_ROOT, FIELDS, LABEL2ID
from .diagnose_val import train_profile, wrong_examples
from .evaluate import evaluate, load_jsonl, make_run_dir, paired_images, write_csv
from .method_a_ppocr import apply_rules, cached_split
from .method_b_yolo_vietocr import join_detections, make_reader, recognize_regions
from .preprocess import read_image
from .rules_a import normalized
from .validate_methods import fmt, rank, report, save_scores

HORIZONTAL = (("3px", 3, False), ("0.25h", .25, True), ("0.5h", .5, True), ("1.0h", 1., True))
VERTICAL = (2, 4)
THRESHOLDS = (.25, .40)


def previous_file(parent, pattern):
    paths = sorted(parent.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"Chưa có kết quả trước khớp {parent / pattern}.")
    return paths[-1]


def seller_dictionary(gt):
    counts = Counter(normalized(row["fields"]["SELLER"] or "") for row in gt.values())
    return {name: count for name, count in sorted(counts.items()) if name and count >= 3}


def compare_a(results):
    measurements = []
    for scores in results:
        summary = scores["summary"]
        by_field = {row["field"]: row for row in scores["per_field"]}
        by_field["ALL"] = summary
        for row in scores["supplemental"]:
            field = row["field"]
            by_field[field] = {**by_field[field], "cer_without_diacritics": row["cer_without_diacritics"]}
        measurements.append(by_field)
    rows = []
    for field in ("ALL", *FIELDS):
        for metric in ("macro_f1" if field == "ALL" else "f1", "cer", "exact_match", "cer_without_diacritics"):
            rows.append({"field": field, "metric": metric, **{f"round{i}": m[field][metric] for i, m in enumerate(measurements)}})
    return rows


def run_a(root, gt):
    train_ids, train_cache = cached_split(root, "train", create=False)
    val_ids, val_cache = cached_split(root, "val", create=False)
    train_gt = load_jsonl(root / "data/gt/gt_train.jsonl")
    if set(train_ids) != train_gt.keys():
        raise ValueError("GT train và cache train khác danh sách ảnh.")
    directory = root / "results/runs"
    round0 = root / "preds/A_val.jsonl"
    if not round0.is_file():
        round0 = previous_file(directory, "A_val_*/A_val.jsonl")
    round1 = previous_file(directory, "A_round1_val_*/A_val.jsonl")
    past = [evaluate(gt, load_jsonl(path)) for path in (round0, round1)]
    profile, _ = train_profile(train_gt, train_cache)
    profile["seller_dictionary"] = seller_dictionary(train_gt)

    output = make_run_dir(directory, "A_round2_val")
    with (output / "rules_from_train.json").open("x", encoding="utf-8") as stream:
        json.dump(profile, stream, ensure_ascii=False, indent=2)
    path = output / "A_val.jsonl"
    apply_rules(val_cache, val_ids, path, profile=profile)
    current = evaluate(gt, load_jsonl(path))
    save_scores(output, "A", current)
    rows = compare_a([*past, current])
    write_csv(output / "A_val_rounds_0_1_2.csv", rows)
    lines = ["A vòng 2/4. Dùng cache val, chấm cả ba vòng trên cùng GT.",
             f"Từ khóa và {len(profile['seller_dictionary'])} tên SELLER được rút từ GT train. "
             "Tần suất tối thiểu 3, RapidFuzz ratio ≥80 trên chữ bỏ dấu.",
             f"Vòng 0: {round0}", f"Vòng 1: {round1}",
             "Trường | Chỉ số | Vòng 0 | Vòng 1 | Vòng 2"]
    lines.extend(" | ".join([row["field"], row["metric"], *(fmt(row[f"round{i}"]) for i in range(3))]) for row in rows)
    lines.extend(wrong_examples(current))
    report(root, output, lines)


def recrop(root, gt, cached, reader, torch):
    grid = {(name, vertical): {} for name, _, _ in HORIZONTAL for vertical in VERTICAL}
    for index, (key, _, original) in enumerate(paired_images(gt, cached), 1):
        if Path(key).name != key:
            raise ValueError(f"ID ảnh val không hợp lệ: {key}")
        with torch.inference_mode():
            start = perf_counter()
            error = original["error"]
            try:
                image = read_image(root / "data/images_pre" / key) if not error else None
            except Exception as exc:
                traceback.print_exc()
                error = f"{type(exc).__name__}: {exc}"
            image_ms = (perf_counter() - start) * 1000
            detections = [(box["bbox"], LABEL2ID[box["label"]], box["conf"]) for box in original["boxes"]]
            for name, horizontal, relative in HORIZONTAL:
                for vertical in VERTICAL:
                    start = perf_counter()
                    failure, boxes = error, []
                    if not failure:
                        try:
                            boxes = recognize_regions(image, reader, detections, horizontal, vertical_margin=vertical,
                                                      scale_horizontal=relative)
                            torch.cuda.synchronize()
                        except Exception as exc:
                            print(f"VietOCR lỗi {key}, ngang {name}, dọc {vertical}px.")
                            traceback.print_exc()
                            failure = f"{type(exc).__name__}: {exc}"
                    grid[name, vertical][key] = (boxes, image_ms + (perf_counter() - start) * 1000, failure)
        if index % 20 == 0:
            print(f"B quét lề từ hộp E2: {index}/{len(gt)} ảnh.", flush=True)
    return grid


def summarize_grid(gt, grid, output):
    rows = []
    for (horizontal, vertical), cached in grid.items():
        for conf in THRESHOLDS:
            pred = {}
            for key, (boxes, latency, error) in cached.items():
                kept = [box for box in boxes if box["conf"] > conf]
                pred[key] = {"method": "B", "fields": join_detections(kept), "boxes": kept,
                             "latency_ms": latency, "error": error}
            scores = evaluate(gt, pred)
            name = f"h{horizontal}_v{vertical}_conf{conf:.2f}"
            save_scores(output / name, "B", scores, pred, shared_latency=True)
            rows.append({"config": name, "horizontal": horizontal, "vertical_px": vertical, "conf": conf,
                         "macro_f1": scores["summary"]["macro_f1"], "cer": scores["summary"]["cer"],
                         **{f"em_{row['field']}": row["exact_match"] for row in scores["per_field"]}})
    return rows, max(rows, key=rank)


def run_b(root, gt):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU cho VietOCR. Chạy sau khi Donut smoke hoàn tất.")
    parent = root / "results/runs"
    path = previous_file(parent, "B_e2_val_*/yolo_crops/B_val.jsonl")
    cached = load_jsonl(path)
    baseline = evaluate(gt, cached)["summary"]
    output = make_run_dir(parent, "B_margin_val")
    crops = recrop(root, gt, cached, make_reader(root / "cache/torch"), torch)
    rows, best = summarize_grid(gt, crops, output)
    write_csv(output / "B_val_margin_grid.csv", rows)
    name, horizontal, relative = next(item for item in HORIZONTAL if item[0] == best["horizontal"])
    proposal = {"status": "proposed_for_G8", "source": str(path), "conf": best["conf"],
                "horizontal": horizontal, "horizontal_unit": "box_height" if relative else "px",
                "vertical_px": best["vertical_px"], "macro_f1": best["macro_f1"], "cer": best["cer"],
                "e2_yolo_cer": baseline["cer"], "predictions": str(output / best["config"] / "B_val.jsonl")}
    with (output / "proposed_B_config.json").open("x", encoding="utf-8") as stream:
        json.dump(proposal, stream, ensure_ascii=False, indent=2)
    lines = [f"B dùng hộp YOLO đã cache ở E2: {path}",
             "Lề ngang và dọc có thể khác nhau. Hệ số h tính theo chiều cao hộp. Lề áp vào hai mép và cắt trong biên ảnh.",
             "Lề ngang | Lề dọc | conf | macro F1 | CER | EM SELLER/ADDRESS/TIMESTAMP/TOTAL_COST"]
    for row in rows:
        em = "/".join(fmt(row[f"em_{field}"]) for field in FIELDS)
        lines.append(f"{row['horizontal']} | {row['vertical_px']}px | {row['conf']:.2f} | "
                     f"{fmt(row['macro_f1'])} | {fmt(row['cer'])} | {em}")
    lines.extend([f"Đề xuất khóa B: ngang {name}, dọc {best['vertical_px']}px, conf={best['conf']:.2f}; "
                  f"macro F1={fmt(best['macro_f1'])}.",
                  f"CER hộp YOLO mới={fmt(best['cer'])}; E2 hộp YOLO={fmt(baseline['cer'])}.",
                  "Độ trễ của lưới dùng cache và chỉ đo phần đọc ảnh/crop; không dùng để báo cáo mục 8.5."])
    report(root, output, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--method", choices=("A", "B"), required=True)
    args = parser.parse_args()
    gt = load_jsonl(args.drive_root / "data/gt/gt_val.jsonl")
    (run_a if args.method == "A" else run_b)(args.drive_root, gt)


if __name__ == "__main__":
    main()
