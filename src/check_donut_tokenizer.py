"""Chẩn đoán khoảng trắng Donut trên train/val, không dùng mô hình hay tập test."""

import argparse
import json
from pathlib import Path
import re

from .config import DRIVE_ROOT
from .donut_prepare import metadata_targets
from .donut_tokenizer import candidate_results, round_trip
from .evaluate import evaluate, load_jsonl, make_run_dir, write_csv
from .prepare_data import write_new
from .review_gt import official_abc


def no_spaces(records):
    return {key: {**row, "fields": {field: re.sub(r"\s+", "", value) if value is not None else None
                                   for field, value in row["fields"].items()}} for key, row in records.items()}


def report(root):
    from transformers import DonutProcessor

    checkpoint = root / "models/donut/best"
    tokenizer = DonutProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=True).tokenizer
    targets = {split: metadata_targets(root / "data/donut" / f"metadata_{split}.jsonl") for split in ("train", "val")}
    checks = {split: round_trip(tokenizer, values, diagnose=True) for split, values in targets.items()}
    case_i = any(result["encode_collisions"] for result in checks.values())
    if case_i:
        verdict = "(i) Encode đã làm mất khoảng trắng. Hai đích khác nhau có cùng token ID."
    else:
        verdict = "Chưa có bằng chứng encode mất khoảng trắng. Không đủ cơ sở tự động kết luận chỉ lỗi decode."
    chosen, _, candidates = candidate_results(tokenizer.backend_tokenizer, targets["train"]) if case_i else (None, None, {})
    gt = load_jsonl(root / "data/gt/gt_val.jsonl")
    stripped_gt = no_spaces(gt)
    comparison = []
    for method, pred in official_abc(root, legacy_c=True).items():
        main = evaluate(gt, pred)["summary"]
        diagnostic = evaluate(stripped_gt, no_spaces(pred))["summary"]
        comparison.append({"method": method, "cer_chinh": main["cer"], "em_chinh": main["exact_match"],
                           "cer_khong_khoang_trang": diagnostic["cer"], "em_khong_khoang_trang": diagnostic["exact_match"]})
    output = make_run_dir(root / "results/runs", "C_tokenizer_check")
    write_csv(output / "val_bo_khoang_trang.csv", comparison, exclusive=True)
    if candidates:
        write_csv(output / "tokenizer_v2_candidates.csv", [
            {"strategy": name, **{key: row[key] for key in ("exact", "sequences", "exact_rate", "cer", "unk", "unk_rate",
                                                           "max_length")}} for name, row in candidates.items()
        ], exclusive=True)
    write_new(output / "round_trip.json", (json.dumps({"checks": checks, "conclusion": verdict, "selected": chosen},
                                                       ensure_ascii=False, indent=2) + "\n").encode())
    short = ["=== BAO CAO ===", verdict]
    for split, row in checks.items():
        short.append(f"{split} | khớp {row['exact']}/{row['sequences']} ({row['exact_rate']:.2%}) | CER {row['cer']:.4f} "
                     f"| mất {row['lost_spaces']} dấu cách | {row['encode_collisions']} chuỗi có đối chứng trùng ID")
    for row in comparison:
        short.append(f"{row['method']} | CER/EM chính {row['cer_chinh']:.4f}/{row['em_chinh']:.4f}"
                     f" | CER/EM bỏ khoảng trắng {row['cer_khong_khoang_trang']:.4f}/{row['em_khong_khoang_trang']:.4f}")
    for name, row in candidates.items():
        short.append(f"{name} | khớp {row['exact_rate']:.2%} | <unk> {row['unk_rate']:.2%} | max_length={row['max_length']}")
    short.extend([f"Chọn từ train: {chosen or 'chưa chọn'}.", f"Chi tiết: {output}",
                  "CẦN XÁC NHẬN – G8. CER/EM bỏ khoảng trắng chỉ dùng chẩn đoán."])
    detail = [*short]
    for split, row in checks.items():
        detail.extend(("", f"Ví dụ lệch {split}"))
        detail.extend(f"- {example['image_id']} | đích={example['target']!r} | giải mã={example['decoded']!r}"
                      for example in row["examples"])
    traces = [trace for row in checks.values() for trace in row["traces"]][:3]
    for trace in traces:
        detail.extend(("", f"Token {trace['image_id']} | xóa khoảng trắng tại {trace['removed_space_at']}",
                       f"Đích gốc: {trace['target']!r}", f"Đích đã xóa: {trace['without_space']!r}",
                       f"Cùng token: {trace['tokens']!r}", f"Cùng ID: {trace['ids']!r}"))
    body = ("\n".join(detail) + "\n").encode()
    write_new(output / "bao_cao.md", body)
    write_new(root / "logs" / f"{output.name}.md", body)
    print("\n".join(short), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    report(parser.parse_args().drive_root)


if __name__ == "__main__":
    main()
