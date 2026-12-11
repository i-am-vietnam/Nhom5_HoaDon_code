"""Suy luận Donut trên val với checkpoint đã huấn luyện hoặc Donut-base kiểm tra."""

import argparse
import json
from pathlib import Path

from .config import DRIVE_ROOT
from .donut_checkpoint import readable_weights
from .donut_prepare import ensure_donut_base, load_base_model
from .donut_train import IMAGE_SIZES, read_best_score, score_val, write_val
from .evaluate import load_jsonl
from .prepare_data import write_new


def load_checkpoint(checkpoint):
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    readable_weights(checkpoint)
    state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
    processor = DonutProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint, use_safetensors=True, local_files_only=True)
    return model, processor, tuple(state["size"]), state["max_length"]


def run(root, checkpoint, output, *, generations=None, variant="legacy"):
    import torch
    from transformers import DonutProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Suy luận Donut theo mục 8.5 cần GPU CUDA.")
    if checkpoint is None:
        directory = ensure_donut_base(root)
        processor = DonutProcessor.from_pretrained(directory, local_files_only=True)
        model = load_base_model(root, processor.tokenizer, directory=directory)
        size = IMAGE_SIZES[0]
        max_length = min(256, model.decoder.config.max_position_embeddings)
        print("Chế độ kiểm tra Donut-base chưa tinh chỉnh.", flush=True)
    else:
        model, processor, size, max_length = load_checkpoint(checkpoint)
    gt = load_jsonl(root / "data/gt/gt_val.jsonl")
    scores, predictions = score_val(torch, model.to("cuda"), processor, root / "data/images_pre", gt, size, max_length,
                                    generations=generations)
    directory = write_val(root, scores, predictions, variant=variant)
    if output is not None:
        write_new(output, (directory / "C_val.jsonl").read_bytes())
    print(f"BAO CAO | Donut val: {scores['summary']} | {directory}")
    return directory


def run_g8(root, *, confirm_g3_ab=False):
    from .donut_val_report import report
    from .official_val import digest, prediction_path

    receipt = root / "logs/C_val_g8.json"
    if not receipt.is_file():
        checkpoint = root / "models/donut/best"
        best = read_best_score(checkpoint)
        if best is None or best.get("epoch") != 12:
            raise ValueError(f"G8 cần checkpoint Donut đã chọn ở epoch 12 tại {checkpoint}.")
        print(f"Donut best epoch 12 | macro F1={best['macro_f1']:.4f} | CER={best['cer']:.4f}", flush=True)
        generations = {}
        directory = run(root, checkpoint, None, generations=generations)
        raw_path = directory / "C_val_generations.jsonl"
        lines = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in generations.values())
        write_new(raw_path, lines.encode())
        record = {"run": str(directory.relative_to(root)), "checkpoint_epoch": 12,
                  "pred_sha256": digest((directory / "C_val.jsonl").read_bytes()), "raw_sha256": digest(raw_path.read_bytes())}
        write_new(receipt, (json.dumps(record, indent=2) + "\n").encode())
    record = json.loads(receipt.read_text(encoding="utf-8"))
    directory = root / record["run"]
    raw_path = directory / "C_val_generations.jsonl"
    content = (directory / "C_val.jsonl").read_bytes()
    if (record["checkpoint_epoch"] != 12 or digest(content) != record["pred_sha256"]
            or digest(raw_path.read_bytes()) != record["raw_sha256"]):
        raise ValueError(f"Dự đoán hoặc chuỗi sinh đã thay đổi ở {directory}.")
    try:
        write_new(prediction_path(root, "C"), content)
    except FileExistsError as error:
        raise FileExistsError(f"{error}. Bản mới và chuỗi sinh ở {directory}.") from None
    report(root, raw_path, confirm_g3_ab=confirm_g3_ab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--base", action="store_true", help="Kiểm tra Donut-base chưa tinh chỉnh.")
    mode.add_argument("--g8", action="store_true", help="Chạy val chính thức từ best epoch 12 và xuất báo cáo G8.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--confirm-g3-ab", action="store_true",
                        help="Chỉ bật sau G3 để sao lưu và thay bản dự đoán val cũ của A/B.")
    args = parser.parse_args()
    root = args.drive_root
    if args.confirm_g3_ab and not args.g8:
        parser.error("--confirm-g3-ab chỉ dùng cùng --g8.")
    if args.g8:
        if args.output:
            parser.error("--g8 sử dụng đường dẫn preds/C_val.jsonl.")
        run_g8(root, confirm_g3_ab=args.confirm_g3_ab)
        return
    run(root, None if args.base else args.checkpoint or root / "models/donut/best",
        args.output or (None if args.base else root / "preds/C_val.jsonl"))


if __name__ == "__main__":
    main()
