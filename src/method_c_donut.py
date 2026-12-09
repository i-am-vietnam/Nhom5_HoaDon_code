"""Suy luận Donut trên val với checkpoint đã huấn luyện hoặc Donut-base kiểm tra."""

import argparse
import json
from pathlib import Path

from .config import DRIVE_ROOT
from .donut_checkpoint import readable_weights
from .donut_prepare import ensure_donut_base, load_base_model
from .donut_train import IMAGE_SIZES, score_val, write_val
from .evaluate import load_jsonl
from .prepare_data import write_new


def load_checkpoint(checkpoint):
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    readable_weights(checkpoint)
    state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
    processor = DonutProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint, use_safetensors=True, local_files_only=True)
    return model, processor, tuple(state["size"]), state["max_length"]


def run(root, checkpoint, output):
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
    scores, predictions = score_val(torch, model.to("cuda"), processor, root / "data/images_pre", gt, size, max_length)
    directory = write_val(root, scores, predictions)
    if output is not None:
        write_new(output, (directory / "C_val.jsonl").read_bytes())
    print(f"BAO CAO | Donut val: {scores['summary']} | {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--base", action="store_true", help="Kiểm tra Donut-base chưa tinh chỉnh.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.drive_root
    run(root, None if args.base else args.checkpoint or root / "models/donut/best",
        args.output or (None if args.base else root / "preds/C_val.jsonl"))


if __name__ == "__main__":
    main()
