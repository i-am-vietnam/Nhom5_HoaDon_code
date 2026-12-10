"""Tạo đích Donut và kiểm tra token chưa biết trên train."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import traceback
from tempfile import TemporaryDirectory

from .config import DRIVE_ROOT, FIELDS
from .donut_tokenizer import MAX_UNK, MIN_EXACT, candidate_results, round_trip
from .evaluate import load_jsonl
from .prepare_data import write_new

MODEL_ID = "naver-clova-ix/donut-base"
REVISION = "f8ee532a72d4b2628114e9ece28908d2a6abee04"
TAGS = [(f"<s_{field.lower()}>", f"</s_{field.lower()}>") for field in FIELDS]
STRUCTURAL_TOKENS = [tag for pair in TAGS for tag in pair]
WEIGHT_FILE = "model.safetensors"
ASSETS = ["*.json", "*.model", "sentencepiece*", WEIGHT_FILE]


def ensure_donut_base(root):
    """Tải Donut-base thành tệp thật trên Drive và xác minh trước khi nạp."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
    from safetensors import safe_open
    from safetensors import SafetensorError

    directory = root / "models/donut_base"
    checkpoint = directory / WEIGHT_FILE
    remote = get_hf_file_metadata(hf_hub_url(MODEL_ID, WEIGHT_FILE, revision=REVISION), token=False)
    if not remote.size:
        raise RuntimeError(f"Hub không trả kích thước {MODEL_ID}@{REVISION}/{WEIGHT_FILE}.")
    for attempt in range(3):
        try:
            snapshot_download(MODEL_ID, revision=REVISION, local_dir=directory, allow_patterns=ASSETS,
                              token=False, force_download=attempt > 0)
            if checkpoint.is_symlink() or not checkpoint.is_file():
                raise OSError(f"Cần tệp thật tại {checkpoint}.")
            size = checkpoint.stat().st_size
            if size != remote.size:
                raise OSError(f"{checkpoint}: {size:,} byte trên Drive, Hub yêu cầu {remote.size:,} byte.")
            with safe_open(str(checkpoint), framework="pt", device="cpu") as tensors:
                if not tensors.keys():
                    raise OSError(f"{checkpoint} không chứa tensor.")
            print(f"Donut-base đã xác minh: {checkpoint} | {size:,} byte | revision {REVISION}", flush=True)
            return directory
        except (OSError, ValueError, SafetensorError) as error:
            if attempt == 2:
                raise RuntimeError(f"Không đọc được Donut-base tại {checkpoint} sau 2 lần tải lại: {error}") from error
            traceback.print_exc()
            print(f"Tải lại Donut-base lần {attempt + 1}/2: {checkpoint}", flush=True)


def target_sequence(fields):
    pieces = []
    for field, (start, end) in zip(FIELDS, TAGS, strict=True):
        value = fields[field]
        if value is None:
            value = ""
        if not isinstance(value, str) or any(tag in value for tag in STRUCTURAL_TOKENS):
            raise ValueError(f"Giá trị {field} không hợp lệ hoặc chứa thẻ cấu trúc Donut.")
        pieces.append(f"{start}{value}{end}")
    return "".join(pieces)


def unknown_stats(tokenizer, targets):
    if tokenizer.unk_token_id is None or not tokenizer.is_fast:
        raise ValueError("Cần tokenizer fast có <unk> và ánh xạ offset.")
    missing, words = Counter(), Counter()
    total = longest = 0
    for target in targets:
        result = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids = result["input_ids"]
        total += len(ids)
        longest = max(longest, len(ids) + 1)  # EOS được thêm lúc huấn luyện.
        for token, (start, end) in zip(ids, result["offset_mapping"], strict=True):
            if token == tokenizer.unk_token_id:
                span = target[start:end].strip()
                missing[span] += 1
                if span:
                    left, right = start, end
                    while left and target[left - 1] not in "<>" and not target[left - 1].isspace():
                        left -= 1
                    while right < len(target) and target[right] not in "<>" and not target[right].isspace():
                        right += 1
                    words[target[left:right].strip()] += 1
    if not total:
        raise ValueError("Train không có token để kiểm tra.")
    return {"tokens": total, "unk": sum(missing.values()), "rate": sum(missing.values()) / total,
            "max_length": longest, "top_30": missing.most_common(30), "top_30_words": words.most_common(30)}, words


def adapt_tokenizer(tokenizer, targets):
    from tokenizers import AddedToken

    tokenizer.add_special_tokens({"extra_special_tokens": STRUCTURAL_TOKENS}, replace_extra_special_tokens=False)
    before, words = unknown_stats(tokenizer, targets)
    # Ghép cả từ để SentencePiece không chèn khoảng trắng vào giữa từ có dấu.
    candidates = [AddedToken(word, normalized=False, single_word=True) for word in sorted(words) if word]
    added = tokenizer.add_tokens(candidates) if before["rate"] > 0.01 else 0
    after, _ = unknown_stats(tokenizer, targets)
    return {"before": before, "after": after, "added_content_tokens": added, "vocab_size": len(tokenizer)}


def parse_sequence(sequence):
    fields = {}
    parsed = False
    for field, (start, end) in zip(FIELDS, TAGS, strict=True):
        pattern = re.escape(start) + r"(.*?)" + re.escape(end)
        values = [value.strip() for value in re.findall(pattern, sequence, re.DOTALL)
                  if not any(tag in value for tag in STRUCTURAL_TOKENS)]
        parsed |= bool(values)
        fields[field] = " ".join(filter(None, values)) or None
    return fields, parsed


def load_base_model(root, tokenizer, *, directory=None):
    from transformers import VisionEncoderDecoderModel, set_seed

    from .config import SEED

    set_seed(SEED)
    model = VisionEncoderDecoderModel.from_pretrained(directory or ensure_donut_base(root), use_safetensors=True,
                                                       local_files_only=True)
    if model.decoder.get_input_embeddings().num_embeddings != len(tokenizer):
        model.decoder.resize_token_embeddings(len(tokenizer))
    model.config.decoder.vocab_size = len(tokenizer)
    model.config.vocab_size = len(tokenizer)
    for config in (model.config, model.generation_config):
        config.decoder_start_token_id = tokenizer.bos_token_id
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.forced_bos_token_id = None
    model.generation_config.forced_eos_token_id = None
    return model


def run(root):
    from transformers import DonutProcessor

    directory = root / "data/donut"
    records = {}
    for split in ("train", "val"):
        gt = load_jsonl(root / "data/gt" / f"gt_{split}.jsonl")
        if not gt or any(Path(key).name != key for key in gt):
            raise ValueError(f"GT {split} rỗng hoặc có ID không phải tên tệp.")
        records[split] = [{"image_id": key, "target": target_sequence(row["fields"])} for key, row in gt.items()]
    if set(row["image_id"] for row in records["train"]) & set(row["image_id"] for row in records["val"]):
        raise ValueError("Train và val trùng ID.")
    base = ensure_donut_base(root)
    processor = DonutProcessor.from_pretrained(base, local_files_only=True, use_fast=True)
    report = adapt_tokenizer(processor.tokenizer, [row["target"] for row in records["train"]])
    model = load_base_model(root, processor.tokenizer, directory=base)
    report["decoder_embeddings"] = model.decoder.get_input_embeddings().num_embeddings
    del model
    for split, rows in records.items():
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_new(directory / f"metadata_{split}.jsonl", data.encode("utf-8"))
    # Lưu processor; bước 5.3 tái tạo embedding mở rộng từ cùng trọng số và seed.
    with TemporaryDirectory() as temp:
        processor.save_pretrained(temp)
        for path in Path(temp).iterdir():
            if path.is_file():
                write_new(directory / "processor" / path.name, path.read_bytes())
    report["images"] = {split: len(rows) for split, rows in records.items()}
    report["base_revision"] = REVISION
    write_new(root / "logs/donut_tokenizer_train.json", (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"BAO CAO | Donut: {report['images']}. Thêm {report['added_content_tokens']} token nội dung.")
    for stage in ("before", "after"):
        stats = report[stage]
        print(f"{stage}: <unk> {stats['unk']}/{stats['tokens']} ({stats['rate']:.2%}); max_length={stats['max_length']}")
        print(f"30 đoạn gây <unk> nhiều nhất ({stage}): {stats['top_30']}")
        print(f"30 từ chứa <unk> nhiều nhất ({stage}): {stats['top_30_words']}")


def metadata_targets(path):
    return {key: row["target"] for key, row in load_jsonl(path).items()}


def run_v2(root):
    from transformers import DonutProcessor

    legacy = root / "data/donut"
    destination = root / "data/donut_v2"
    files = {split: legacy / f"metadata_{split}.jsonl" for split in ("train", "val")}
    targets = {split: metadata_targets(path) for split, path in files.items()}
    processor = DonutProcessor.from_pretrained(root / "models/donut/best", local_files_only=True, use_fast=True)
    chosen, backend, scores = candidate_results(processor.tokenizer.backend_tokenizer, targets["train"])
    with TemporaryDirectory(prefix="donut_tokenizer_v2_") as temp:
        staged = Path(temp)
        processor.save_pretrained(staged)
        backend.save(str(staged / "tokenizer.json"))
        tokenizer_config = staged / "tokenizer_config.json"
        config = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        # XLMRobertaTokenizer ghi đè pre-tokenizer/decoder khi tải. Backend chung giữ tokenizer.json.
        config.update(tokenizer_class="TokenizersBackend", add_prefix_space=False, from_slow=False)
        tokenizer_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Dùng đúng đường nạp mà train và suy luận sẽ dùng.
        reopened = DonutProcessor.from_pretrained(staged, local_files_only=True, use_fast=True)
        verified = {split: round_trip(reopened.tokenizer, values) for split, values in targets.items()}
        train = verified["train"]
        if train["exact_rate"] < MIN_EXACT or train["unk_rate"] > MAX_UNK:
            raise ValueError(f"Dừng: tokenizer đã lưu chỉ khớp {train['exact_rate']:.2%} train, "
                             f"<unk> {train['unk_rate']:.2%}.")
        for path in staged.iterdir():
            if path.is_file():
                write_new(destination / "processor" / path.name, path.read_bytes())
    for path in files.values():
        write_new(destination / path.name, path.read_bytes())
    record = {"selected": chosen, "candidate_train": scores, "reloaded": verified, "vocab_size": len(reopened.tokenizer)}
    report = root / "logs/donut_v2_tokenizer.json"
    write_new(report, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())
    print("BAO CAO | Donut v2 | Phương án train | khớp vòng | <unk> | max_length")
    for name, row in scores.items():
        print(f"{name} | {row['exact_rate']:.2%} | {row['unk_rate']:.2%} | {row['max_length']}")
    print(f"Đã chọn {chosen} bằng train. Processor nạp lại đạt {train['exact_rate']:.2%} train, "
          f"{verified['val']['exact_rate']:.2%} val. | {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--variant", choices=("legacy", "v2"), default="legacy")
    args = parser.parse_args()
    (run_v2 if args.variant == "v2" else run)(args.drive_root)


if __name__ == "__main__":
    main()
