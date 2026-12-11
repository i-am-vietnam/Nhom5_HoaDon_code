"""Chạy val của Donut v2, đối chiếu nhãn v0/v1 và dừng tại G8."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import unicodedata

from .config import DRIVE_ROOT, FIELDS
from .donut_checkpoint import WRITE_MARKER
from .donut_prepare import parse_sequence
from .donut_val_report import EXAMPLE_COLUMNS, analysis_rows, fmt, metrics_row, official_ab, save_examples
from .evaluate import evaluate, load_jsonl, make_run_dir, paired_images, validate_method, write_csv
from .method_c_donut import run as infer_val
from .official_val import digest, prediction_path, replace_with_backup
from .prepare_data import write_new

CHECKPOINT = Path("models/donut_v2/best")
TRAIN_RUN = "train_20261211T011644651847Z"
RECEIPT = Path("logs/C_v2_val_g8.json")


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_best(root, epoch):
    checkpoint = root / CHECKPOINT
    if (checkpoint / WRITE_MARKER).exists():
        raise ValueError(f"Checkpoint đang ghi dở: {checkpoint}")
    state_path = checkpoint / "state.json"
    content = state_path.read_bytes()
    state = json.loads(content)
    if (state.get("run"), state.get("epoch"), state.get("variant")) != (TRAIN_RUN, epoch, "v2"):
        raise ValueError(f"Best thực tế {state.get('run')} epoch {state.get('epoch')} ({state.get('variant')}). "
                         f"Cần leader xác nhận checkpoint {TRAIN_RUN} epoch {epoch}.")
    tokenizer = read_record(checkpoint / "tokenizer.json")
    for key in ("pre_tokenizer", "decoder"):
        settings = tokenizer.get(key) or {}
        if settings.get("type") != "Metaspace" or settings.get("prepend_scheme") != "never":
            raise ValueError(f"Tokenizer checkpoint không đúng metaspace_never ở {key}.")
    return state, digest(content), digest((checkpoint / "tokenizer.json").read_bytes())


def published_v2(root):
    record = read_record(root / RECEIPT)
    state, state_sha, tokenizer_sha = check_best(root, record["checkpoint_epoch"])
    if (record["checkpoint_run"], record["state_sha256"], record["tokenizer_sha256"]) != (
        state["run"], state_sha, tokenizer_sha
    ) or digest(prediction_path(root, "C").read_bytes()) != record["pred_sha256"]:
        raise ValueError("Checkpoint hoặc C_val.jsonl khác bản v2 đã chấm và công bố ở G3.")
    return record


def publish_c(root, directory, original, content, *, confirmed):
    target = prediction_path(root, "C")
    current = target.read_bytes() if target.exists() else None
    if current == content:
        return True
    if not confirmed:
        return False
    if current is None:
        write_new(target, content)
    else:
        if current != original:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3: {target} không khớp bản C cũ đã xác minh.")
        replace_with_backup(target, content, original, directory / "backup_before_g3" / target.name)
    return True


def char_boundaries(value):
    chars, spaces = [], set()
    for char in unicodedata.normalize("NFC", value or "").casefold():
        if char.isspace():
            spaces.add(len(chars))
        else:
            chars.append(char)
    return "".join(chars), spaces


def joined_words(expected, actual):
    gold, boundaries = char_boundaries(expected)
    pred, pred_boundaries = char_boundaries(actual)
    for left, right, size in SequenceMatcher(None, gold, pred, autojunk=False).get_matching_blocks():
        for pos in boundaries:
            if (left < pos < left + size and gold[pos - 1].isalnum() and gold[pos].isalnum()
                    and right + pos - left not in pred_boundaries):
                return True
    return False


def compare(root, directory, raw_path, predictions, old, *, published):
    version = read_record(root / "logs/gt_version.json")
    val_v1 = root / "data/gt/gt_val_v1.jsonl"
    if version["version"] != "gt_v1" or digest(val_v1.read_bytes()) != version["sha256"]["val"]:
        raise ValueError("Nhãn val v1 khác biên bản G3.")
    val_v0 = root / "data/gt/gt_val.jsonl"
    expected_v0 = version.get("gt_v0_sha256", {}).get("val")
    if expected_v0 and digest(val_v0.read_bytes()) != expected_v0:
        raise ValueError("Nhãn val v0 khác biên bản G3.")
    ab = {method: load_jsonl(path) for method, path in official_ab(root).items()}
    for method, records in {**ab, "C": predictions}.items():
        validate_method(records, method)
    validate_method(old, "C")
    generations = load_jsonl(raw_path)
    list(paired_images(predictions, generations))
    raw_fields = {key: parse_sequence(row["raw_sequence"] or "")[0] for key, row in generations.items()}
    output = make_run_dir(directory, "G8")
    table = []
    parse_fail = sum(row["error"] == "parse_fail" for row in predictions.values())
    hit_limit = sum(row["hit_token_limit"] is True for row in generations.values())
    lines = ["=== BAO CAO ===", f"C v2 | parse_fail={parse_fail} | hit_token_limit={hit_limit}",
             "C v2 đã công bố." if published else "CẦN XÁC NHẬN – G3: C v2 đang lưu riêng theo lượt."]
    for name, path in (("gt_v0", val_v0), ("gt_v1", val_v1)):
        gt = load_jsonl(path)
        scores = evaluate(gt, predictions)
        for method, pred in {**ab, "C": predictions, "C cũ": old}.items():
            result = scores if method == "C" else evaluate(gt, pred)
            table.append({"gt_version": name, **metrics_row(method, result), "em": result["summary"]["exact_match"]})
        examples, classified = analysis_rows(root, gt, predictions, generations, scores["detail"])
        save_examples(output / f"{name}_vi_du_sai.csv", EXAMPLE_COLUMNS, examples)
        save_examples(output / f"{name}_phan_loai.csv",
                      (*EXAMPLE_COLUMNS, "loai_loi", "ly_do", "xac_minh_ao_giac", "ocr_text", "image_path"), classified)
        counts = Counter((row["field"], row["loai_loi"]) for row in classified)
        save_examples(output / f"{name}_dem_loi.csv", ("field", "loai_loi", "count"),
                      [{"field": field, "loai_loi": kind, "count": count} for (field, kind), count in sorted(counts.items())])
        joined = [{"image_id": key, "field": field, "gt": gt[key]["fields"][field], "raw": raw_fields[key][field]}
                  for key in gt for field in FIELDS if joined_words(gt[key]["fields"][field], raw_fields[key][field])]
        save_examples(output / f"{name}_dinh_tu.csv", ("image_id", "field", "gt", "raw"), joined)
        summary = scores["summary"]
        lines.append(f"{name} | macro F1 C v2={fmt(summary['macro_f1'])} | CER={fmt(summary['cer'])} "
                     f"| dính từ={len({row['image_id'] for row in joined})}/{len(gt)} chuỗi sinh")
    write_csv(output / "val_so_sanh_ABC_v0_v1.csv", table, exclusive=True)
    lines.extend([f"Bảng, ví dụ sai và phân loại: {output}", "CẦN XÁC NHẬN – G8: gửi leader kết quả val."])
    details = [*lines, "", "Đếm dính từ khi hai ký tự chữ/số liền kề cùng khớp GT mà mất khoảng trắng giữa chúng.",
               "Phép đếm bảo thủ chỉ dùng phần trường trích được từ chuỗi sinh, mỗi ảnh tính một lần.",
               "Nghi ảo giác cần đối chiếu trực tiếp trên ảnh.",
               *[f"{row['gt_version']} | {row['method']} | macro F1={fmt(row['macro_f1'])} | CER={fmt(row['cer'])}"
                 for row in table]]
    report = ("\n".join(details) + "\n").encode()
    write_new(output / "bao_cao.md", report)
    write_new(root / "logs" / f"{directory.name}_{output.name}.md", report)
    print("\n".join(lines), flush=True)


def run(root, epoch, *, confirmed):
    state, state_sha, tokenizer_sha = check_best(root, epoch)
    legacy = read_record(root / "logs/C_val_g8.json")
    old_path = root / legacy["run"] / "C_val.jsonl"
    original = old_path.read_bytes()
    if digest(original) != legacy["pred_sha256"]:
        raise ValueError("Bản C cũ khác biên bản G8.")
    receipt_path = root / RECEIPT
    if not receipt_path.exists():
        print(f"Donut v2 {state['run']} | epoch {epoch} | macro F1={state['macro_f1']:.4f} | CER={state['cer']:.4f}",
              flush=True)
        generations = {}
        directory = infer_val(root, root / CHECKPOINT, None, generations=generations, variant="v2")
        _, verified_state, verified_tokenizer = check_best(root, epoch)
        if (verified_state, verified_tokenizer) != (state_sha, tokenizer_sha):
            raise ValueError("Best đổi trong khi chạy val. Chưa ghi biên bản.")
        raw_path = directory / "C_val_generations.jsonl"
        write_new(raw_path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                    for row in generations.values()).encode())
        record = {"run": directory.relative_to(root).as_posix(), "checkpoint_run": TRAIN_RUN, "checkpoint_epoch": epoch,
                  "state_sha256": state_sha, "tokenizer_sha256": tokenizer_sha, "old_pred_sha256": digest(original),
                  "selected_val_macro_f1": state["macro_f1"], "selected_val_cer": state["cer"],
                  "pred_sha256": digest((directory / "C_val.jsonl").read_bytes()), "raw_sha256": digest(raw_path.read_bytes())}
        write_new(receipt_path, (json.dumps(record, indent=2) + "\n").encode())
    record = read_record(receipt_path)
    directory = root / record["run"]
    raw_path = directory / "C_val_generations.jsonl"
    pred_path = directory / "C_val.jsonl"
    content = pred_path.read_bytes()
    expected = (TRAIN_RUN, epoch, state_sha, tokenizer_sha, digest(original), digest(content), digest(raw_path.read_bytes()))
    recorded = tuple(record[key] for key in ("checkpoint_run", "checkpoint_epoch", "state_sha256", "tokenizer_sha256",
                                             "old_pred_sha256", "pred_sha256", "raw_sha256"))
    if expected != recorded:
        raise ValueError(f"Biên bản {receipt_path} khác checkpoint hoặc dữ liệu hiện tại. Cần leader xác nhận.")
    published = publish_c(root, directory, original, content, confirmed=confirmed)
    compare(root, directory, raw_path, load_jsonl(pred_path), load_jsonl(old_path), published=published)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--best-epoch", type=int, default=8)
    parser.add_argument("--confirm-g3-c", action="store_true")
    args = parser.parse_args()
    run(args.drive_root, args.best_epoch, confirmed=args.confirm_g3_c)


if __name__ == "__main__":
    main()
