"""Tổng hợp cấu hình từ hồ sơ Drive và mã huấn luyện tại các thẻ Git."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

from .config import DRIVE_ROOT
from .prepare_data import write_new
from .test_v21 import CODE, LOCK

NA = "chưa ghi nhận"


def source(tag, name):
    proc = subprocess.run(["git", "-c", f"safe.directory={CODE.as_posix()}", "show", f"{tag}:src/{name}.py"],
                          cwd=CODE, capture_output=True, text=True, encoding="utf8")
    return proc.stdout if not proc.returncode else ""


def find(pattern, code):
    m = re.search(pattern, code)
    return m[1] if m else None


def size(seq):
    return " × ".join(map(str, seq)) if seq else NA


def duration(rows):
    if not rows or not all(r.get("train_seconds") for r in rows):
        return NA
    return f"{sum(float(r['train_seconds']) for r in rows)/60:.1f} phút ({len(rows)} vòng)".replace(".", ",")


def run(root):
    def read(path):
        p = root/path
        return json.loads(p.read_bytes()) if p.is_file() else {}

    base = read("models/donut_base/config.json")
    decoder = base.get("decoder", {})
    tokenizer = read("models/donut_base/tokenizer_config.json")
    first = read("logs/test_lock_v1.0.json").get("C", {})
    state = read("models/donut_v2/best/state.json")
    last = json.loads(LOCK.read_bytes())
    log = root/f"logs/donut_v2_train_{first.get('run')}.jsonl"
    old = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
    old = [r for r in old if r["event"] == "epoch"]
    path = root/"results/donut_v21_val_epochs.csv"
    new = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines())) if path.exists() else []
    mc = old[0]["train_images"] if old else None
    added = read("logs/gt_moi.json").get("sizes", {}).get("train", [None])[0]
    a = source("v1.0", "donut_train")
    b = source("v2.1", "donut_v21_train")
    repeat = find(r"sorted\(new\)\*(\d+)", b)
    warmup = find(r"warmup = math.ceil\(([\d.]+)\*", b)
    defaults = [find(fr'add_argument\("--{arg}".*default=(\d+)', a) for arg in ("batch", "accum")]
    training = f"{mc} + {added} × {repeat} = {mc+added*int(repeat)} lượt/vòng" if mc and added and repeat else NA
    batch = int(defaults[0])*int(defaults[1]) if all(defaults) else NA
    def greedy(sample, beams):
        return "Tham lam (greedy)" if sample is False and beams == 1 else NA

    rows = [
        ("Dữ liệu", None, "MC-OCR train", "MC-OCR train và train mới, tiếp tục từ C v1.0"),
        ("Ảnh huấn luyện", None, mc, training),
        ("Bộ tách đơn vị (tokenizer)", tokenizer.get("tokenizer_class"), first.get("tokenizer"),
         first.get("tokenizer") if "load_checkpoint" in b else None),
        ("Cao × rộng", size(base.get("encoder", {}).get("image_size")), size(state.get("size")), size(last.get("size"))),
        ("max_length", decoder.get("max_length"), state.get("max_length"), last.get("max_length")),
        ("Tốc độ học (lr)", None, *[find(r"AdamW\(.*?lr=([^,]+)", code) for code in (a, b)]),
        ("Khởi động (warmup)", None, "Không, tốc độ cố định" if "ConstantLR" in a else None,
         f"{float(warmup):.0%}" if warmup else None),
        ("Lô hiệu dụng", None, batch, find(r"BATCH = (\d+)", b)),
        ("Vòng chọn", None, first.get("epoch"), last.get("epoch")),
        ("fp16", None, *["Có" if "dtype=torch.float16" in code else None for code in (a, b)]),
        ("Tăng cường", None, "Không" if a and "augment(" not in a else None,
         "Xoay, phối cảnh, sáng và tương phản, mờ Gaussian, nén JPEG" if "def augment(" in b else None),
        ("Giải mã", greedy(decoder.get("do_sample"), decoder.get("num_beams")),
         "Tham lam (greedy)" if "do_sample=False, num_beams=1" in a else None, last.get("decoding")),
        ("Chọn trọng số", None, "Macro F1 val MC-OCR, hòa xét CER" if "rank_score" in a else None,
         last.get("selection")),
        ("Thời gian học", None, duration(old), duration(new))]
    lines = ["# Donut trước và sau tinh chỉnh", "", "| Thuộc tính | donut-base | C v1.0 | C v2.1 |",
             "|---|---|---|---|"]
    lines.extend("| "+" | ".join(str(v) if v is not None else NA for v in row)+" |" for row in rows)
    lines += ["", "Bản gốc dùng mặc định bộ giải mã trong config.json, không phải cấu hình huấn luyện gốc. "
              "Hai bản tinh chỉnh dùng max_length làm giới hạn token mới. Thời gian là tổng train_seconds của mọi vòng đã chạy, chưa gồm chấm val và lưu.",
              "", "Nguồn gồm models/donut_base, models/donut_v2/best/state.json, logs/test_lock của hai bản, "
              "logs/gt_moi.json, nhật ký huấn luyện Donut, results/donut_v21_val_epochs.csv và mã huấn luyện tại hai thẻ Git. "
              "Lô của C v1.0 lấy theo mặc định lệnh huấn luyện trong notebook. Số ảnh mới là số khi học, trước khi loại báo cáo két tiền.", ""]
    content = "\n".join(lines)
    write_new(root/"results/cau_hinh_C.md", content.encode())
    print(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
