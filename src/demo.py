"""Demo hóa đơn mới với cấu hình v1.0. Chạy python -m src.demo --help."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback
import unicodedata

import cv2
from PIL import Image, ImageDraw, ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import normalize_business, preprocess
from .config import DRIVE_ROOT, FIELDS, LABEL2ID

COLORS = dict(zip(FIELDS, ("#0065c7", "#047857", "#883dcc", "#c3420b"), strict=True))
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
COLUMNS = ("seller", "address", "date", "time", "total_cost_vnd")
SAMPLES = ("mcocr_val_145115zzaix.jpg", "mcocr_val_145115zwqxr.jpg")


def load_policy(root):
    revision = root / "revisions/g4_20261208T125634046377Z"
    path = revision / "logs/preprocess_policy.json"
    if not path.is_file():
        path = root / "logs/preprocess_policy.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    params = dict(vertical_rotation=saved["vertical_rotation"], ink_limit=saved["ink_limit_percent"],
                  margin=saved["margin_percent"])
    if saved["source_split"] != "train" or params != dict(vertical_rotation=90, ink_limit=5, margin=6):
        raise ValueError(f"Chính sách khác v1.0 tại {path}: {params}")
    return params


def repeat_suspect(sequence):
    # Chỉ so sánh trong cùng đoạn, bỏ qua khác biệt dấu câu, hoa/thường.
    for part in re.split(r"<[^>]+>", unicodedata.normalize("NFC", sequence).casefold()):
        # Giữ số tiền và ngày thành từng từ để 01/01/01 không bị coi là lặp.
        words = " ".join(re.findall(r"\w+(?:[.,/:-]\w+)*", part))
        if re.search(r"(?:^| )(\S+(?: \S+)*?)(?: \1){2}(?= |$)", words):
            return True
    return False


def load_models(root):
    import torch
    from ultralytics import YOLO
    from .donut_train import predict_fields
    from .donut_v2_val import CHECKPOINT, check_best
    from .method_b_yolo_vietocr import infer, make_reader
    from .method_c_donut import load_checkpoint
    from .official_val import B_CONF, B_IMGSZ, B_MARGIN_X, B_MARGIN_Y

    check_best(root, 8)  # Kiểm tra cả hai thành phần Metaspace của tokenizer v2.
    model, processor, size, length = load_checkpoint(root / CHECKPOINT)
    model.eval().to("cuda")
    detector = YOLO(str(root / "models/yolo/best.pt"))
    if detector.names != {i: label for label, i in LABEL2ID.items()}:
        raise ValueError("Thứ tự lớp YOLO khác v1.0")
    reader = make_reader(root / "cache/torch")

    @torch.inference_mode()
    def predict(method, path, generation):
        torch.cuda.synchronize()
        start = perf_counter()
        if method == "C":
            fields, parsed = predict_fields(torch, model, processor, path.parent, path.name, size, length,
                                            observe=generation.update)
            boxes = []
            error = None if parsed else "parse_fail"
        else:
            fields, boxes = infer(path, detector, reader, B_CONF, B_MARGIN_X, B_IMGSZ,
                                  vertical_margin=B_MARGIN_Y)
            error = None
        torch.cuda.synchronize()
        return fields, boxes, error, round((perf_counter() - start) * 1000, 2)

    return predict


def prepare(path, folder, policy):
    image, meta = preprocess.preprocess(preprocess.read_image(path), **policy)
    # Giống lượt đã khóa, chỉ mã hóa lại nếu ảnh thay đổi.
    if not meta["rotation"] and meta["status"] != "warped":
        return path
    target = folder / ("image" + path.suffix.lower())
    ok, encoded = cv2.imencode(target.suffix, image)
    if not ok:
        raise ValueError(f"Không mã hóa được {path.name}")
    target.write_bytes(encoded.tobytes())
    return target


def process(path, predict, policy):
    rows = {}
    with TemporaryDirectory() as tmp:
        try:
            source = prepare(path, Path(tmp), policy)
            photo = Image.fromarray(cv2.cvtColor(preprocess.read_image(source), cv2.COLOR_BGR2RGB))
        except Exception as exc:
            traceback.print_exc()
            photo = None
            failure = f"preprocess: {exc}"
        for method in ("C", "B"):
            generation = {}
            if photo is None:
                fields, boxes, error, ms = dict.fromkeys(FIELDS), [], failure, None
            else:
                try:
                    fields, boxes, error, ms = predict(method, source, generation)
                except Exception as exc:
                    traceback.print_exc()
                    fields, boxes, error, ms = dict.fromkeys(FIELDS), [], str(exc) or type(exc).__name__, None
            row = normalize_business.normalize({"image_id": path.name, "fields": fields})
            row.update(method=method, boxes=boxes, latency_ms=ms, error=error)
            if error:
                row["flags"].append("parse_fail" if error == "parse_fail" else "error")
            if method == "C" and repeat_suspect(generation.get("raw_sequence", "")):
                row["flags"].append("repeat_suspect")
            rows[method] = row
    return render(photo, rows), rows


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        if sys.platform == "win32":
            return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
        from matplotlib import get_data_path
        return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def wrap(value, face, width):
    lines = [""]
    for word in str(value if value is not None else "—").split():
        if lines[-1] and face.getlength(lines[-1] + " " + word) > width:
            lines.append("")
        while face.getlength(word) > width:
            end = min(len(word), 40)
            while face.getlength(word[:end]) > width:
                end -= 1
            lines[-1] = word[:end]
            lines.append("")
            word = word[end:]
        lines[-1] = (lines[-1] + " " + word).strip()
    return "\n".join(lines)


def render(photo, rows):
    body, title, small = font(23), font(26, True), font(16, True)
    ink = "#132c46"
    if photo is None:
        photo = Image.new("RGB", (640, 800), "#dde4eb")
        ImageDraw.Draw(photo).text((40, 380), "Lỗi tiền xử lý ảnh", font=title, fill=ink)
    scale = min(680 / photo.width, 1080 / photo.height)
    photo = photo.resize((max(1, round(photo.width * scale)), max(1, round(photo.height * scale))),
                         Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(photo)
    for box in rows["B"]["boxes"]:
        x, y, right, bottom = [round(v * scale) for v in box["bbox"]]
        color = COLORS[box["label"]]
        pen.rectangle((x, y, right, bottom), outline=color, width=3)
        label = f'{box["label"]} {box["conf"]:.2f}'
        width = round(small.getlength(label)) + 12
        x, y = max(0, min(x, photo.width - width)), max(0, y - 24)
        pen.rectangle((x, y, x + width, y + 23), fill=color)
        pen.text((x + 6, y + 1), label, font=small, fill="white")

    # Đo theo phông chữ để cả chuỗi lặp dài vẫn nằm trong bảng.
    table = []
    for field, color in [*COLORS.items(), ("Cảnh báo", ink)]:
        values = [row["raw"][field] if field in COLORS else ", ".join(row["flags"]) or "—"
                  for row in rows.values()]
        cells = [wrap(v, body, 378) for v in values]
        table.append((field, color, cells, 58 + 34 * max(s.count("\n") + 1 for s in cells)))
    height = max(photo.height + 48, 130 + sum(t[3] for t in table))
    canvas = Image.new("RGB", (1560, height), "#edf2f7")
    canvas.paste(photo, ((720 - photo.width) // 2, 24))
    pen = ImageDraw.Draw(canvas)
    pen.rounded_rectangle((720, 24, 1536, 102), radius=14, fill=ink)
    for x, name in zip((738, 1146), ("C   Donut v2", "B   YOLO + VietOCR")):
        pen.text((x, 46), name, font=title, fill="white")
    y = 110
    for field, color, cells, h in table:
        pen.rectangle((720, y, 1536, y + h - 6), fill="white")
        pen.rectangle((720, y, 726, y + h - 6), fill=color)
        pen.text((738, y + 10), field, font=small, fill=color)
        pen.line((1128, y + 34, 1128, y + h - 14), fill="#c6d1dc")
        for x, value in zip((738, 1146), cells):
            pen.multiline_text((x, y + 38), value, font=body, fill=ink, spacing=5)
        y += h
    return canvas


def run(root, paths):
    policy = load_policy(root)
    predict = load_models(root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "demo/output" / stamp
    out.mkdir(parents=True, exist_ok=False)
    records = {"C": [], "B": []}
    table = []
    failures = 0
    for index, path in enumerate(paths, 1):
        panel, rows = process(path, predict, policy)
        with (out / f"{index:04d}_{path.stem[:80]}.png").open("xb") as stream:
            panel.save(stream, format="PNG")
        for method, row in rows.items():
            records[method].append(row)
            table.append({"ảnh": path.name, "phương pháp": method, **{k: row[k] for k in COLUMNS},
                          "flags": ", ".join(row["flags"]), "thời gian ms": row["latency_ms"]})
            failures += bool(row["error"])
            print(path.name, method, row["flags"], row["error"] or "", flush=True)
    for method, data in records.items():
        with (out / f"demo_{method}.json").open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
    with (out / "demo.csv").open("xb") as stream:
        stream.write(normalize_business.csv_content(table))
    report = f"BAO CAO 9.2 | {len(paths)} ảnh | {len(table)} lượt | {failures} lỗi | {out}"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"demo_{stamp}.txt").open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")
    print(report)
    print(f"DEMO_OUTPUT={out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="Thư mục ảnh mới, mặc định DRIVE/demo/input")
    group.add_argument("--sample", action="store_true", help="Chạy hai ảnh val_images không nhãn")
    args = parser.parse_args()
    root = Path(DRIVE_ROOT)
    if args.sample:
        folder = root / "data/raw/val_images/val_images"
        paths = [folder / name for name in SAMPLES]
        for path in paths:
            if not path.is_file():
                parser.error(f"Thiếu ảnh mẫu {path}")
    else:
        folder = args.input or root / "demo/input"
        if not args.input:
            folder.mkdir(parents=True, exist_ok=True)
        if not folder.is_dir():
            parser.error(f"Không thấy thư mục {folder}")
        if folder.resolve().is_relative_to((root / "data").resolve()):
            parser.error("Chỉ dùng ảnh mới ngoài data/ hoặc --sample cho hai ảnh không nhãn.")
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS
                       and not p.is_symlink() and p.is_file())
        if not paths:
            parser.error(f"Hãy đặt ảnh vào {folder}")
    run(root, paths)


if __name__ == "__main__":
    main()
