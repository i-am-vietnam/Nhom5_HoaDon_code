"""Demo ảnh mới và xem lại dự đoán đã lưu, không suy luận lại trên test."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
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

from . import evaluate, normalize_business, preprocess
from .config import DRIVE_ROOT, FIELDS, LABEL2ID
from .normalize_v25 import normalize_v25, r3_v25
from .v22_rules import combine

METHODS = ("A", "B", "C")
VIEWS = {"legacy": METHODS, "C21": ("C21",), "v2.2": ("v2.2",),
         "v2.5": ("A", "B", "C25", "v2.5"), "final": (*METHODS, "C25", "v2.5"),
         "all": (*METHODS, "C21", "v2.2", "C25", "v2.5")}
TITLES = {"A": "A   PP-OCR", "B": "B   YOLO + VietOCR", "C": "C   Donut v1.0",
          "C21": "C v2.1", "v2.2": "v2.2 (kết hợp + cờ)",
          "C25": "Donut cải tiến v2.5", "v2.5": "Nhóm đề xuất"}
DONUT = ("C", "C21", "C25")
FUSED = ("v2.2", "v2.5")
VALUES = ("date", "total_cost_vnd")
FLAG_TEXT = {"tien_qua_nho": "tiền quá nhỏ", "tien_lech": "tiền lệch giữa các phương pháp",
             "ngay_khong_hop_le": "ngày không hợp lệ", "ngay_tuong_lai": "ngày ở tương lai",
             "ngay_lech": "ngày lệch giữa các phương pháp", "thieu_ngay": "thiếu ngày", "thieu_tien": "thiếu tiền",
             "date_ambiguous": "chưa chắc ngày", "amount_uncertain": "chưa chắc số tiền",
             "repeat_suspect": "nghi lặp từ", "parse_fail": "không tách được trường", "error": "lỗi xử lý"}
LOCK_DIR = Path(__file__).resolve().parents[1]/"logs"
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


def load_lock(root):
    lock = json.loads((root / "logs/test_v1.0_started.json").read_text(encoding="utf-8"))
    if lock["tag"] != "v1.0" or lock["gt_path"] != "data/gt/gt_test_v1.jsonl":
        raise ValueError("Cần biên bản v1.0 với nhãn gt_v1.")
    return lock


def checked(root, lock, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Đường dẫn không hợp lệ: {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != lock["sha256"][name]:
            raise ValueError(f"SHA-256 khác bản khóa: {name}")
    return path


def load_a(root, lock):
    from .method_a_ppocr import make_engine, recognize
    from .rules_a import assign_fields

    if lock["a_rule_round"] != 2 or lock["devices"]["A"] != "CPU (ONNX Runtime)":
        raise ValueError("Cần luật A vòng 2 và ONNX Runtime CPU.")
    for package in ("rapidocr", "onnxruntime"):
        if version(package) != lock["versions"][package]:
            raise ValueError(f"Cần {package}=={lock['versions'][package]}")
    profile = json.loads(checked(root, lock, lock["a_profile"]).read_text(encoding="utf-8"))
    for name in ("ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx"):
        checked(root, lock, "cache/rapidocr/" + name)
    engine = make_engine(root / "cache/rapidocr")

    def predict_a(path):
        image_size, lines = recognize(engine, path)
        return assign_fields(lines, image_size, profile=profile)

    return predict_a


def load_b(root, lock):
    import torch
    from ultralytics import YOLO
    from .method_b_yolo_vietocr import infer, make_reader
    from .official_val import B_CONF, B_IMGSZ, B_MARGIN_X, B_MARGIN_Y

    if lock["B"] != dict(conf=B_CONF, margin_x=B_MARGIN_X, margin_y=B_MARGIN_Y, imgsz=B_IMGSZ):
        raise ValueError("Tham số B khác v1.0.")
    for name in lock["sha256"]:
        if name.startswith("cache/torch/"):
            checked(root, lock, name)
    detector = YOLO(str(checked(root, lock, "models/yolo/best.pt")))
    if detector.names != {i: label for label, i in LABEL2ID.items()}:
        raise ValueError("Thứ tự lớp YOLO khác v1.0")
    reader = make_reader(root / "cache/torch")

    @torch.inference_mode()
    def predict_b(path):
        return infer(path, detector, reader, B_CONF, B_MARGIN_X, B_IMGSZ, vertical_margin=B_MARGIN_Y)

    return predict_b


def load_c(root, lock):
    import torch
    from .donut_train import predict_fields
    from .donut_v2_val import CHECKPOINT, check_best
    from .method_c_donut import load_checkpoint

    check_best(root, 8)  # Kiểm tra cả hai thành phần Metaspace của tokenizer v2.
    for name in lock["sha256"]:
        if name.startswith("models/donut_v2/best/"):
            checked(root, lock, name)
    model, processor, size, length = load_checkpoint(root / CHECKPOINT)
    model.eval().to("cuda")

    def predict_c(path, generation):
        return predict_fields(torch, model, processor, path.parent, path.name, size, length,
                              observe=generation.update)

    return predict_c


def load_c21(root, _lock):
    import torch
    from .donut_train import predict_fields
    from .method_c_donut import load_checkpoint

    lock = json.loads((LOCK_DIR/"test_lock_v2.1.json").read_bytes())
    for name in lock["sha256"]:
        if name.startswith(lock["checkpoint"]+"/"):
            checked(root, lock, name)
    model, processor, size, length = load_checkpoint(root/lock["checkpoint"])
    model.eval().to("cuda")

    def predict(path, generation):
        return predict_fields(torch, model, processor, path.parent, path.name, size, length,
                              observe=generation.update)
    return predict


def load_c25(root, _lock):
    import torch
    from .donut_train import predict_fields
    from .method_c_donut import load_checkpoint

    lock = json.loads((LOCK_DIR/"test_lock_v2.5.json").read_bytes())
    folder = root/lock["checkpoint"]
    for name, expected in lock["sha256"].items():
        if name == "training.pt":
            continue  # Trạng thái huấn luyện 1,6 GB, không dùng khi suy luận.
        with (folder/name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 khác bản khóa v2.5: {name}")
    model, processor, size, length = load_checkpoint(folder)
    if list(size) != lock["size"] or length != lock["max_length"]:
        raise ValueError("Cấu hình suy luận khác bản khóa v2.5.")
    model.eval().to("cuda")

    def predict(path, generation):
        return predict_fields(torch, model, processor, path.parent, path.name, size, length,
                              observe=generation.update)
    return predict


def required(view):
    requested = set(VIEWS[view])
    if "v2.2" in requested:
        requested.update(("A", "B", "C21"))
    if "v2.5" in requested:
        requested.update(("A", "B", "C25"))
    return [m for m in (*METHODS, "C21", "C25") if m in requested]


def load_models(root, view="legacy"):
    lock = load_lock(root)
    models, errors = {}, {}
    for method in required(view):
        loader = {"A": load_a, "B": load_b, "C": load_c, "C21": load_c21, "C25": load_c25}[method]
        try:
            models[method] = loader(root, lock)
        except Exception as exc:
            # Giữ kết quả các phương pháp khác, không thay mô hình khi thiếu trọng số.
            traceback.print_exc()
            errors[method] = f"Không nạp được {method}: {type(exc).__name__}: {exc}"
    if not models:
        raise RuntimeError("\n".join(errors.values()))

    def predict(method, path, generation):
        if method in errors:
            return dict.fromkeys(FIELDS), [], errors[method], None
        if method != "A":
            import torch
            torch.cuda.synchronize()
        start = perf_counter()
        error = None
        if method in DONUT:
            fields, parsed = models[method](path, generation)
            boxes = []
            if not parsed:
                fields, error = dict.fromkeys(FIELDS), "parse_fail"
        else:
            fields, boxes = models[method](path)
        if method != "A":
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


def result(record, truth=None, sequence=None):
    # R1: chấm trực tiếp bản ghi thô, kể cả khi giá trị chuẩn hóa trùng nhau.
    key = record["image_id"]
    if truth is not None:
        details = evaluate.evaluate({key: truth}, {key: record})["detail"]
    row = (normalize_v25 if record["method"] == "C25" else normalize_business.normalize)(record)
    row.update({k: record[k] for k in ("method", "boxes", "latency_ms", "error")})
    if truth is not None:
        row["ground_truth"] = truth["fields"]
        row["scores"] = {d["field"]: {"cer": d["cer"], "match": d["match"]} for d in details}
    if row["error"]:
        row["flags"].append("parse_fail" if row["error"] == "parse_fail" else "error")
    if row["method"] in DONUT:
        # Lượt v1.0 chỉ lưu bốn trường, không lưu chuỗi trước khi tách thẻ.
        parts = [sequence] if sequence is not None else row["raw"].values()
        if any(repeat_suspect(text or "") for text in parts):
            row["flags"].append("repeat_suspect")
    return row


def label_file(root, view, lock):
    # Bản v2.5 được báo cáo trên nhãn hiệu chỉnh gt_v2, các bản cũ giữ gt_v1.
    if {"C25", "v2.5"} & set(VIEWS[view]):
        locked = json.loads((LOCK_DIR/"test_lock_v2.4.json").read_bytes())
        return checked(root, locked, "data/gt/gt_test_v2.jsonl"), "gt_v2"
    return checked(root, lock, lock["gt_path"]), "gt_v1"


def load_labeled(root, view="legacy"):
    lock = load_lock(root)
    ids = checked(root, lock, "data/splits/test.txt").read_text(encoding="utf-8-sig").split()
    path, labels = label_file(root, view, lock)
    gt = evaluate.load_jsonl(path)
    if list(gt) != ids or any(Path(key).name != key for key in ids):
        raise ValueError(f"Danh sách ảnh test không khớp nhãn {labels}.")
    print("Nhãn dùng để chấm:", labels, flush=True)
    predictions = {}
    for method in VIEWS[view]:
        if method in FUSED:
            if method == "v2.2":
                done = json.loads((root/"logs/test_v2.2_done.json").read_bytes())
                path = checked(root, {"sha256": done["files"]}, "exports/v22_test.json")
            else:
                if not (root/"logs/test_v2.5_done.json").is_file():
                    raise ValueError("Chưa có biên bản hoàn tất test v2.5.")
                path = root/"exports/v25_test.json"
            rows = json.loads(path.read_bytes())
            pred = {r["image_id"]: r for r in rows}
            if len(rows) != len(pred):
                raise ValueError(f"Trùng mã ảnh trong bản xuất {method}.")
            evaluate.paired_images(gt, pred)
            predictions[method] = pred
            continue
        path = root/f"preds/{method}_test.jsonl"
        if method == "C21":
            checked(root, json.loads((LOCK_DIR/"test_lock_v2.2.json").read_bytes()), "preds/C21_test.jsonl")
        if method == "C25" and not (root/"logs/test_v2.5_done.json").is_file():
            raise ValueError("Chưa có biên bản hoàn tất test v2.5.")
        pred = evaluate.load_jsonl(path)
        evaluate.validate_method(pred, method)
        evaluate.paired_images(gt, pred)
        predictions[method] = pred
    return gt, predictions


def labeled(root, key, dataset, view=None):
    gt, predictions = dataset
    if key not in gt:
        raise ValueError(f"Ảnh ngoài danh sách test: {key}")
    photo = read_photo(root / "data/images_pre" / key)
    rows = {}
    target = normalize_v25(gt[key])
    for m in (VIEWS[view] if view else predictions):
        if m in FUSED:
            saved = predictions[m][key]
            raw = dict(image_id=key, fields=saved["raw"], error=None, boxes=[], method=m, latency_ms=None)
            rows[m] = {**result(raw, gt[key]), **saved}
        else:
            rows[m] = result(predictions[m][key], gt[key])
        # Chấm theo giá trị, tách khỏi điểm chấm nguyên văn trong scores.
        rows[m]["truth_values"] = {k: target[k] for k in VALUES}
        rows[m]["value_match"] = {k: None if target[k] is None else rows[m][k] == target[k] for k in VALUES}
    return render(photo, rows), rows


def read_photo(source):
    return Image.fromarray(cv2.cvtColor(preprocess.read_image(source), cv2.COLOR_BGR2RGB))


def process(path, predict, policy, view="legacy"):
    rows = {}
    records = {}
    with TemporaryDirectory() as tmp:
        try:
            source = prepare(path, Path(tmp), policy)
            photo = read_photo(source)
        except Exception as exc:
            traceback.print_exc()
            photo = None
            failure = f"preprocess: {exc}"
        for method in required(view):
            generation = {}
            if photo is None:
                fields, boxes, error, ms = dict.fromkeys(FIELDS), [], failure, None
            else:
                try:
                    fields, boxes, error, ms = predict(method, source, generation)
                except Exception as exc:
                    traceback.print_exc()
                    fields, boxes, error, ms = dict.fromkeys(FIELDS), [], str(exc) or type(exc).__name__, None
            record = dict(image_id=path.name, method=method, fields=fields, boxes=boxes, latency_ms=ms, error=error)
            records[method] = record
            rows[method] = result(record, sequence=generation.get("raw_sequence"))
        if "v2.5" in VIEWS[view]:
            from .build_gt_moi import VN
            row = r3_v25(records["A"], records["B"], records["C25"], datetime.now(VN).date())
            errors = [f"{m}: {records[m]['error']}" for m in ("C25", "A", "B") if records[m]["error"]]
            if errors:
                row["flags"].append("error")
            rows["v2.5"] = dict(row, method="v2.5", boxes=[], error=", ".join(errors) or None, latency_ms=None)
        if "v2.2" in VIEWS[view]:
            from .build_gt_moi import VN
            locked = json.loads((LOCK_DIR/"test_lock_v2.2.json").read_bytes())
            row = combine(records, locked["rule"], datetime.now(VN).date())
            errors = [f"{m}: {records[m]['error']}" for m in locked["methods"] if records[m]["error"]]
            if errors:
                row["flags"].append("error")
            rows["v2.2"] = dict(row, method="v2.2", boxes=[], error=", ".join(errors) or None, latency_ms=None)
    rows = {m: rows[m] for m in VIEWS[view]}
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


def show_day(value):
    return "—" if value is None else datetime.fromisoformat(value).strftime("%d/%m/%Y")


def show_money(value):
    return "—" if value is None else f"{value:,}".replace(",", ".")+" đ"


def voted(row, field):
    """Ngày và tiền của bản kết hợp là giá trị được chọn, không phải chuỗi thô của Donut."""
    if row["method"] not in FUSED:
        return None
    return {"TIMESTAMP": "date", "TOTAL_COST": "total_cost_vnd"}.get(field)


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
    for box in rows.get("B", {}).get("boxes", []):
        x, y, right, bottom = [round(v * scale) for v in box["bbox"]]
        color = COLORS[box["label"]]
        pen.rectangle((x, y, right, bottom), outline=color, width=3)
        label = f'{box["label"]} {box["conf"]:.2f}'
        width = round(small.getlength(label)) + 12
        x, y = max(0, min(x, photo.width - width)), max(0, y - 24)
        pen.rectangle((x, y, x + width, y + 23), fill=color)
        pen.text((x + 6, y + 1), label, font=small, fill="white")

    truth = next(iter(rows.values())).get("ground_truth")
    labels = [TITLES[m] for m in rows]
    columns = []
    for row in rows.values():
        column = dict(row["raw"])
        for field in FIELDS:
            if key := voted(row, field):
                column[field] = (show_day if key == "date" else show_money)(row[key])
        columns.append(column)
    if truth is not None:
        labels.insert(0, "Nhãn chuẩn")
        columns.insert(0, truth)
    width = max(360 if truth is not None else 420, 1400 // len(labels))
    right = 720 + width * len(labels)
    table = []
    for field in FIELDS:
        cells = [wrap(column[field], body, width - 34) for column in columns]
        lines = max(value.count("\n") + 1 for value in cells)
        table.append((field, cells, 65 + 36 * lines + (32 if truth is not None else 0)))

    # Bảng giá trị sau chuẩn hóa, nơi thấy được tác dụng của bỏ phiếu và cờ cảnh báo.
    stops = (0, 370, 570, 680, 900, right - 720)
    lines = []
    if truth is not None:
        target = next(iter(rows.values()))["truth_values"]
        lines.append(("Nhãn chuẩn", (show_day(target["date"]), "", show_money(target["total_cost_vnd"])), "", {}))
    for method, row in rows.items():
        flags = ", ".join(FLAG_TEXT.get(f, f) for f in row["flags"])
        lines.append((TITLES[method], (show_day(row["date"]), row["time"] or "—", show_money(row["total_cost_vnd"])),
                      wrap(flags, small, stops[5] - stops[4] - 24) if flags else "", row.get("value_match", {})))
    heights = [max(46, 14 + 22 * (flags.count("\n") + 1)) for _, _, flags, _ in lines]
    height = max(photo.height + 48, 214 + sum(heights) + sum(h for _, _, h in table))
    canvas = Image.new("RGB", (right + 24, height), "#edf2f7")
    canvas.paste(photo, ((720 - photo.width) // 2, 24))
    pen = ImageDraw.Draw(canvas)
    pen.rounded_rectangle((720, 24, right, 102), radius=14, fill=ink)
    for i, label in enumerate(labels):
        pen.text((736 + i * width, 46), label, font=title, fill="white")
    y = 110
    for field, cells, h in table:
        pen.text((732, y + 3), field, font=small, fill=COLORS[field])
        for i, value in enumerate(cells):
            x = 720 + i * width
            bg = "white"
            row = list(rows.values())[i - (truth is not None)] if truth is None or i else None
            key = voted(row, field) if row else None
            if truth is not None and i:
                if key:
                    match = row["value_match"][key]
                    status = "Nhãn thiếu" if match is None else "Đúng giá trị" if match else "Sai giá trị"
                    note = status + "   ·   bỏ phiếu"
                else:
                    score = row["scores"][field]
                    match = score["match"]
                    cer = "—" if score["cer"] is None else f"{score['cer']:.4f}"
                    note = f"{'Khớp' if match else 'Sai'}   ·   CER {cer}"
                bg = "white" if match is None else "#d6f5df" if match else "#ffe0df"
            pen.rectangle((x, y + 30, x + width - 4, y + h - 7), fill=bg)
            pen.multiline_text((x + 14, y + 40), value, font=body, fill=ink, spacing=5)
            if truth is not None and i:
                pen.text((x + 14, y + h - 37), note, font=small, fill=ink)
        y += h
    pen.text((732, y + 6), "Giá trị sau chuẩn hóa", font=title, fill=ink)
    if truth is not None:
        pen.text((1100, y + 15), "Bảng trên chấm nguyên văn, riêng ngày và tiền bỏ phiếu chấm theo giá trị. "
                 "Bảng dưới chấm theo giá trị cho mọi phương pháp.", font=small, fill=ink)
    y += 48
    for text, x in zip(("Phương pháp", "Ngày", "Giờ", "Tổng tiền", "Cờ cảnh báo"), stops):
        pen.text((732 + x, y), text, font=small, fill=ink)
    y += 26
    for (name, cells, flags, match), h in zip(lines, heights, strict=True):
        checks = (None, match.get("date"), None, match.get("total_cost_vnd"), None)
        for i, check in enumerate(checks):
            bg = "white" if check is None else "#d6f5df" if check else "#ffe0df"
            pen.rectangle((720 + stops[i], y, 720 + stops[i + 1] - 4, y + h - 4), fill=bg)
        for text, x in zip((name, *cells), stops):
            pen.text((732 + x, y + 7), text, font=body, fill=ink)
        pen.multiline_text((732 + stops[4], y + 11), flags, font=small, fill="#a43413", spacing=4)
        y += h
    return canvas


def run(root, paths, mode="new", view="legacy"):
    if mode == "labeled":
        dataset = load_labeled(root, view)
        invalid = [key for key in paths if key not in dataset[0]]
        if invalid:
            raise ValueError(f"Ảnh ngoài danh sách test: {invalid}")
    else:
        policy = load_policy(root)
        predict = load_models(root, view)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "demo/output" / stamp
    out.mkdir(parents=True, exist_ok=False)
    records = {m: [] for m in VIEWS[view]}
    table = []
    failures = 0
    for index, path in enumerate(paths, 1):
        if mode == "labeled":
            panel, rows = labeled(root, path, dataset)
            path = Path(path)
        else:
            panel, rows = process(path, predict, policy, view)
        with (out / f"{index:04d}_{path.stem[:80]}.png").open("xb") as stream:
            panel.save(stream, format="PNG")
        for method, row in rows.items():
            records[method].append(row)
            table.append({"ảnh": path.name, "phuong_phap": method, **{k: row[k] for k in COLUMNS},
                          "flags": ", ".join(row["flags"]), "thời gian ms": row["latency_ms"]})
            if mode == "labeled":
                for field, score in row["scores"].items():
                    table[-1][f"CER_{field}"] = score["cer"]
                    table[-1][f"match_{field}"] = score["match"]
                table[-1].update(dung_ngay=row["value_match"]["date"], dung_tien=row["value_match"]["total_cost_vnd"])
            failures += bool(row["error"])
            print(path.name, method, row["flags"], row["error"] or "", flush=True)
    for method, data in records.items():
        with (out / f"demo_{method}.json").open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
    with (out / "demo.csv").open("xb") as stream:
        stream.write(normalize_business.csv_content(table))
    report = f"BAO CAO 9.2 | {mode} | {len(paths)} ảnh | {len(table)} lượt | {failures} lỗi | {out}"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"demo_{stamp}.txt").open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")
    print(report)
    print(f"DEMO_OUTPUT={out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("new", "labeled"), default="new")
    parser.add_argument("--view", choices=VIEWS, default="legacy")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--images", nargs="+", help="Các image_id test đã có dự đoán v1.0")
    group.add_argument("--input", type=Path, help="Thư mục ảnh mới, mặc định DRIVE/demo/input")
    group.add_argument("--sample", action="store_true", help="Chạy hai ảnh val_images không nhãn")
    args = parser.parse_args()
    root = Path(DRIVE_ROOT)
    if args.mode == "labeled":
        if not args.images:
            parser.error("Chế độ labeled cần --images và danh sách image_id test.")
        return run(root, args.images, args.mode, args.view)
    if args.images:
        parser.error("--images chỉ dùng với --mode labeled.")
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
    run(root, paths, view=args.view)


if __name__ == "__main__":
    main()
