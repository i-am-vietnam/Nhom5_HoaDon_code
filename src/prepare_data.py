"""Tải và kiểm kê MC-OCR trong data/raw, phục vụ cổng G1."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import statistics
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile, is_zipfile

from PIL import Image, ImageOps

if __package__:
    from .config import FIELDS, LOGS_DIR, RAW_DIR, SEED, SPLITS_DIR
    from .text_utils import clean, join_lines, order_lines, vertical_overlap
else:
    from config import FIELDS, LOGS_DIR, RAW_DIR, SEED, SPLITS_DIR
    from text_utils import clean, join_lines, order_lines, vertical_overlap

FILE_ID = "1LDUktQgnWdq-tAYOdlWRCuB21qeqBrji"
ARCHIVE_SIZE = 2_271_709_772
TRAIN_CSV = Path("mcocr_train_df.csv")
TRAIN_IMAGES = Path("train_images/train_images")
TRAIN_COUNT = 1155
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED_LABELS = dict(zip(("15", "16", "17", "18"), FIELDS, strict=True))
REQUIRED_COLUMNS = {"img_id", "anno_polygons", "anno_texts", "anno_labels"}
KEYWORDS = re.compile(r"\b(?:tong|thanh\s+toan|cong|total)\b")
AMOUNT = re.compile(r"\d(?:[\d\s.,]*\d)?")
AMOUNT_ONLY = re.compile(r"^[\s:=-]*[+-]?\s*\d(?:[\d\s.,]*\d)?\s*(?:vnd|vnđ|đ|d|₫|dong)?[\s.]*$")
TIME = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3])\s*:\s*[0-5]\d(?!\d)")
DATE_WORDS = re.compile(r"\b(?:ngay|gio)\b")
TOTAL_GROUPS = ("Tách dòng từ khóa và số", "Cùng dòng từ khóa và số", "Chỉ có số", "Khác")
SPLITS = ("train", "val", "test")
QUALITY_BINS = ("<0.5", "0.5–<0.7", "0.7–<0.8", "≥0.8", "thiếu")


def copy_new(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        shutil.copyfileobj(source, handle)


def extract_zip(archive, raw, *, train_only=False):
    root = raw.resolve()
    with ZipFile(archive) as zipped:
        entries = {}
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/"))
            if train_only and parts != PurePosixPath(TRAIN_CSV.as_posix()) and not parts.is_relative_to(
                PurePosixPath(TRAIN_IMAGES.as_posix())
            ):
                continue
            if parts.is_absolute() or ".." in parts.parts or any(":" in part for part in parts.parts):
                raise ValueError(f"Đường dẫn ZIP không hợp lệ: {member.filename}")
            target = (root / parts).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Đường dẫn ZIP ra ngoài raw: {member.filename}")
            if member.is_dir():
                continue
            if target in entries:
                raise ValueError(f"Nhiều mục ZIP cùng trỏ tới {target}")
            if target.exists() and (not target.is_file() or target.stat().st_size != member.file_size):
                raise FileExistsError(f"CẦN XÁC NHẬN – G3: tệp có sẵn khác kích thước: {target}")
            entries[target] = member
        copied = 0
        for target, member in entries.items():
            if not target.exists():
                with zipped.open(member) as source:
                    copy_new(source, target)
                copied += 1
    print(f"ZIP: giải nén {copied} tệp mới, giữ {len(entries) - copied} tệp đã có.")


def download_data(raw, *, train_only=False):
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "archive.zip"
    if train_only and (raw / TRAIN_CSV).is_file() and sum(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in (raw / TRAIN_IMAGES).rglob("*")
    ) == TRAIN_COUNT:
        print("Đã có CSV và đủ ảnh train gốc.")
        return
    if not archive.exists():
        if not train_only and any(raw.rglob("mcocr*df.csv")) and any(
            file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS for file in raw.rglob("*")
        ):
            print("Đã có CSV và ảnh MC-OCR trong raw. Bỏ qua tải.")
            return
        import gdown

        with TemporaryDirectory(prefix="mcocr-") as temporary:
            fetched = Path(temporary) / archive.name
            if not gdown.download(id=FILE_ID, output=str(fetched), quiet=False):
                raise RuntimeError("gdown không tải được archive.zip. Kiểm tra quyền truy cập tệp nhóm.")
            if fetched.stat().st_size != ARCHIVE_SIZE or not is_zipfile(fetched):
                raise ValueError("Tệp tải về không khớp kích thước ZIP của nhóm.")
            with fetched.open("rb") as source:
                copy_new(source, archive)
    else:
        print(f"Dùng tệp đã có: {archive}")
    if not is_zipfile(archive):
        raise ValueError(f"CẦN XÁC NHẬN – G3: ZIP hiện có không đọc được: {archive}")
    extract_zip(archive, raw, train_only=train_only)


def canonical(label):
    label = label.strip().upper()
    return "TIMESTAMP" if label == "TIMESTAMPS" else label


def tokens(text):
    return text.split("|||") if text else []


def polygons_from(text):
    if not text:
        return []
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        items = ast.literal_eval(text)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("anno_polygons cần là danh sách các đối tượng")
    return items


def points(polygon):
    coords = polygon.get("segmentation")
    if not isinstance(coords, list) or not coords:
        return []
    if isinstance(coords[0], (int, float)):
        coords = [coords]
    if all(isinstance(pair, list) and len(pair) == 2 for pair in coords):
        coords = [[value for pair in coords for value in pair]]
    numbers = [value for part in coords if isinstance(part, list) for value in part]
    if len(numbers) < 6 or len(numbers) % 2 or not all(
        isinstance(value, (int, float)) and math.isfinite(value) for value in numbers
    ):
        return []
    return list(zip(numbers[::2], numbers[1::2], strict=True))


def lower_plain(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(c))


def image_match_keys(name):
    parts = PurePosixPath(name.strip().replace("\\", "/"))
    filename = unicodedata.normalize("NFC", parts.name).casefold()
    stem = PurePosixPath(filename).stem if PurePosixPath(filename).suffix in IMAGE_EXTENSIONS else filename
    return filename, stem


def find_image(image_id, filenames, stems):
    filename, stem = image_match_keys(image_id)
    candidates = filenames.get(filename) or stems.get(stem, ())
    return (candidates[0], False) if len(candidates) == 1 else (None, bool(candidates))


def write_new(path, content):
    """Cho phép chạy lại với dữ liệu giống hệt, giữ nguyên mọi tệp khác."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3: tệp khác nội dung đã có tại {path}") from None


def train_records(raw):
    images = raw / TRAIN_IMAGES
    filenames, stems = defaultdict(list), defaultdict(list)
    for path in images.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            filename, stem = image_match_keys(path.name)
            filenames[filename].append(path)
            stems[stem].append(path)
    result = {}
    with (raw / TRAIN_CSV).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image_id = row["img_id"].strip()
            path, ambiguous = find_image(image_id, filenames, stems)
            if path is None or image_id in result:
                raise ValueError(f"ID thiếu file, mơ hồ hoặc lặp: {image_id!r}, ambiguous={ambiguous}")
            polygons, texts, labels = (polygons_from(row["anno_polygons"]),
                                       tokens(row["anno_texts"]), tokens(row["anno_labels"]))
            if not len(polygons) == len(texts) == len(labels) == int(row["anno_num"]):
                raise ValueError(f"Số polygon, text hoặc lớp không khớp ở {image_id}")
            boxes = []
            for polygon, text in zip(polygons, texts, strict=True):
                label = EXPECTED_LABELS[str(polygon["category_id"])]
                coords = points(polygon)
                if not coords:
                    raise ValueError(f"Thiếu tọa độ polygon của {image_id}, lớp {label}")
                boxes.append({"label": label, "text": text.strip(), "polygon": coords})
            quality = float(row["anno_image_quality"]) if row.get("anno_image_quality") else None
            if quality is not None and not math.isfinite(quality):
                quality = None
            result[image_id] = {"path": path, "boxes": boxes, "quality": quality}
    if len(result) != TRAIN_COUNT or len({row["path"] for row in result.values()}) != TRAIN_COUNT:
        raise ValueError(f"Cần {TRAIN_COUNT} ảnh train gốc duy nhất; CSV có {len(result)} ID.")
    return result


def fields_for(boxes, *, deskew=False, image_center=None):
    result = {}
    for field in FIELDS:
        items = [box for box in boxes if box["label"] == field]
        quads = [box.get("polygon") for box in items] if deskew else None
        result[field] = join_lines(items, quad=quads, image_center=image_center)
    return result


def quality_bin(value):
    return QUALITY_BINS[-1] if value is None else QUALITY_BINS[sum(value >= x for x in (0.5, 0.7, 0.8))]


def duplicate_groups(records):
    parent = {key: key for key in records}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    hashes, contents = {}, {}
    for image_id, row in records.items():
        with row["path"].open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        parent[root(image_id)] = root(hashes.setdefault(digest, image_id))
        fields = fields_for(row["boxes"])
        key = tuple(clean(fields[field]) for field in ("SELLER", "TIMESTAMP", "TOTAL_COST"))
        if all(key):
            parent[root(image_id)] = root(contents.setdefault(key, image_id))
    grouped = defaultdict(list)
    for key in sorted(records):
        grouped[root(key)].append(key)
    return list(grouped.values())


def split_groups(groups, strata, seed):
    groups = list(groups)
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    fractions = dict(zip(SPLITS, (0.8, 0.1, 0.1), strict=True))
    total = Counter(strata.values())
    counts = {split: Counter() for split in SPLITS}
    ids = {split: [] for split in SPLITS}
    for group in groups:
        profile = Counter(strata[key] for key in group)

        def score(split):
            target = len(strata) * fractions[split]
            size = len(group)
            cost = (2 * (len(ids[split]) - target) * size + size ** 2) / max(target, 1)
            for quality, n in profile.items():
                expected = total[quality] * fractions[split]
                cost += (2 * (counts[split][quality] - expected) * n + n ** 2) / max(expected, 1)
            return cost

        split = min(SPLITS, key=score)
        ids[split].extend(group)
        counts[split].update(profile)
    return ids, counts


def write_splits(raw, output):
    records = train_records(raw)
    groups = duplicate_groups(records)
    strata = {key: quality_bin(row["quality"]) for key, row in records.items()}
    splits, counts = split_groups(groups, strata, SEED)
    assignment = {key: split for split, ids in splits.items() for key in ids}
    leaking = sum(len({assignment[key] for key in group}) > 1 for group in groups)
    if leaking or len(assignment) != len(records) or any(not ids for ids in splits.values()):
        raise RuntimeError(f"Chia tập không hợp lệ. Nhóm bị tách: {leaking}.")
    for split, ids in splits.items():
        write_new(output / f"{split}.txt", ("\n".join(sorted(ids)) + "\n").encode())
        print(f"{split}: {len(ids)} ảnh | " + ", ".join(f"{key}={counts[split][key]}" for key in QUALITY_BINS))
    print(f"Seed {SEED}, nhóm trùng liên thông: {sum(len(group) > 1 for group in groups)}, nhóm bị tách: {leaking}")


def load_splits(path, records):
    splits = {split: (path / f"{split}.txt").read_text(encoding="utf-8").splitlines() for split in SPLITS}
    ids = [key for group in splits.values() for key in group]
    if set(ids) != set(records) or len(ids) != len(records):
        raise ValueError("Danh sách chia tập thiếu, lặp hoặc có ảnh ngoài nguồn train được duyệt.")
    return splits


def audit_overlap(raw, logs):
    records = train_records(raw)
    affected = []
    for image_id, record in records.items():
        ranges = [(box, min(y for _, y in box["polygon"]), max(y for _, y in box["polygon"]))
                  for box in record["boxes"]]
        hits = []
        for (left, a0, a1), (right, b0, b1) in combinations(ranges, 2):
            if left["label"] == right["label"]:
                overlap = vertical_overlap(a0, a1, b0, b1)
                if 0.20 <= overlap <= 0.50:
                    hits.append((left, right, overlap))
        if hits:
            affected.append((image_id, hits))
    fraction = len(affected) / len(records)
    summary = [
        "=== BAO CAO ===",
        f"Vùng mơ hồ [20%, 50%]: {len(affected)}/{len(records)} ảnh ({fraction:.2%}).",
        "Một ảnh được đếm một lần khi có ít nhất một cặp hộp cùng lớp theo category_id.",
        "Đo trên polygon ảnh train gốc, dùng chiều cao của hộp thấp hơn.",
        "5 ví dụ (tối đa):",
    ]
    for image_id, hits in affected[:5]:
        left, right, overlap = hits[0]
        summary.append(f"- {image_id} | {left['label']} | {overlap:.2%} | {left['text']!r} ↔ {right['text']!r}")
    if fraction > 0.03:
        summary.append("CẦN XÁC NHẬN – G6: vượt ngưỡng 3%, dừng trước bước 1.3.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = logs / f"overlap_audit_g6_{stamp}.md"
    write_new(report, ("\n".join(summary) + "\n").encode())
    print("\n".join(summary))
    print(f"Báo cáo: {report}")


def classify_total(lines):
    normalized = [lower_plain(text) for text in lines]
    keywords = [i for i, text in enumerate(normalized) if KEYWORDS.search(text)]
    only_amount = [i for i, text in enumerate(normalized) if AMOUNT_ONLY.fullmatch(text)]
    if any(i != j for i in keywords for j in only_amount):
        return TOTAL_GROUPS[0]
    if any(AMOUNT.search(normalized[i]) for i in keywords):
        return TOTAL_GROUPS[1]
    if normalized and len(only_amount) == len(normalized):
        return TOTAL_GROUPS[2]
    return TOTAL_GROUPS[3]


def count_quality(values):
    if not values:
        return "Không có điểm quality hợp lệ."
    bins = Counter(min(9, int(value * 10)) for value in values if 0 <= value <= 1)
    dist = ", ".join(f"{i / 10:.1f}–{(i + 1) / 10:.1f}: {bins[i]}" for i in range(10))
    return (f"n={len(values)}, min={min(values):.4g}, trung vị={statistics.median(values):.4g}, "
            f"max={max(values):.4g}, ngoài [0,1]={len(values) - sum(bins.values())}. "
            f"Khoảng trái đóng, khoảng cuối gồm 1: {dist}.")


def fit(points_, size):
    width, height = size
    return sum(0 <= x <= width and 0 <= y <= height for x, y in points_)


def report_path(logs):
    normal = logs / "inspect_report.md"
    if not normal.exists():
        return normal
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return logs / f"inspect_report_{suffix}.md"


def inspect_data(raw, logs):
    if not raw.is_dir():
        raise FileNotFoundError(f"Chưa có thư mục raw: {raw}")
    files = sorted(p for p in raw.rglob("*") if p.is_file())
    csv_paths = [p for p in files if p.suffix.lower() == ".csv"]
    images = {p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS}
    train_dir = raw / TRAIN_IMAGES
    training_images = {path for path in images if path.is_relative_to(train_dir)}
    filenames, stems = defaultdict(list), defaultdict(list)
    for path in sorted(training_images):
        filename, stem = image_match_keys(path.name)
        filenames[filename].append(path)
        stems[stem].append(path)

    def relative(path):
        return path.relative_to(raw).as_posix()

    csv_rows = []
    issues = defaultdict(list)
    mapping = Counter()
    matched_rows = 0
    receipts = {}
    row_count = 0
    for path in csv_paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            schema_ok = REQUIRED_COLUMNS.issubset(columns)
            selected = path == raw / TRAIN_CSV and schema_ok
            count = 0
            for row in reader:
                count += 1
                if not selected:
                    continue
                row_count += 1
                location = f"{relative(path)}:{reader.line_num}"
                image_id = (row.get("img_id") or "").strip()
                if not image_id:
                    issues["ID ảnh rỗng"].append(location)
                resolved, ambiguous = find_image(image_id, filenames, stems)
                if resolved:
                    matched_rows += 1
                elif image_id:
                    reason = "ID ảnh có nhiều file ứng viên" if ambiguous else "Nhãn có ID nhưng thiếu file ảnh"
                    issues[reason].append(f"{location} — {image_id}")
                labels = tokens(row.get("anno_labels"))
                texts = tokens(row.get("anno_texts"))
                try:
                    polygons = polygons_from(row.get("anno_polygons"))
                except (TypeError, ValueError, SyntaxError) as error:
                    issues["Không đọc được polygon"].append(f"{location} — {error}")
                    polygons = []
                numbers = (len(polygons), len(texts), len(labels))
                try:
                    expected = int(row.get("anno_num") or "")
                except ValueError:
                    expected = None
                if expected is None or any(number != expected for number in numbers):
                    issues["Sai số lượng D2"].append(f"{location} — {image_id}: polygon/text/label={numbers}, anno_num={row.get('anno_num')!r}")
                for index, (polygon, label) in enumerate(zip(polygons, labels)):
                    category = str(polygon.get("category_id"))
                    mapping[category, label.strip()] += 1
                    if EXPECTED_LABELS.get(category) != canonical(label):
                        text = texts[index] if index < len(texts) else None
                        issues["Category không khớp label"].append(
                            f"{location} — img_id={image_id!r}, vị trí={index + 1}, "
                            f"category_id={category}, label={label!r}, text={text!r}")

                fields = defaultdict(list)
                for index, (label, text) in enumerate(zip(labels, texts)):
                    field = canonical(label)
                    if field not in FIELDS or not text.strip():
                        continue
                    coords = points(polygons[index]) if index < len(polygons) else []
                    fields[field].append({"text": text.strip(), "polygon": coords})
                ordered = {field: order_lines(items) for field, items in fields.items()}
                if image_id:
                    key = resolved or image_id.replace("\\", "/").casefold()
                    if key in receipts:
                        issues["Nhãn lặp theo ID hoặc file"].append(f"{location} — {image_id}")
                    else:
                        receipts[key] = (image_id, ordered, polygons, row.get("anno_image_quality"))
            csv_rows.append((relative(path), count, columns, selected))

    annotated = {path for path in receipts if isinstance(path, Path)}
    by_folder = defaultdict(list)
    folder_sizes = defaultdict(lambda: [0, 0, 0])
    hashes = defaultdict(list)
    oriented = {}
    for path in sorted(images):
        by_folder[path.parent].append(path)
        try:
            if path in annotated:
                with path.open("rb") as handle:
                    hashes[hashlib.file_digest(handle, "sha256").hexdigest()].append(path)
            with Image.open(path) as image:
                stats = folder_sizes[path.parent]
                stats[0] += 1
                stats[1] += image.width
                stats[2] += image.height
                if path in annotated:
                    image.load()
                    orientation = image.getexif().get(274, 1)
                    if orientation != 1:
                        oriented[path] = (orientation, image.size, ImageOps.exif_transpose(image).size)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            issues["Ảnh không đọc được"].append(f"{relative(path)} — {error}")
    unmatched = images - annotated

    tree = []
    for part in sorted(raw.iterdir()):
        tree.append(f"- `{relative(part)}{'/' if part.is_dir() else ''}`")
        if part.is_dir():
            tree.extend(f"  - `{relative(child)}{'/' if child.is_dir() else ''}`"
                        for child in sorted(part.iterdir()))
    lines = ["# Kiểm kê MC-OCR", "", "## D1 — Cây thư mục raw (2 cấp)", *tree,
             "", "### CSV", f"- Tổng CSV: {len(csv_paths)}"]
    lines.extend(f"- `{path}` — {count} dòng; cột {', '.join(columns) or 'trống'}; "
                 f"{'nguồn nhãn train được chọn' if selected else 'chỉ kiểm kê CSV'}"
                 for path, count, columns, selected in csv_rows)
    lines.extend(["", f"### Ảnh — {len(images)} file"])
    lines.extend([f"- Ghép {TRAIN_CSV} ↔ {TRAIN_IMAGES}: ưu tiên basename và phần mở rộng, "
                  "so không phân biệt hoa/thường; dùng stem duy nhất nếu thiếu hoặc khác đuôi.",
                  "- Kiểm tra giải mã toàn bộ ảnh train đã ghép; với ảnh ngoài tập ghép, chỉ đọc header.",
                  f"- Số ảnh có nhãn tìm thấy file: {len(annotated)} ({matched_rows} dòng CSV ghép được).",
                  f"- Số file ảnh không có nhãn train ghép được: {len(unmatched)}, "
                  f"trong đó {len(training_images - annotated)} nằm trong thư mục train và "
                  f"{len(images - training_images)} nằm ngoài thư mục train."])
    if len(annotated) != TRAIN_COUNT:
        lines.append(f"- Cần kiểm tra: dự kiến {TRAIN_COUNT} ảnh train có nhãn, tìm thấy {len(annotated)}.")
    matched_examples = [f"{receipts[path][0]} → {relative(path)}" for path in sorted(annotated)[:3]]
    unmatched_examples = [relative(path) for path in sorted(unmatched)[:3]]
    for title, examples in (("Ảnh ghép được", matched_examples), ("Ảnh không có nhãn train ghép được", unmatched_examples)):
        lines.append(f"- Ví dụ {title}: {'; '.join(examples) or 'không có'}.")
    lines.extend(["", "| Thư mục | Ảnh | Ghép nhãn train | Kích thước gốc trung bình (rộng × cao px) | Ví dụ |",
                  "|---|---:|---:|---|---|"])
    for folder, files_ in sorted(by_folder.items()):
        count, sum_w, sum_h = folder_sizes[folder]
        size = f"{sum_w / count:.1f} × {sum_h / count:.1f} ({count} đọc được header)" if count else "không có"
        examples = ", ".join(path.name for path in files_[:3])
        lines.append(f"| {relative(folder)} | {len(files_)} | {sum(path in annotated for path in files_)} | {size} | {examples} |")

    def details(names_):
        for name in names_:
            entries = issues[name]
            lines.extend([f"\n### {name} — {len(entries)}", *(f"- {entry}" for entry in entries)])

    details(("ID ảnh rỗng", "Nhãn có ID nhưng thiếu file ảnh", "ID ảnh có nhiều file ứng viên",
             "Ảnh không đọc được", "Nhãn lặp theo ID hoặc file"))
    lines.extend(["", "## D2 — Tính nhất quán của nhãn", f"- Đã kiểm tra {row_count} dòng CSV có schema nhãn.",
                  "", "| category_id | Label gốc | Số lần |", "|---|---|---:|"])
    lines.extend(f"| {category} | {label} | {count} |" for (category, label), count in sorted(mapping.items()))
    details(("Không đọc được polygon", "Sai số lượng D2", "Category không khớp label"))

    training_receipts = [receipts[path] for path in sorted(annotated)]
    amounts = defaultdict(list)
    examples_by_field = {}
    distribution = {}
    lines.extend(["", "## D3 — Số dòng và ví dụ",
                  f"- Mẫu số: {len(training_receipts)} ảnh train đã ghép với CSV.",
                  "- Ví dụ theo y tâm rồi x tâm, dòng thiếu polygon xếp cuối."])
    for field in FIELDS:
        count = Counter(min(3, len(fields.get(field, []))) for _, fields, _, _ in training_receipts)
        distribution[field] = f"thiếu {count[0]}, 1 dòng {count[1]}, 2 dòng {count[2]}, 3+ {count[3]}"
        lines.append(f"\n### {field} — {distribution[field]}")
        examples = [(image_id, fields[field]) for image_id, fields, _, _ in training_receipts if field in fields]
        examples.sort(key=lambda pair: (-len(pair[1]), pair[0]))
        limit = {"SELLER": 3, "ADDRESS": 3, "TIMESTAMP": 5}.get(field, 0)
        examples_by_field[field] = examples[:limit]
        for image_id, parts in examples_by_field[field]:
            lines.append(f"- `{image_id}` — ghép: {' '.join(parts)}")

    for image_id, fields, _, _ in training_receipts:
        parts = fields.get("TOTAL_COST", [])
        amounts[classify_total(parts)].append((image_id, parts))
    stamps = [list(map(lower_plain, fields["TIMESTAMP"]))
              for _, fields, _, _ in training_receipts if "TIMESTAMP" in fields]
    times = sum(any(TIME.search(text) for text in stamp) for stamp in stamps)
    words = sum(any(DATE_WORDS.search(text) for text in stamp) for stamp in stamps)

    def ratio(count, total):
        return f"{count}/{total} ({count / total:.1%})" if total else "0/0 (không có mẫu)"

    lines.extend(["", "### Phân nhóm TOTAL_COST",
                  "- Mỗi ảnh thuộc một nhóm theo thứ tự ưu tiên dưới đây. Nhóm Khác gồm cả ảnh thiếu trường.",
                  "- Các tỷ lệ lẻ có thể lệch 0,1 điểm phần trăm khi cộng do làm tròn."])
    cost_examples = {}
    for group in TOTAL_GROUPS:
        members = amounts[group]
        lines.append(f"- **{group}**: {ratio(len(members), len(training_receipts))}.")
        cost_examples[group] = sorted(members, key=lambda pair: (not pair[1], pair[0]))[:3]
        for image_id, parts in cost_examples[group]:
            lines.append(f"  - `{image_id}` — ghép: {' '.join(parts) if parts else '(thiếu TOTAL_COST)'}")
            lines.extend(f"    {i}. {part}" for i, part in enumerate(parts, 1))
    lines.extend([f"- TIMESTAMP, có giờ hh:mm: {ratio(times, len(stamps))}",
                  f"- TIMESTAMP, có chữ Ngày hoặc Giờ: {ratio(words, len(stamps))}",
                  "", "### Số dòng theo từng ảnh", "| ID ảnh | " + " | ".join(FIELDS) + " |",
                  "|---|---:|---:|---:|---:|"])
    for image_id, fields, _, _ in training_receipts:
        counts = " | ".join(str(len(fields.get(field, []))) for field in FIELDS)
        escaped_id = image_id.replace("|", r"\|")
        lines.append(f"| {escaped_id} | {counts} |")

    lines.extend(["", f"## D4 — EXIF Orientation khác 1: {len(oriented)} ảnh",
                  "- So số điểm polygon nằm trong biên và kích thước ghi trong nhãn. Nếu cả hai hệ cùng khớp biên, không kết luận chỉ dựa vào biên."])
    for path in sorted(oriented, key=lambda item: (item not in receipts, oriented[item][1] == oriented[item][2], item))[:5]:
        orientation, original, rotated = oriented[path]
        polygons = receipts[path][2] if path in receipts else []
        coords = [point for polygon in polygons for point in points(polygon)]
        before, after = fit(coords, original), fit(coords, rotated)
        annotated_sizes = sorted({(p.get("width"), p.get("height")) for p in polygons
                                  if isinstance(p.get("width"), int) and isinstance(p.get("height"), int)})
        verdict = "không có tọa độ" if not coords else "chưa phân biệt được theo biên"
        if coords and before == len(coords) > after:
            verdict = "chỉ khớp biên ảnh gốc"
        elif coords and after == len(coords) > before:
            verdict = "chỉ khớp biên ảnh đã xoay"
        elif coords and max(before, after) < len(coords):
            verdict = "có điểm ngoài biên ở cả hai hệ"
        elif coords and original != rotated and annotated_sizes == [original]:
            verdict = "cả hai cùng khớp biên; kích thước nhãn trùng ảnh gốc"
        elif coords and original != rotated and annotated_sizes == [rotated]:
            verdict = "cả hai cùng khớp biên; kích thước nhãn trùng ảnh đã xoay"
        lines.append(f"- `{relative(path)}` — EXIF {orientation}; gốc {original}, sau transpose {rotated}; "
                     f"điểm trong biên gốc {before}/{len(coords)}, sau xoay {after}/{len(coords)}; "
                     f"kích thước nhãn {annotated_sizes}; {verdict}.")

    quality = []
    for _, _, _, raw_quality in training_receipts:
        try:
            value = float(raw_quality)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            quality.append(value)
    content_keys = defaultdict(list)
    for image_id, fields, _, _ in training_receipts:
        key = tuple(clean(" ".join(fields.get(field, []))) for field in ("SELLER", "TIMESTAMP", "TOTAL_COST"))
        if all(key):
            content_keys[key].append(image_id)
    hash_groups = [paths for paths in hashes.values() if len(paths) > 1]
    content_groups = [(key, ids) for key, ids in content_keys.items() if len(ids) > 1]
    pairs = sum(math.comb(len(paths), 2) for paths in hash_groups)
    content_pairs = sum(math.comb(len(ids), 2) for _, ids in content_groups)
    lines.extend(["", "## Chất lượng và trùng ảnh train có nhãn", f"- {count_quality(quality)}",
                  f"- Thiếu/không hợp lệ quality: {len(training_receipts) - len(quality)}",
                  f"- SHA-256 tệp: {len(hash_groups)} nhóm, {pairs} cặp trên {sum(map(len, hashes.values()))} tệp băm được.",
                  "- Ví dụ trùng SHA-256 (tối đa 5 nhóm):"])
    lines.extend("  - " + ", ".join(relative(path) for path in paths) for paths in hash_groups[:5])
    lines.extend([f"- SELLER + TIMESTAMP + TOTAL_COST sau clean mục 8.1: "
                  f"{len(content_groups)} nhóm, {content_pairs} cặp trên {sum(map(len, content_keys.values()))} ảnh đủ ba trường.",
                  "- Ví dụ trùng nội dung (tối đa 5 nhóm):"])
    lines.extend(f"  - {', '.join(ids)} — {key!r}" for key, ids in content_groups[:5])

    logs.mkdir(parents=True, exist_ok=True)
    destination = report_path(logs)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    def short(text, width=90):
        flat = " ".join(text.split())
        return flat if len(flat) <= width else flat[:width - 1] + "…"

    print("\n=== BAO CAO ===")
    print(f"D1: {len(csv_paths)} CSV, {len(images)} ảnh ở {len(by_folder)} thư mục; "
          f"{len(annotated)}/{TRAIN_COUNT} ảnh train có nhãn tìm thấy file, "
          f"{len(unmatched)} file không ghép nhãn train ({len(training_images - annotated)} trong thư mục train), "
          f"{len(issues['Nhãn có ID nhưng thiếu file ảnh'])} dòng CSV thiếu file, "
          f"{len(issues['ID ảnh có nhiều file ứng viên'])} dòng mơ hồ, {len(issues['Ảnh không đọc được'])} lỗi ảnh.")
    print("  Ghép được:", "; ".join(matched_examples) or "không có")
    print("  Không ghép:", "; ".join(unmatched_examples) or "không có")
    print(f"D2: {row_count} dòng train, {len(issues['Sai số lượng D2'])} sai số lượng, "
          f"{len(issues['Không đọc được polygon'])} lỗi polygon, {len(issues['Category không khớp label'])} lệch lớp.")
    for mismatch in issues["Category không khớp label"][:3]:
        print(f"  {mismatch}")
    print(f"D3: TIMESTAMP có giờ {ratio(times, len(stamps))}, chữ Ngày/Giờ {ratio(words, len(stamps))}.")
    for group in TOTAL_GROUPS:
        print(f"  TOTAL_COST {group}: {ratio(len(amounts[group]), len(training_receipts))}")
        for image_id, parts in cost_examples[group]:
            joined = " ".join(parts) if parts else "(thiếu TOTAL_COST)"
            ordered = " / ".join(parts) if parts else "∅"
            print(f"    {image_id}: {short(ordered)} → {short(joined)}")
    for field in ("TIMESTAMP", "SELLER", "ADDRESS"):
        print(f"  {field}: {distribution[field]}")
        for image_id, parts in examples_by_field[field]:
            print(f"    {image_id}: {short(' '.join(parts))}")
    print(f"D4: {len(oriented)} ảnh train có EXIF Orientation khác 1. "
          f"Trùng trong train: SHA-256 {len(hash_groups)} nhóm/{pairs} cặp; "
          f"nội dung {len(content_groups)} nhóm/{content_pairs} cặp.")
    print(f"Báo cáo đầy đủ: {destination}")
    print("CẦN XÁC NHẬN – G1")
    if not row_count or not annotated:
        raise RuntimeError(f"Không ghép được ảnh train từ {raw / TRAIN_CSV} và {train_dir}. Xem D1 trong báo cáo.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Tải ZIP nhóm nếu cần và giải nén an toàn.")
    parser.add_argument("--train-only", action="store_true", help="Khi tải, chỉ trích xuất CSV và ảnh train gốc.")
    parser.add_argument("--inspect", action="store_true", help="Ghi báo cáo D1–D4.")
    parser.add_argument("--audit-overlap", action="store_true", help="Đo vùng chồng lấn mơ hồ trên train cho G6.")
    parser.add_argument("--split", action="store_true", help="Chia ảnh train gốc theo nhóm và tầng chất lượng.")
    parser.add_argument("--raw-dir", type=Path, default=Path(RAW_DIR))
    parser.add_argument("--logs-dir", type=Path, default=Path(LOGS_DIR))
    parser.add_argument("--splits-dir", type=Path, default=Path(SPLITS_DIR))
    args = parser.parse_args()
    if not (args.download or args.inspect or args.audit_overlap or args.split):
        parser.error("Cần --download, --inspect, --audit-overlap hoặc --split.")
    if args.download:
        download_data(args.raw_dir, train_only=args.train_only)
    if args.inspect:
        inspect_data(args.raw_dir, args.logs_dir)
    if args.audit_overlap:
        audit_overlap(args.raw_dir, args.logs_dir)
    if args.split:
        write_splits(args.raw_dir, args.splits_dir)


if __name__ == "__main__":
    main()
