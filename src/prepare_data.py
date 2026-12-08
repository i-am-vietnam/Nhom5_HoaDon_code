"""Tải và kiểm kê MC-OCR trong data/raw, phục vụ cổng G1."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import statistics
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile, is_zipfile

from PIL import Image, ImageOps

if __package__:
    from .config import FIELDS, LOGS_DIR, RAW_DIR
else:
    from config import FIELDS, LOGS_DIR, RAW_DIR

FILE_ID = "1LDUktQgnWdq-tAYOdlWRCuB21qeqBrji"
ARCHIVE_SIZE = 2_271_709_772
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED_LABELS = dict(zip(("15", "16", "17", "18"), FIELDS, strict=True))
REQUIRED_COLUMNS = {"img_id", "anno_polygons", "anno_texts", "anno_labels"}
KEYWORDS = re.compile(r"\b(?:tong|thanh\s+toan|cong|total)\b")
AMOUNT = re.compile(r"\d(?:[\d\s.,]*\d)?")
AMOUNT_ONLY = re.compile(r"^[\s:=-]*[+-]?\s*\d(?:[\d\s.,]*\d)?\s*(?:vnd|vnđ|đ|d|₫|dong)?[\s.]*$")
TIME = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3])\s*:\s*[0-5]\d(?!\d)")
DATE_WORDS = re.compile(r"\b(?:ngay|gio)\b")


def copy_new(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        shutil.copyfileobj(source, handle)


def extract_zip(archive, raw):
    root = raw.resolve()
    with ZipFile(archive) as zipped:
        entries = {}
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/"))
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


def download_data(raw):
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "archive.zip"
    if not archive.exists():
        if any(raw.rglob("mcocr*df.csv")) and any(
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
    extract_zip(archive, raw)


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


def find_image(image_id, csv_path, raw, images, names):
    parts = PurePosixPath(image_id.replace("\\", "/"))
    for directory in (csv_path.parent, raw):
        candidate = directory.joinpath(*parts.parts)
        if candidate in images:
            return candidate, False
    candidates = names[parts.name.casefold()]
    near = [path for path in candidates if path.is_relative_to(csv_path.parent)]
    if len(near) == 1:
        return near[0], False
    return (candidates[0], False) if len(candidates) == 1 else (None, bool(candidates))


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
    names = defaultdict(list)
    for path in sorted(images):
        names[path.name.casefold()].append(path)

    def relative(path):
        return path.relative_to(raw).as_posix()

    csv_rows = []
    issues = defaultdict(list)
    mapping = Counter()
    annotated = set()
    receipts = {}
    row_count = 0
    for path in csv_paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            schema_ok = REQUIRED_COLUMNS.issubset(columns)
            count = 0
            for row in reader:
                count += 1
                if not schema_ok:
                    continue
                row_count += 1
                location = f"{relative(path)}:{reader.line_num}"
                image_id = (row.get("img_id") or "").strip()
                if not image_id:
                    issues["ID ảnh rỗng"].append(location)
                resolved, ambiguous = find_image(image_id, path, raw, images, names)
                if resolved:
                    annotated.add(resolved)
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
                        issues["Category không khớp label"].append(f"{location} — {image_id}, vị trí {index + 1}: {category} ↔ {label!r}")

                fields = defaultdict(list)
                for index, (label, text) in enumerate(zip(labels, texts)):
                    field = canonical(label)
                    if field not in FIELDS or not text.strip():
                        continue
                    coords = points(polygons[index]) if index < len(polygons) else []
                    if coords:
                        x = (min(x for x, _ in coords) + max(x for x, _ in coords)) / 2
                        y = (min(y for _, y in coords) + max(y for _, y in coords)) / 2
                    else:
                        x = y = math.inf
                    fields[field].append((y, x, index, text.strip()))
                ordered = {field: [item[3] for item in sorted(lines)] for field, lines in fields.items()}
                if image_id:
                    key = resolved or image_id.replace("\\", "/").casefold()
                    if key in receipts:
                        issues["Nhãn lặp theo ID hoặc file"].append(f"{location} — {image_id}")
                    else:
                        receipts[key] = (image_id, ordered, polygons, row.get("anno_image_quality"))
            csv_rows.append((relative(path), count, columns, schema_ok))

    by_folder = Counter(relative(path.parent) for path in images)
    hashes = defaultdict(list)
    oriented = {}
    for path in sorted(images):
        try:
            with path.open("rb") as handle:
                hashes[hashlib.file_digest(handle, "sha256").hexdigest()].append(path)
            with Image.open(path) as image:
                image.load()
                orientation = image.getexif().get(274, 1)
                if orientation != 1:
                    oriented[path] = (orientation, image.size, ImageOps.exif_transpose(image).size)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            issues["Ảnh không đọc được"].append(f"{relative(path)} — {error}")
    issues["File ảnh không có nhãn"].extend(relative(path) for path in sorted(images - annotated))

    tree = []
    for part in sorted(raw.iterdir()):
        tree.append(f"- `{relative(part)}{'/' if part.is_dir() else ''}`")
        if part.is_dir():
            tree.extend(f"  - `{relative(child)}{'/' if child.is_dir() else ''}`"
                        for child in sorted(part.iterdir()))
    lines = ["# Kiểm kê MC-OCR", "", "## D1 — Cây thư mục raw (2 cấp)", *tree,
             "", "### CSV", f"- Tổng CSV: {len(csv_paths)}"]
    lines.extend(f"- `{path}` — {count} dòng; cột {', '.join(columns) or 'trống'}; "
                 f"{'có schema nhãn MC-OCR' if schema_ok else 'chỉ kiểm kê CSV'}"
                 for path, count, columns, schema_ok in csv_rows)
    lines.extend(["", f"### Ảnh — {len(images)} file"])
    lines.extend(f"- `{folder}`: {count}" for folder, count in sorted(by_folder.items()))

    def details(names_):
        for name in names_:
            entries = issues[name]
            lines.extend([f"\n### {name} — {len(entries)}", *(f"- {entry}" for entry in entries)])

    details(("ID ảnh rỗng", "Nhãn có ID nhưng thiếu file ảnh", "ID ảnh có nhiều file ứng viên",
             "File ảnh không có nhãn", "Ảnh không đọc được", "Nhãn lặp theo ID hoặc file"))
    lines.extend(["", "## D2 — Tính nhất quán của nhãn", f"- Đã kiểm tra {row_count} dòng CSV có schema nhãn.",
                  "", "| category_id | Label gốc | Số lần |", "|---|---|---:|"])
    lines.extend(f"| {category} | {label} | {count} |" for (category, label), count in sorted(mapping.items()))
    details(("Không đọc được polygon", "Sai số lượng D2", "Category không khớp label"))

    all_fields = [receipt[1] for receipt in receipts.values()]
    lines.extend(["", "## D3 — Số dòng và ví dụ", f"- Mẫu số: {len(receipts)} ảnh có dòng CSV riêng biệt; dùng dòng đầu nếu lặp.",
                  "- Ví dụ được sắp theo y tâm, rồi x tâm. Dòng thiếu polygon xếp cuối."])
    for field in FIELDS:
        count = Counter(min(3, len(fields.get(field, []))) for fields in all_fields)
        lines.append(f"\n### {field} — thiếu {count[0]}, 1 dòng: {count[1]}, 2 dòng: {count[2]}, 3+: {count[3]}")
        examples = [(image_id, fields[field]) for image_id, fields, _, _ in receipts.values() if field in fields]
        examples.sort(key=lambda pair: (-len(pair[1]), pair[0]))
        for image_id, example in examples[:5]:
            lines.append(f"- `{image_id}`")
            lines.extend(f"  {i}. {text}" for i, text in enumerate(example, 1))

    amounts = [list(map(lower_plain, fields["TOTAL_COST"])) for fields in all_fields if "TOTAL_COST" in fields]
    separate = together = both = numeric_only = 0
    for group in amounts:
        keywords = [i for i, text in enumerate(group) if KEYWORDS.search(text)]
        numbers = [i for i, text in enumerate(group) if AMOUNT_ONLY.fullmatch(text)]
        on_separate_lines = any(i != j for i in keywords for j in numbers)
        on_same_line = any(AMOUNT.search(group[i]) for i in keywords)
        separate += on_separate_lines
        together += on_same_line
        both += on_separate_lines or on_same_line
        numeric_only += len(numbers) == len(group)
    stamps = [list(map(lower_plain, fields["TIMESTAMP"])) for fields in all_fields if "TIMESTAMP" in fields]
    times = sum(any(TIME.search(text) for text in stamp) for stamp in stamps)
    words = sum(any(DATE_WORDS.search(text) for text in stamp) for stamp in stamps)

    def ratio(count, total):
        return f"{count}/{total} ({count / total:.1%})" if total else "0/0 (không có mẫu)"

    lines.extend(["", f"- TOTAL_COST, có cả từ khóa và số tiền: {ratio(both, len(amounts))}",
                  f"- TOTAL_COST, từ khóa và dòng chỉ có số tiền tách riêng: {ratio(separate, len(amounts))}",
                  f"- TOTAL_COST, có dòng chứa cả từ khóa và số: {ratio(together, len(amounts))}",
                  f"- TOTAL_COST, tất cả dòng chỉ có số tiền: {ratio(numeric_only, len(amounts))}",
                  f"- TIMESTAMP, có giờ hh:mm: {ratio(times, len(stamps))}",
                  f"- TIMESTAMP, có chữ Ngày hoặc Giờ: {ratio(words, len(stamps))}",
                  "", "### Số dòng theo từng ảnh", "| ID ảnh | " + " | ".join(FIELDS) + " |",
                  "|---|---:|---:|---:|---:|"])
    for image_id, fields, _, _ in receipts.values():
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
    for _, _, _, raw_quality in receipts.values():
        try:
            value = float(raw_quality)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            quality.append(value)
    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    pairs = sum(math.comb(len(paths), 2) for paths in duplicate_groups)
    lines.extend(["", "## Chất lượng và trùng ảnh", f"- {count_quality(quality)}",
                  f"- Thiếu/không hợp lệ quality: {len(receipts) - len(quality)}",
                  f"- SHA-256 theo nội dung tệp: {pairs} cặp trong {len(duplicate_groups)} nhóm."])
    lines.extend("- " + ", ".join(relative(path) for path in paths) for paths in duplicate_groups)

    logs.mkdir(parents=True, exist_ok=True)
    destination = report_path(logs)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n=== BAO CAO ===")
    print(f"D1: {len(csv_paths)} CSV, {len(images)} ảnh, {len(receipts)} ID có dòng nhãn; "
          f"thiếu ảnh {len(issues['Nhãn có ID nhưng thiếu file ảnh'])}, "
          f"ảnh không có nhãn {len(issues['File ảnh không có nhãn'])}, ảnh lỗi {len(issues['Ảnh không đọc được'])}.")
    print(f"D2: {row_count} dòng nhãn, {len(issues['Sai số lượng D2'])} sai số lượng, "
          f"{len(issues['Không đọc được polygon'])} lỗi polygon, {len(issues['Category không khớp label'])} lệch lớp.")
    print(f"D3: TOTAL_COST tách dòng {ratio(separate, len(amounts))}, chỉ số {ratio(numeric_only, len(amounts))}; "
          f"TIMESTAMP có giờ {ratio(times, len(stamps))}, chữ Ngày/Giờ {ratio(words, len(stamps))}.")
    print(f"D4: {len(oriented)} ảnh cần xem EXIF; {pairs} cặp trùng SHA-256.")
    print(f"Báo cáo đầy đủ: {destination}")
    print("CẦN XÁC NHẬN – G1")
    if not row_count or not images:
        raise RuntimeError("Chưa thấy đủ CSV nhãn MC-OCR và ảnh. Xem báo cáo D1 để kiểm tra cấu trúc ZIP.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Tải ZIP nhóm nếu cần và giải nén an toàn.")
    parser.add_argument("--inspect", action="store_true", help="Ghi báo cáo D1–D4.")
    parser.add_argument("--raw-dir", type=Path, default=Path(RAW_DIR))
    parser.add_argument("--logs-dir", type=Path, default=Path(LOGS_DIR))
    args = parser.parse_args()
    if not args.download and not args.inspect:
        parser.error("Cần --download hoặc --inspect.")
    if args.download:
        download_data(args.raw_dir)
    if args.inspect:
        inspect_data(args.raw_dir, args.logs_dir)


if __name__ == "__main__":
    main()
