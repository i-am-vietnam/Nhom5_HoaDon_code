"""Tạo bảng đề xuất, áp dụng quyết định của người duyệt và chấm lại val theo gt_v1."""

import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font

from .config import DRIVE_ROOT, FIELDS
from .donut_val_report import metrics_row, official_ab
from .evaluate import evaluate, load_jsonl, make_run_dir, validate_method, write_csv
from .export_sheets import IMAGE_CODES, LABEL_CODES, make_table, thumbnail_jpeg
from .official_val import digest, prediction_path
from .prepare_data import write_new

SPLITS = ("val", "test")
VALID_LABEL_CODES = set(LABEL_CODES.split(","))
DEFAULT_SHEET = Path("revisions/g4_20261208T125634046377Z/sheets/kiem_tra_nhan.xlsx")
PROPOSAL_NAME = Path("sheets/gt_v1_de_xuat.xlsx")
PROPOSAL_COLUMNS = ("image_id", "split", "loi_nhan", "truong", "gia_tri_cu", "gia_tri_moi", "nguon", "cach_hieu",
                    "canh_bao", "anh_xem", "dong_y", "gia_tri_cuoi_duyet")
MISSING_COLUMNS = ("image_id", "split", "loi_nhan", "ly_do", "nguon", "gia_tri_chua_ro", "anh_xem")
DAMAGE_COLUMNS = ("image_id", "split", "loi_nhan", "ghi_chu", "anh_xem")
GUIDE = (
    "1. Mở de_xuat và đối chiếu từng đề xuất với ảnh. Chép đủ toàn bộ giá trị trường như in trên hóa đơn.",
    "2. Chọn OK nếu gia_tri_moi đúng nguyên văn. Chọn SUA và điền gia_tri_cuoi_duyet khi cần sửa. Chọn BO khi giữ v0.",
    "3. Chữ null có nghĩa là bỏ giá trị trường. Định dạng ô là văn bản để giữ số 0 đầu, dấu và khoảng trắng.",
    "4. Mở thieu_gia_tri. Với ảnh cần sửa, thêm dòng vào de_xuat, điền đủ trường, giá trị cũ và quyết định.",
    "5. Sau khi đối chiếu, bỏ dòng khỏi thieu_gia_tri nếu đã ghi quyết định hoặc đã xác minh giữ nguyên v0.",
    "6. Duyệt mọi đề xuất test và xử lý hết các ảnh test trong thieu_gia_tri trước khi áp dụng.",
    "7. anh_hong chỉ cung cấp thông tin. Ảnh vẫn nằm trong tập ban đầu.",
    "8. Giữ nguyên image_id, split, tên trường và giá trị cũ trên những dòng đã tạo sẵn.",
)


def text(value):
    return "" if value is None else str(value)


def load_truth(root):
    paths = {split: root / "data/gt" / f"gt_{split}.jsonl" for split in SPLITS}
    truth = {split: load_jsonl(path) for split, path in paths.items()}
    for split, records in truth.items():
        ids = (root / "data/splits" / f"{split}.txt").read_text(encoding="utf-8-sig").split()
        if not ids or set(ids) != records.keys() or len(ids) != len(records):
            raise ValueError(f"Nhãn v0 khác danh sách ảnh ở {split}.")
        if any(Path(key).name != key or set(record["fields"]) != set(FIELDS) for key, record in records.items()):
            raise ValueError(f"Nhãn v0 có ID hoặc cấu trúc trường sai ở {split}.")
    if truth["val"].keys() & truth["test"].keys():
        raise ValueError("Val và test trùng ID.")
    return paths, truth


def tab_rows(book, name, required, optional=()):
    if name not in book.sheetnames:
        raise ValueError(f"Thiếu thẻ {name}.")
    rows = book[name].iter_rows()
    headers = [text(cell.value).strip().lower() for cell in next(rows, ())]
    if any(headers.count(key) != 1 for key in required) or any(headers.count(key) > 1 for key in optional):
        raise ValueError(f"Thiếu hoặc trùng cột ở {name}: {', '.join(required)}.")
    columns = {key: headers.index(key) for key in (*required, *optional) if key in headers}
    for line, row in enumerate(rows, 2):
        selected = {key: row[index] for key, index in columns.items() if index < len(row)}
        if any(cell.data_type == "f" for cell in selected.values()):
            raise ValueError(f"Ô công thức trong {name}, dòng {line}. Hãy nhập văn bản thuần.")
        values = {key: selected[key].value if key in selected else None for key in columns}
        if any(value is not None and value != "" for value in values.values()):
            yield values


def checked_key(row, truth):
    key, split = text(row["image_id"]).strip(), text(row["split"]).strip().lower()
    if split not in truth or key not in truth[split]:
        raise ValueError(f"ID không thuộc split đã khai báo: {split}/{key}.")
    return key, split


def proposal_rows(book, truth):
    from .gt_review_values import split_values, warnings_for

    proposals, missing, damaged, seen, codes = [], [], [], set(), Counter()
    for row in tab_rows(book, "kiem_tra_nhan", ("image_id", "split", "loi_nhan"), ("gia_tri_cuoi", "ghi_chu")):
        key, split = checked_key(row, truth)
        if key in seen:
            raise ValueError(f"Trùng ảnh trong bảng H1: {key}.")
        seen.add(key)
        code = text(row["loi_nhan"]).strip().upper()
        codes[split, code or "CHUA_DIEN"] += 1
        final, note = text(row.get("gia_tri_cuoi")), text(row.get("ghi_chu"))
        source = "gia_tri_cuoi" if final.strip() else "ghi_chu"
        raw = final if source == "gia_tri_cuoi" else note
        if code == "ANH_HONG":
            damaged.append((key, split, code, note, None))
            continue
        if code == "OK":
            continue
        if code not in VALID_LABEL_CODES or not raw.strip():
            reason = {"": "Chưa điền loi_nhan"}.get(code, "Thiếu giá trị sửa" if code in VALID_LABEL_CODES
                                                    else "Mã loi_nhan ngoài danh sách")
            missing.append((key, split, code, reason, source, raw, None))
            continue
        old = truth[split][key]["fields"]
        proposed = split_values(raw, old, code, final=source == "gia_tri_cuoi")
        by_field = Counter(field for field, _, _ in proposed)
        if not proposed:
            missing.append((key, split, code, "Thiếu giá trị sửa", source, raw, None))
        for field, value, reason in proposed:
            if field not in FIELDS or not value.strip() or by_field[field] > 1:
                missing.append((key, split, code, f"Chưa rõ đề xuất. {reason}", source, value or raw, None))
                continue
            flags = warnings_for(field, old[field], value)
            proposals.append((key, split, code, field, old[field], value, source, reason, " | ".join(flags),
                              None, None, None))
    for split, records in truth.items():
        for key in records:
            if key not in seen:
                missing.append((key, split, "", "Thiếu dòng trong bảng H1", "", "", None))
                codes[split, "THIEU_DONG_BANG"] += 1
    return proposals, missing, damaged, codes


def export_proposal(root, sheet, output):
    _, truth = load_truth(root)
    h1 = load_workbook(sheet, read_only=True, keep_links=False)
    try:
        proposals, missing, damaged, codes = proposal_rows(h1, truth)
    finally:
        h1.close()
    images = {}
    for key in dict.fromkeys(row[0] for row in [*proposals, *missing, *damaged]):
        try:
            images[key] = thumbnail_jpeg(root / "data/images_pre" / key)
        except (OSError, ValueError):
            print(f"CẢNH BÁO | Không đọc được ảnh nhúng: {key}", flush=True)
    book = Workbook()
    guide = book.active
    guide.title = "huong_dan"
    guide.column_dimensions["A"].width = 114
    for row, instruction in enumerate(GUIDE, 1):
        cell = guide.cell(row, 1, instruction)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.font = Font(name="Calibri", size=12)
        guide.row_dimensions[row].height = 31
    proposal = make_table(book, "de_xuat", PROPOSAL_COLUMNS, proposals, (35, 9, 16, 18, 44, 44, 17, 45, 38, 72, 12, 48),
                          "K", "OK,SUA,BO", images, image_header="anh_xem")
    # Định dạng cả cột trống để Excel giữ nguyên tiền, ngày và số 0 đầu khi người duyệt gõ.
    for column in ("E", "F", "L"):
        proposal.column_dimensions[column].number_format = "@"
        for row in range(2, proposal.max_row + 1):
            proposal[f"{column}{row}"].number_format = "@"
    make_table(book, "thieu_gia_tri", MISSING_COLUMNS, missing, (35, 9, 16, 55, 17, 57, 72), None, None, images)
    make_table(book, "anh_hong", DAMAGE_COLUMNS, damaged, (35, 9, 16, 60, 72), None, None, images)
    stream = BytesIO()
    book.save(stream)
    write_new(output, stream.getvalue())
    lines = [f"BAO CAO | Đề xuất {len(proposals)} trường | thiếu {len(missing)} dòng | ảnh hỏng {len(damaged)} | {output}"]
    lines.extend(f"{split} | " + ", ".join(f"{code}={n}" for (bucket, code), n in sorted(codes.items()) if bucket == split)
                 for split in SPLITS)
    lines.append("CẦN XÁC NHẬN – G4: chuyển bảng cho người duyệt trước khi áp dụng.")
    logs = make_run_dir(root / "logs", "gt_v1_de_xuat")
    write_new(logs / "bao_cao.md", ("\n".join(lines) + "\n").encode())
    print("\n".join(lines), flush=True)


def approvals(truth, rows, unresolved, *, required_test=()):
    issues, pending, changes = [], [], []
    seen = set()
    for row in unresolved:
        key, split = checked_key(row, truth)
        if split == "test":
            issues.append(f"test/{key} còn trong thieu_gia_tri")
    for row in rows:
        key, split = checked_key(row, truth)
        field = text(row["truong"]).strip().upper()
        status = text(row["dong_y"]).strip().upper()
        if field not in FIELDS or (key, field) in seen:
            raise ValueError(f"Trường không hợp lệ hoặc trùng ở {split}/{key}: {field}.")
        seen.add((key, field))
        old = truth[split][key]["fields"][field]
        if text(row["gia_tri_cu"]) != text(old):
            raise ValueError(f"Giá trị cũ khác v0 ở {split}/{key}/{field}.")
        if status == "BO" or (not status and split == "val"):
            continue
        if status not in {"OK", "SUA"}:
            issues.append(f"{split}/{key}/{field} chưa duyệt hoặc mã không hợp lệ")
            continue
        value = row["gia_tri_moi" if status == "OK" else "gia_tri_cuoi_duyet"]
        if not isinstance(value, str) or not value.strip():
            issues.append(f"{split}/{key}/{field} thiếu giá trị văn bản đã duyệt")
            continue
        new = None if value.strip().lower() == "null" else value
        if old != new:
            pending.append((split, key, field, old, new))
    issues.extend(f"test/{key}/{field} thiếu dòng đề xuất ban đầu. Dùng BO nếu giữ v0."
                  for key, field in sorted(set(required_test) - seen))
    if issues:
        raise ValueError("Bảng chưa thể áp dụng.\n" + "\n".join(issues))
    for split, key, field, old, new in pending:
        truth[split][key]["fields"][field] = new
        changes.append({"image_id": key, "truong": field, "cu": old, "moi": new})
    return changes


def image_conditions(book, test):
    if len(test) != 115:
        raise ValueError(f"Cần đúng 115 ảnh test để lập E3, hiện có {len(test)}.")
    result = {}
    for row in tab_rows(book, "dieu_kien_anh", ("image_id", "dieu_kien"), ("dieu_kien_phu", "ghi_chu")):
        key = text(row["image_id"]).strip()
        condition = text(row["dieu_kien"]).strip().upper()
        if key not in test or key in result:
            raise ValueError(f"ID sai hoặc trùng trong dieu_kien_anh: {key}.")
        if condition not in IMAGE_CODES.split(","):
            raise ValueError(f"Thiếu mã điều kiện hoặc mã sai cho ảnh {key}.")
        group = "PHAI_MUC+NHAU_GAP" if condition in {"PHAI_MUC", "NHAU_GAP"} else condition
        other = text(row.get("dieu_kien_phu")) or text(row.get("ghi_chu"))
        result[key] = {"image_id": key, "dieu_kien": condition, "dieu_kien_phu": other, "nhom_E3": group}
    if result.keys() != test.keys():
        missing = sorted(test.keys() - result.keys())
        raise ValueError(f"Thiếu {len(missing)} ảnh trong dieu_kien_anh: {', '.join(missing[:12])}.")
    return [result[key] for key in test]


def csv_bytes(columns, rows):
    with StringIO(newline="") as buffer:
        writer = csv.DictWriter(buffer, columns)
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8-sig")


def official_abc(root, *, legacy_c=False):
    paths = {**official_ab(root), "C": prediction_path(root, "C")}
    legacy = root / "logs/C_val_g8.json"
    receipts = [legacy]
    if legacy_c:
        paths["C"] = root / json.loads(legacy.read_text(encoding="utf-8"))["run"] / "C_val.jsonl"
    else:
        receipts.insert(0, root / "logs/C_v2_val_g8.json")
    if not paths["C"].is_file() or not any(
        receipt.is_file() and digest(paths["C"].read_bytes()) ==
        json.loads(receipt.read_text(encoding="utf-8"))["pred_sha256"] for receipt in receipts
    ):
        raise ValueError("Cần dự đoán C val chính thức trước khi so sánh.")
    result = {}
    for method, path in paths.items():
        result[method] = load_jsonl(path)
        validate_method(result[method], method)
    return result


def confirm_version(root, version, output):
    path = root / "logs/gt_version.json"
    content = (json.dumps(version, ensure_ascii=False, indent=2) + "\n").encode()
    if not path.is_file():
        write_new(path, content)
        return
    old = path.read_bytes()
    current = json.loads(old)
    if current == version:
        return
    if current["version"] != "gt_v0":
        raise ValueError("gt_version.json đã chốt một bản khác. CẦN XÁC NHẬN – G3 trước khi thay.")
    write_new(output / "backup_gt_version.json", old)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(content)
        staged = Path(stream.name)
    try:
        if path.read_bytes() != old:
            raise ValueError("Phiên bản GT vừa thay đổi trong lúc chạy.")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def apply(root, workbook, sheet, *, confirm_g3=False):
    originals, truth = load_truth(root)
    val_v0 = load_jsonl(originals["val"])
    h1 = load_workbook(sheet, read_only=True, keep_links=False)
    try:
        proposals, _, _, _ = proposal_rows(h1, truth)
        required_test = {(row[0], row[3]) for row in proposals if row[1] == "test"}
        conditions = image_conditions(h1, truth["test"])
    finally:
        h1.close()
    review = load_workbook(workbook, read_only=True, keep_links=False)
    try:
        rows = tab_rows(review, "de_xuat", ("image_id", "split", "truong", "gia_tri_cu", "gia_tri_moi",
                                           "dong_y", "gia_tri_cuoi_duyet"))
        unresolved = tab_rows(review, "thieu_gia_tri", ("image_id", "split"))
        changes = approvals(truth, rows, unresolved, required_test=required_test)
    finally:
        review.close()
    predictions = official_abc(root)
    comparisons = []
    for method, pred in predictions.items():
        for version, gt in (("gt_v0", val_v0), ("gt_v1", truth["val"])):
            scores = evaluate(gt, pred)
            comparisons.append({"gt_version": version, **metrics_row(method, scores),
                                "exact_match": scores["summary"]["exact_match"]})

    targets = {split: root / "data/gt" / f"gt_{split}_v1.jsonl" for split in SPLITS}
    artifacts = {}
    for split, target in targets.items():
        artifacts[target] = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                    for row in truth[split].values()).encode()
    condition_path = root / "data/gt/dieu_kien_test.csv"
    artifacts[condition_path] = csv_bytes(("image_id", "dieu_kien", "dieu_kien_phu", "nhom_E3"), conditions)
    for path, content in artifacts.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3: đã có nội dung khác ở {path}.")
    output = make_run_dir(root / "results/runs", "val_gt_v1")
    for path, content in artifacts.items():
        write_new(path, content)
    write_csv(output / "val_v0_vs_v1.csv", comparisons, exclusive=True)
    write_new(output / "changelog.csv", csv_bytes(("image_id", "truong", "cu", "moi"), changes))
    version = {"version": "gt_v1", "reviewed_by_h1": True, "changes": len(changes),
               "paths": {split: path.relative_to(root).as_posix() for split, path in targets.items()},
               "sha256": {split: digest(artifacts[path]) for split, path in targets.items()},
               "gt_v0_sha256": {split: digest(path.read_bytes()) for split, path in originals.items()},
               "dieu_kien_test_sha256": digest(artifacts[condition_path])}
    if confirm_g3:
        confirm_version(root, version, output)
    states = "Đã cập nhật gt_version.json." if confirm_g3 else "CẦN XÁC NHẬN – G3 trước khi cập nhật logs/gt_version.json."
    groups = Counter(row["nhom_E3"] for row in conditions)
    lines = [f"BAO CAO | gt_v1 | {len(changes)} trường sửa | {len(conditions)} điều kiện ảnh test.",
             "E3 | " + ", ".join(f"{group}={n}" for group, n in sorted(groups.items())),
             f"Changelog và so sánh A/B/C trên val: {output}", states]
    message = ("\n".join(lines) + "\n").encode()
    write_new(output / "bao_cao.md", message)
    write_new(root / "logs" / f"{output.name}.md", message)
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--sheet", type=Path, help="Bảng H1. Mặc định dùng bảng trong bản g4 đã duyệt.")
    parser.add_argument("--proposal", type=Path, help="Đường dẫn mới nếu cần xuất thêm một bản đề xuất.")
    parser.add_argument("--apply", type=Path, metavar="BANG_DA_DUYET")
    parser.add_argument("--confirm-g3", action="store_true")
    args = parser.parse_args()
    if args.confirm_g3 and not args.apply:
        parser.error("--confirm-g3 chỉ dùng cùng --apply.")
    root = args.drive_root
    sheet = root / (args.sheet or DEFAULT_SHEET)
    if args.apply:
        apply(root, root / args.apply, sheet, confirm_g3=args.confirm_g3)
    else:
        export_proposal(root, sheet, root / (args.proposal or PROPOSAL_NAME))


if __name__ == "__main__":
    main()
