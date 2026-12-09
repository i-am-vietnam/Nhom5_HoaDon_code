"""Đọc bảng H1, tạo ứng viên gt_v1 và chấm lại A/B trên val."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from openpyxl import load_workbook

from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl, make_run_dir, score_files
from .export_sheets import LABEL_CODES
from .method_a_ppocr import save_rows
from .official_val import METHODS, approved_predictions, digest
from .prepare_data import write_new

SPLITS = ("val", "test")
ASSIGNMENT = re.compile(rf"({'|'.join(FIELDS)})\s*[:=]\s*(.+)", re.IGNORECASE)


def corrections(code, note):
    if code == "OK":
        return {}
    if code == "ANH_HONG" and isinstance(note, str) and note.strip().upper() == "GIU_NGUYEN":
        return {}
    changes = {}
    for line in note.splitlines() if isinstance(note, str) else ():
        if not line.strip():
            continue
        match = ASSIGNMENT.fullmatch(line.strip())
        if not match or match[1].upper() in changes:
            raise ValueError("mỗi dòng cần ghi một trường và toàn bộ giá trị đúng, không lặp trường")
        field, value = match[1].upper(), match[2].strip()
        changes[field] = None if value.lower() == "null" else value
    if not changes:
        raise ValueError("thiếu giá trị sửa trong ghi_chu")
    return changes


def read_review(path, truth):
    counts = {split: Counter(dict.fromkeys(LABEL_CODES.split(",") + ["CHUA_DIEN"], 0)) for split in SPLITS}
    issues, audit, seen = [], [], set()
    workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        rows = workbook["kiem_tra_nhan"].values
        headers = next(rows, ())
        required = ("image_id", "split", "loi_nhan", "ghi_chu")
        if any(headers.count(name) != 1 for name in required):
            raise ValueError(f"Thiếu hoặc trùng cột yêu cầu: {', '.join(required)}.")
        columns = [headers.index(name) for name in required]
        for line, row in enumerate(rows, 2):
            image_id, split, code, note = (row[index] for index in columns)
            if all(value is None for value in (image_id, split, code, note)):
                continue
            if split not in truth or image_id not in truth[split] or (split, image_id) in seen:
                issues.append(f"Dòng {line}: ID hoặc split sai hay trùng.")
                continue
            seen.add((split, image_id))
            code = str(code).strip().upper() if code is not None else "CHUA_DIEN"
            if code not in counts[split] or code == "CHUA_DIEN":
                counts[split][code if code == "CHUA_DIEN" else "MA_SAI"] += 1
                issues.append(f"Dòng {line}, {split}/{image_id}: mã loi_nhan thiếu hoặc sai.")
                continue
            counts[split][code] += 1
            try:
                updates = corrections(code, note)
            except ValueError as exc:
                issues.append(f"Dòng {line}, {split}/{image_id}: {exc}.")
                continue
            fields = truth[split][image_id]["fields"]
            for field, value in updates.items():
                if fields[field] != value:
                    audit.append({"split": split, "image_id": image_id, "loi_nhan": code, "field": field,
                                  "before": fields[field], "after": value})
                    fields[field] = value
        for split in SPLITS:
            missing = [key for key in truth[split] if (split, key) not in seen]
            if missing:
                issues.append(f"{split} thiếu {len(missing)} ảnh: {', '.join(missing)}")
    finally:
        workbook.close()
    return counts, audit, issues


def write_report(root, directory, lines):
    message = "\n".join(("=== BAO CAO ===", *lines, f"Chi tiết: {directory}")) + "\n"
    write_new(directory / "bao_cao.md", message.encode())
    write_new(root / "logs" / f"{directory.name}.md", message.encode())
    print(message, end="", flush=True)


def promote(root, directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != "gt_v1_candidate" or not (directory / "bao_cao.md").is_file():
        raise ValueError("Cần một ứng viên gt_v1 đã chấm xong.")
    version_path = root / "logs/gt_version.json"
    version = json.loads(version_path.read_text(encoding="utf-8"))
    approved = {"version": "gt_v1", "revision": str(directory), "reviewed_by_h1": True,
                "sha256": manifest["candidate_sha256"]}
    if version["version"] != "gt_v0" and version != approved:
        raise ValueError("GT không phải gt_v0 hoặc bản gt_v1 đã duyệt này.")
    updates = []
    for split in SPLITS:
        target = root / "data/gt" / f"gt_{split}.jsonl"
        before, after = target.read_bytes(), (directory / target.name).read_bytes()
        if (digest(after) != approved["sha256"][split]
                or digest(before) not in (manifest["original_sha256"][split], approved["sha256"][split])):
            raise ValueError(f"SHA-256 thay đổi ở {target}. Dừng G3.")
        updates.append((target, before, after))
    updates.append((version_path, version_path.read_bytes(),
                    (json.dumps(approved, ensure_ascii=False, indent=2) + "\n").encode()))
    for target, before, after in updates:
        if before == after:
            continue
        write_new(directory / "backup_before_g3" / target.name, before)
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary.write(after)
        path = Path(temporary.name)
        try:
            if target.read_bytes() != before:
                raise FileExistsError(f"Tệp vừa thay đổi: {target}.")
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
    print(f"BAO CAO | Đã công bố gt_v1 | {version_path}", flush=True)


def run(root, workbook):
    originals = {split: root / "data/gt" / f"gt_{split}.jsonl" for split in SPLITS}
    truth = {split: load_jsonl(path) for split, path in originals.items()}
    baseline = {split: digest(path.read_bytes()) for split, path in originals.items()}
    for split in SPLITS:
        ids = (root / "data/splits" / f"{split}.txt").read_text(encoding="utf-8-sig").split()
        if not ids or list(truth[split]) != ids:
            raise ValueError(f"GT {split} khác danh sách chia tập.")
    counts, audit, issues = read_review(workbook, truth)
    directory = make_run_dir(root / "revisions", "gt_v1")
    lines = [f"{split}: " + ", ".join(f"{code}={n}" for code, n in counts[split].items()) for split in SPLITS]
    save_rows(directory / "sua_nhan.jsonl", audit)
    if issues:
        write_report(root, directory, [*lines, f"Cần làm rõ {len(issues)} mục trước khi tạo gt_v1.", *issues])
        raise ValueError("Bảng H1 còn mục chưa rõ hoặc chưa kiểm tra.")
    predictions = approved_predictions(root)
    for split in SPLITS:
        save_rows(directory / f"gt_{split}.jsonl", truth[split].values())
    manifest = {"version": "gt_v1_candidate", "workbook": str(workbook), "workbook_sha256": digest(workbook.read_bytes()),
                "original_sha256": baseline, "changes": len(audit),
                "candidate_sha256": {split: digest((directory / f"gt_{split}.jsonl").read_bytes()) for split in SPLITS}}
    write_new(directory / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    for method in METHODS:
        output, scores = score_files(method, "val", directory / "gt_val.jsonl", predictions[method], root / "results/runs")
        summary = scores["summary"]
        lines.append(f"{method} val: macro F1={summary['macro_f1']:.4f}, CER={summary['cer']} | {output}")
    write_report(root, directory, [*lines, f"Đã sửa {len(audit)} trường trong ứng viên gt_v1.",
                                   "CẦN XÁC NHẬN – G3 trước khi đưa vào data/gt/."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--sheet", type=Path, help="Tệp .xlsx đã điền, mặc định sheets/kiem_tra_nhan.xlsx.")
    parser.add_argument("--promote", type=Path, help="Thư mục ứng viên gt_v1 đã được leader duyệt ở G3.")
    parser.add_argument("--confirm-g3", action="store_true")
    args = parser.parse_args()
    if args.confirm_g3 != (args.promote is not None):
        parser.error("CẦN XÁC NHẬN – G3: truyền cả --promote và --confirm-g3 để công bố.")
    if args.promote:
        promote(args.drive_root, args.promote)
    else:
        run(args.drive_root, args.sheet or args.drive_root / "sheets/kiem_tra_nhan.xlsx")


if __name__ == "__main__":
    main()
