"""10.7a – Phân tích khớp tuyệt đối từ ba dự đoán MC-OCR đã lưu."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import unicodedata

if __package__:
    from .prepare_data import EXPECTED_LABELS, points, polygons_from, tokens
    from .evaluate import DRIVE_ROOT, FIELDS, clean, evaluate, load_jsonl, validate_method
else:
    from prepare_data import EXPECTED_LABELS, points, polygons_from, tokens
    from evaluate import DRIVE_ROOT, FIELDS, clean, evaluate, load_jsonl, validate_method

GROUPS = ("THU_TU_DONG", "DAU_CAU_KHOANG_TRANG", "HOA_THUONG_DAU_THANH",
          "THIEU_THUA_TU_KHOA", "NOI_DUNG", "BO_TRONG")
STEM = "phan_loai_loi_khop"


def compact(text):
    return "".join(text.split()).translate(str.maketrans("", "", ".,:;-/()"))


def strip_tones(text):
    # Giữ ă, â, ê, ô, ơ, ư và đ.
    return unicodedata.normalize("NFD", text.lower()).translate(
        str.maketrans("", "", "\u0300\u0301\u0303\u0309\u0323"))


def classify(gt, pred):
    """Đầu vào đã qua clean của bộ chấm."""
    if gt is None or gt == pred:
        return None
    if pred is None:
        return GROUPS[5]
    if Counter(gt.split()) == Counter(pred.split()):
        return GROUPS[0]
    a, b = compact(gt), compact(pred)
    if a == b:
        return GROUPS[1]
    if strip_tones(a) == strip_tones(b):
        return GROUPS[2]
    if gt in pred or pred in gt:
        return GROUPS[3]
    return GROUPS[4]


def original_boxes(path, keys):
    boxes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["img_id"].strip()
            if key not in keys:
                continue
            if key in boxes:
                raise ValueError(f"Trùng nhãn gốc {key}")
            boxes[key] = [
                dict(label=EXPECTED_LABELS[str(poly["category_id"])],
                     text=text.strip(), polygon=points(poly))
                for poly, text in zip(polygons_from(row["anno_polygons"]),
                                      tokens(row["anno_texts"]), strict=True)
            ]
    if keys - boxes.keys():
        raise ValueError(f"Thiếu polygon gốc {keys - boxes.keys()}")
    return boxes


def geometry(boxes, gt, pred):
    if len(boxes) != 2:
        return None, "Số hộp khác 2"
    parts = []
    for box in boxes:
        xs, ys = zip(*box["polygon"])
        parts.append(((min(xs)+max(xs))/2, min(ys), max(ys), box["text"]))
    left, right = sorted(parts, key=lambda p: p[0])
    height = min(p[2]-p[1] for p in parts)
    if height <= 0:
        return None, "Hộp suy biến"
    overlap = max(0, min(left[2], right[2])-max(left[1], right[1])) / height
    if left[0] == right[0] or left[1]+left[2] <= right[1]+right[2]:
        return overlap, "Tâm y không đảo trái phải"
    xy = clean(left[3]+" "+right[3])
    yx = clean(right[3]+" "+left[3])
    if (gt, pred) == (yx, xy):
        return overlap, "GT theo y"
    if (gt, pred) == (xy, yx):
        return overlap, "Pred theo y"
    return overlap, "Chuỗi khác văn bản hộp"


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", r"\|") for v in values) + " |"
    return [line(headers), line(["---"]*len(headers)), *map(line, rows), ""]


def analyze(root):
    gt = load_jsonl(root/"data/gt/gt_test_v1.jsonl")
    if len(gt) != 115:
        raise ValueError("Cần đủ 115 ảnh MC-OCR test gt_v1")
    errors, counts, scores, checks = [], [], [], []
    for method in ("C23", "C21", "C"):
        pred = load_jsonl(root/f"preds/{method}_test.jsonl")
        validate_method(pred, method)
        result = evaluate(gt, pred)
        freq = Counter()
        for row in result["detail"]:
            key, field, a, b = (row[k] for k in ("image_id", "field", "gt", "pred"))
            group = classify(a, b)
            if not group:
                continue
            errors.append((key, field, group, a, b, method))
            freq[group, field] += 1
        for group in GROUPS:
            values = [freq[group, f] for f in FIELDS]
            counts.append([method, group, *values, sum(values)])
        summary = result["summary"]
        if freq.total() != summary["fn"]:
            raise ValueError("Tổng lỗi khác FN")
        bonus = Counter()
        for field in FIELDS:
            bonus[field] = sum(freq[g, field] for g in GROUPS[:3])
        # Chuyển mỗi FP + FN thành TP. Mẫu số F1 giữ nguyên.
        ceiling = []
        for s in result["per_field"]:
            denom = 2*s["tp"] + s["fp"] + s["fn"]
            ceiling.append(2*(s["tp"]+bonus[s["field"]])/denom if denom else 0)
        micro = 2*(summary["tp"]+bonus.total())/(2*summary["tp"]+summary["fp"]+summary["fn"])
        scores.append([method, summary["gt_fields"], freq.total(), bonus.total(),
                       *[f"{v:.6f}" for v in (summary["macro_f1"], sum(ceiling)/len(FIELDS),
                                               summary["micro_f1"], micro, *ceiling)]])
    order = [r for r in errors if r[2] == GROUPS[0]]
    raw = original_boxes(root/"data/raw/mcocr_train_df.csv", {r[0] for r in order})
    for key, field, _, a, b, method in order:
        boxes = [t for t in raw[key] if t["label"] == field]
        checks.append((method, key, field, *geometry(boxes, a, b)))
    md = ["# Lỗi khớp tuyệt đối trên 115 ảnh MC-OCR test · gt_v1", "",
          "C là v1.0. Mỗi lỗi có nhãn chỉ thuộc một nhóm. Chuỗi dùng clean của bộ chấm.",
          "So token giữ số lần lặp. Nhóm 2 bỏ khoảng trắng và `.,:;-/()`. Nhóm 3 thêm lower và bỏ năm dấu thanh.",
          "Nhóm 4 xét chứa nguyên chuỗi sau clean. Tên nhóm mô tả quy tắc, chưa xác nhận nguyên nhân.", "",
          *table(["Bản", "Nhóm", *FIELDS, "Tổng"], counts),
          "## F1 trần chỉ dùng chẩn đoán", "",
          "Giả định nhóm 1–3 đều đúng. Mỗi ca tăng một TP và giảm một FP, một FN. Giữ FP ở trường thiếu nhãn.",
          "Bốn cột cuối là F1 trần từng trường. Điểm chính thức giữ nguyên.", "",
          *table(["Bản", "Có GT", "Sai", "Nhóm 1–3", "Macro", "Trần macro", "Micro", "Trần micro", *FIELDS], scores),
          "## Đối chiếu polygon gốc trong mcocr_train_df.csv với chuỗi gt_v1", "",
          "Dùng biên min/max của polygon. Chia phần giao dọc cho chiều cao nhỏ hơn. "
          "Chỉ đếm khi cả hai chuỗi khớp hai cách ghép khác nhau theo tâm y và từ trái sang phải. "
          "Đây là dấu hiệu hình học, không chứng minh thuật toán đã sắp theo y.", ""]
    for method in ("C23", "C21", "C"):
        items = [r for r in checks if r[0] == method]
        same = [r for r in items if r[3] is not None and r[3] >= .5]
        md.append(f"- {method} có {len(same)}/{len(items)} ca cùng hàng. "
                  f"GT theo y {sum(r[4]=='GT theo y' for r in same)}, "
                  f"pred theo y {sum(r[4]=='Pred theo y' for r in same)}.")
    md += ["", *table(["Bản", "Ảnh", "Trường", "Giao dọc", "Đối chiếu"],
                      [(m, k, f, "—" if v is None else f"{v:.2%}", note)
                       for m, k, f, v, note in checks])]
    for group in GROUPS:
        examples = [r for r in errors if r[2] == group][:10]
        md += [f"## {group} · {len(examples)} ví dụ", "",
               *table(["Bản", "Ảnh", "Trường", "GT", "Pred"],
                      [(m, k, f, a, b or "∅") for k, f, _, a, b, m in examples])]
    return errors, "\n".join(md)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    args = parser.parse_args(argv)
    errors, report = analyze(args.root)
    dest = args.root/"results"
    dest.mkdir(exist_ok=True)
    csv_path, md_path = (dest/(STEM+ext) for ext in (".csv", ".md"))
    if csv_path.exists() or md_path.exists():
        raise FileExistsError("Đã có báo cáo, không ghi đè.")
    with csv_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "trường", "nhóm", "gt", "pred", "phiên_bản"])
        writer.writerows(errors)
    with md_path.open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(report)


if __name__ == "__main__":
    main()
