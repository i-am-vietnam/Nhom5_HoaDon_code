"""Bảng buổi 2 từ dự đoán đã lưu và C23. Không chọn lại luật hoặc tham số."""
from datetime import date
from hashlib import sha256
import json
from statistics import mean, median
from uuid import uuid4

from . import eval_e4, phan_tich_c21
from .analyze_test import e3_scores, read_csv, table
from .config import FIELDS
from .evaluate import evaluate, paired_images
from .normalize_business import csv_content, export_contents, normalize
from .report_v21 import fmt
from .test_v21 import digest, publish
from .test_v22 import METHODS, SPLITS
from .v22_rules import DAY, MONEY, combine
from .v22_val import flag_stats, pct

COMBO = "v2.3 kết hợp"
NAMES = {"A": "v1.0 A", "B": "v1.0 B", "C": "v1.0 C", "C21": "v2.1", "C23": "v2.3"}
TITLES = {"test": "MC-OCR", "test_seen": "Cửa hàng đã thấy", "test_unseen": "Cửa hàng chưa thấy",
          "e4": "E4 · nhãn v2"}
SUMMARY = "results/bang_tong_hop_buoi2.md"
OLD_SUMMARY = "1a80510308851afaac8c22364ca863104c734fc42c950559b1eee7ace57c70a0"


def business_truth(split, truth):
    if split != "e4":
        return {k: normalize(r) for k, r in truth.items()}
    return {k: {attr: None if r["status"] == "unreadable_"+f.lower() else r[f]
                for attr, f in ((DAY, "TIMESTAMP"), (MONEY, "TOTAL_COST"))} for k, r in truth.items()}


def raw_metrics(split, method, truth, pred):
    if split == "e4":
        stats = eval_e4.summary(list(eval_e4.details(method, truth, pred)))
        raw = {key: None for key in ("macro_f1", "cer", *("f1_"+f for f in FIELDS),
                                     "receipt_accuracy", "eligible_receipts", "correct_receipts")}
        for field in FIELDS[:2]:
            # Chỉ hai cột văn bản E4 có chuỗi gốc. Giữ nguyên chữ hoa/thường khi tính F1.
            readable = {k: {"fields": dict.fromkeys(FIELDS) | {field: r[field]}}
                        for k, r in truth.items() if r["status"] != "unreadable_"+field.lower()}
            if readable:
                selected = {k: dict(pred[k], fields=dict.fromkeys(FIELDS) | {field: pred[k]["fields"][field]})
                            for k in readable}
                scores = evaluate(readable, selected)
                raw["f1_"+field] = next(r["f1"] for r in scores["per_field"] if r["field"] == field)
            for suffix in ("_cer", "_soft_pct"):
                raw[field+suffix] = stats[field+suffix]
    else:
        result = evaluate(truth, pred)
        raw = {key: result["summary"][key] for key in ("macro_f1", "cer", "receipt_accuracy",
                                                     "eligible_receipts", "correct_receipts")}
        for row in result["per_field"]:
            raw["f1_"+row["field"]] = row["f1"]
            if row["field"] in FIELDS[:2]:
                raw[row["field"]+"_cer"] = row["cer"]
        for row in result["supplemental"]:
            if row["field"] in FIELDS[:2]:
                value = row["soft_exact_match"]
                raw[row["field"]+"_soft_pct"] = 100*value if value is not None else None
    return raw


def comparison(split, method, truth, pred, raw, business, flags=None):
    paired_images(truth, business)
    if any(business[k]["raw"] != pred[k]["fields"] for k in truth):
        raise ValueError(f"{method} khác chuỗi thô ở {split}.")
    times = [r["latency_ms"] for r in pred.values() if r["latency_ms"] is not None] if flags is None else []
    row = dict(split=split, method=method, images=len(truth), errors=sum(bool(r["error"]) for r in pred.values()),
               **raw, latency_n=len(times), latency_mean_ms=mean(times) if times else None,
               latency_median_ms=median(times) if times else None)
    for attr in (DAY, MONEY):
        ok = [business[k][attr] == r[attr] for k, r in truth.items() if r[attr] is not None]
        row[attr+"_n"] = len(ok)
        row[attr+"_correct"] = sum(ok)
        row[attr+"_pct"] = pct(sum(ok), len(ok))
    for key in ("flagged_images", "image_pct", "flagged_fields", "wrong_fields", "tp",
                "precision_pct", "recall_pct"):
        row[key] = flags[key] if flags else None
    return row


def split_rows(split, truth, previous, current, saved, days, combined=None):
    target = business_truth(split, truth)
    # C21 là tên vị trí đầu vào trong hàm R3 đã khóa. Chỉ thay dữ liệu tại vị trí đó.
    if combined is None:
        combined = {k: combine({**previous[k], "C21": current[k]}, "R3", days[COMBO]) for k in truth}
    rows, cases = [], {}
    for method in (*METHODS, "C23"):
        pred = current if method == "C23" else {k: previous[k][method] for k in truth}
        raw = raw_metrics(split, method, truth, pred)
        business = {k: normalize(r) for k, r in pred.items()}
        rows.append(comparison(split, NAMES[method], target, pred, raw, business))
        if method in ("C21", "C23"):
            name, fused = ("v2.2", saved) if method == "C21" else (COMBO, combined)
            cases[name] = [(split, target[k], fused[k]) for k in truth]
            flags = list(flag_stats(cases[name], "R3", days[name], splits=(split,)))[-1]
            rows.append(comparison(split, name, target, pred, raw, fused, flags))
    return rows, cases, combined


def markdown(rows):
    lines = ["# Buổi 2 · So sánh các phiên bản", "",
             "A, B và C là ba phương pháp v1.0. Vòng 6 của v2.1 và vòng 4 của v2.3 được chọn trên hai tập xác thực.",
             "R3 giữ bốn chuỗi thô, chỉ thay giá trị ngày và tiền sau khi chấm. V2.2 dùng C21, bản kết hợp v2.3 dùng C23.",
             "Khớp mềm tính với CER ≤ 0,1. Tỷ lệ đúng ngày và tiền chỉ xét nhãn chuẩn hóa được. Đúng cả phiếu chỉ xét ảnh đủ bốn trường.",
             "Dấu — chỉ số không áp dụng hoặc chưa đo. Hai bản kết hợp dùng lại A/B nên không có phép đo độ trễ toàn quy trình.",
             "Thời gian là trung bình mỗi ảnh. A chạy CPU, B và Donut chạy T4. Xem trung vị và mẫu số trong bang_v23.csv."]
    for split in SPLITS:
        part = [r for r in rows if r["split"] == split]
        lines += ["", f"## {TITLES[split]} · {part[0]['images']} ảnh", ""]
        if split == "e4":
            lines += ["Sáu hóa đơn, mỗi hóa đơn có năm điều kiện. Loại riêng trường không đọc được. "
                      "Nhãn ngày và tiền đã chuẩn hóa nên không chấm F1, CER bốn trường hoặc đúng cả phiếu. "
                      "CER tên và địa chỉ bỏ qua hoa thường theo quy ước E4.", ""]
            keys, headers = ["SELLER_cer", "ADDRESS_cer"], ["CER tên", "CER địa chỉ"]
        else:
            keys, headers = ["macro_f1", "cer"], ["F1 vĩ mô", "CER"]
        lines += [table(["Bản", *headers, "Ngày (%)", "Tiền (%)", "Đúng cả phiếu", "ms/ảnh", "Ảnh có cờ"],
                        [[r["method"], *(fmt(r[k]) for k in keys), fmt(r[DAY+"_pct"], 2), fmt(r[MONEY+"_pct"], 2),
                          f"{r['correct_receipts']}/{r['eligible_receipts']}" if r["eligible_receipts"] else "—",
                          fmt(r["latency_mean_ms"], 1), r["flagged_images"]] for r in part]), ""]
        fields = FIELDS if split != "e4" else FIELDS[:2]
        lines.append(table(["Bản", *("F1 "+f for f in fields), "Mềm tên (%)", "Mềm địa chỉ (%)"],
                           [[r["method"], *(fmt(r["f1_"+f]) for f in fields), fmt(r["SELLER_soft_pct"], 2),
                             fmt(r["ADDRESS_soft_pct"], 2)] for r in part]))
    lines += ["", "## Phân tích bổ sung", "",
              "Xem phan_tich_c23.md để đối chiếu lặp từ, bỏ trống và đúng giá trị nhưng sai chuỗi trên MC-OCR. "
              "E3 theo điều kiện ảnh nằm trong e3_c23.csv. Chi tiết cờ của R3 nằm trong co_v23_test.csv.",
              "V2.1 đã học một ảnh báo cáo két tiền. V2.3 tiếp tục từ trọng số đó và loại ảnh này khi học tiếp. "
              "Trong E4, Long Châu thuộc nhóm cửa hàng đã thấy. Các phiên bản dùng lại cùng tập kiểm thử."]
    return ("\n".join(lines)+"\n").encode()


def publish_summary(root, data):
    path = root/SUMMARY
    old = path.read_bytes()
    if old == data:
        return
    if sha256(old).hexdigest() != OLD_SUMMARY:
        raise ValueError("Báo cáo buổi 2 đã được sửa ngoài lượt này. Giữ nguyên bản đó.")
    publish(root/"results/bang_tong_hop_buoi2_truoc_v23.md", old)
    tmp = path.with_name(path.name+"."+uuid4().hex+".part")
    publish(tmp, data)
    if path.read_bytes() != old:
        raise ValueError("Báo cáo vừa thay đổi.")
    tmp.replace(path)


def report(root, groups, previous, pred, today):
    old = json.loads((root/"logs/test_v2.2_done.json").read_bytes())
    days = {"v2.2": date.fromisoformat(old["day"]), COMBO: today}
    cases = {name: [] for name in days}
    rows, files, conditions = [], {}, []
    for split in SPLITS:
        saved = json.loads((root/f"exports/v22_{split}.json").read_bytes())
        by_id = {r["image_id"]: r for r in saved}
        if len(by_id) != len(saved):
            raise ValueError("Trùng mã v2.2.")
        part, flags, fused = split_rows(split, groups[split], previous[split], pred[split], by_id, days)
        rows.extend(part)
        for name in days:
            cases[name].extend(flags[name])
        if split == "e4":
            for condition in eval_e4.CONDITIONS:
                subset = {k: r for k, r in groups[split].items() if r["condition"] == condition}
                if not subset:
                    continue
                selected = {k: pred[split][k] for k in subset}
                baseline = {k: by_id[k] for k in subset}
                detail, _, _ = split_rows(split, subset, previous[split], selected, baseline, days,
                                          combined={k: fused[k] for k in subset})
                conditions.extend(dict(condition=condition, **row) for row in detail)
        files.update(export_contents(root/f"exports/v23_{split}", list(fused.values())))
        files.update(export_contents(root/f"exports/C23_{split}", [normalize(r) for r in pred[split].values()]))
    warnings = [dict(method=name, **r) for name in days
                for r in flag_stats(cases[name], "R3", days[name], splits=(*SPLITS, "chung"))]
    mc = groups["test"]
    models = {m: {k: previous["test"][k][m] for k in mc} for m in ("C", "C21")}
    models["C23"] = pred["test"]
    analysis = [r for m, predictions in models.items() for r in phan_tich_c21.analyze(m, mc, predictions)]
    e3 = e3_scores(mc, models, read_csv(root/"data/gt/dieu_kien_test.csv"))
    for name, output in [("bang_v23", rows), ("co_v23_test", warnings), ("phan_tich_c23", analysis),
                         ("e3_c23", e3), ("e4_dieu_kien_v23", conditions)]:
        files[root/f"results/{name}.csv"] = csv_content(output)
    files[root/"results/phan_tich_c23.md"] = phan_tich_c21.markdown(analysis).encode()
    for path, content in files.items():
        publish(path, content)
    publish_summary(root, markdown(rows))
    return {p.relative_to(root).as_posix(): digest(p) for p in [*files, root/SUMMARY]}
