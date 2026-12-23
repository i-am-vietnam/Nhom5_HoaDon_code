"""Báo cáo C24 từ các dự đoán đã lưu, không nạp mô hình."""
from collections import Counter
from statistics import mean

from . import eval_e4
from .analyze_test import e3_scores, read_csv, table
from .config import FIELDS
from .evaluate import evaluate
from .normalize_business import csv_content, export_contents, normalize
from .phan_loai_loi_khop import GROUPS, classify
from .report_v21 import fmt
from .report_v23 import TITLES, business_truth, comparison, raw_metrics
from .test_v21 import digest, publish
from .test_v22 import SPLITS
from .v22_rules import combine
from .v22_val import flag_stats

COMBO = "v2.4 kết hợp"
BASES = ("C", "C21", "C23")
SUMMARY = "results/bang_tong_hop_buoi2_v24.md"


def breakdown(truth, pred):
    result = evaluate(truth, pred)
    counts, errors = Counter(), []
    for r in result["detail"]:
        group = classify(r["gt"], r["pred"])
        if group:
            counts[group, r["field"]] += 1
            errors.append(dict(image_id=r["image_id"], truong=r["field"], nhom=group,
                               gt=r["gt"], pred=r["pred"]))
    if counts.total() != result["summary"]["fn"]:
        raise ValueError("Số lỗi C24 khác FN.")
    rows = []
    for group in GROUPS:
        values = {f: counts[group, f] for f in FIELDS}
        rows.append(dict(nhom=group, **values, tong=sum(values.values())))
    def ceiling(s, bonus):
        denom = 2*s["tp"]+s["fp"]+s["fn"]
        return 2*(s["tp"]+bonus)/denom if denom else 0.
    fields = {s["field"]: ceiling(s, sum(counts[g, s["field"]] for g in GROUPS[:3]))
              for s in result["per_field"]}
    bonus = sum(r["tong"] for r in rows[:3])
    summary = result["summary"]
    stats = dict(errors=len(errors), bonus=bonus, macro_f1=summary["macro_f1"],
                 ceiling_macro=mean(fields.values()), micro_f1=summary["micro_f1"],
                 ceiling_micro=ceiling(summary, bonus), **fields)
    return rows, errors, stats


def compare(split, truth, models, fused, day):
    target = business_truth(split, truth)
    cases = [(split, target[k], fused[k]) for k in truth]
    flags = list(flag_stats(cases, "R3", day, splits=(split,)))[-1]
    rows = []
    for method, pred in models.items():
        raw = raw_metrics(split, method, truth, pred)
        business = {k: normalize(r) for k, r in pred.items()}
        rows.append(comparison(split, method, target, pred, raw, business))
        if method == "C24":
            rows.append(comparison(split, COMBO, target, pred, raw, fused, flags))
    return rows, cases


def markdown(rows, e3, e4, warnings, counts, stats):
    lines = ["# So sánh Donut và R3 sau khi khóa v2.4", "",
             "C dùng v1.0, C21 dùng vòng 6, C23 dùng vòng 4 và C24 dùng vòng 3. "
             "R3 giữ văn bản C24 và kết hợp ngày, tiền với A/B đã lưu.",
             "Hai bộ nhãn MC-OCR dùng cùng dự đoán. Chỉ tính đúng cả phiếu khi đủ bốn trường. "
             "Khớp mềm dùng CER ≤ 0,1. Ngày và tiền chỉ xét nhãn chuẩn hóa được.",
             "Độ trễ trung bình đo trên T4. Không đo lại thời gian toàn bộ R3. "
             "E4 dùng nhãn v2, loại riêng trường không đọc được và bỏ qua hoa thường khi tính CER tên, địa chỉ."]
    for split, title in TITLES.items():
        for label in (("gt_v1", "gt_v2") if split=="test" else ("E4 v2" if split=="e4" else "gt_moi_v1",)):
            part = [r for r in rows if r["split"]==split and r["labels"]==label]
            lines += ["", f"## {title} ({label}, {part[0]['images']} ảnh)", ""]
            keys = ["SELLER_cer", "ADDRESS_cer"] if split=="e4" else ["macro_f1", "cer"]
            headers = ["CER tên", "CER địa chỉ"] if split=="e4" else ["Macro F1", "CER"]
            lines += [table(["Bản", *headers, "Ngày (%)", "Tiền (%)", "Đúng cả phiếu", "ms/ảnh"],
                       [[r["method"], *(fmt(r[k]) for k in keys), fmt(r["date_pct"], 2),
                         fmt(r["total_cost_vnd_pct"], 2),
                         f"{r['correct_receipts']}/{r['eligible_receipts']}" if r["eligible_receipts"] else "—",
                         fmt(r["latency_mean_ms"], 1)] for r in part]), ""]
            fields = FIELDS[:2] if split=="e4" else FIELDS
            lines.append(table(["Bản", *("F1 "+f for f in fields), "Mềm tên (%)", "Mềm địa chỉ (%)"],
                         [[r["method"], *(fmt(r["f1_"+f]) for f in fields), fmt(r["SELLER_soft_pct"], 2),
                           fmt(r["ADDRESS_soft_pct"], 2)] for r in part]))
    lines += ["", "## E3 theo điều kiện ảnh", "",
              table(["Nhãn", "Nhóm", "Ảnh", "Bản", "Macro F1"],
                    [[r["labels"], r["nhom_E3"], r["so_anh"], r["method"], fmt(r["macro_f1"])] for r in e3]),
              "", "## E4 theo điều kiện chụp", "",
              table(["Điều kiện", "Bản", "CER tên", "CER địa chỉ", "Ngày (%)", "Tiền (%)"],
                    [[r["condition"], r["method"], fmt(r["SELLER_cer"]), fmt(r["ADDRESS_cer"]),
                      fmt(r["date_pct"], 2), fmt(r["total_cost_vnd_pct"], 2)] for r in e4]),
              "", "## Cờ R3 trên 225 ảnh", "",
              "Mỗi dòng tổng hợp dùng một phiên bản nhãn MC-OCR. Precision và recall tính theo trường ngày, tiền có nhãn.",
              "", table(["Nhãn MC", "Cờ", "Ảnh có cờ", "Tỷ lệ (%)", "Precision (%)", "Recall (%)"],
                        [[r["labels"], r["flag"], r["flagged_images"], fmt(r["image_pct"], 2),
                          fmt(r["precision_pct"], 2), fmt(r["recall_pct"], 2)] for r in warnings if r["split"]=="chung"]),
              "", "## Lỗi C24 trên gt_v1", "", table(list(counts[0]), [r.values() for r in counts]), "",
              f"Nếu tính đúng {stats['bonus']} lỗi thuộc ba nhóm đầu, macro F1 tăng từ {fmt(stats['macro_f1'])} "
              f"lên {fmt(stats['ceiling_macro'])}. Đây là giả định chẩn đoán. Điểm chính thức giữ nguyên."]
    return ("\n".join(lines)+"\n").encode()


def report(root, groups, gt2, previous, pred, today):
    rows, e3, e4, warnings, files = [], [], [], [], {}
    cases = {"gt_v1": [], "gt_v2": []}
    for split in SPLITS:
        truth = groups[split]
        models = {m: {k: previous[split][k][m] for k in truth} for m in BASES}
        models["C24"] = pred[split]
        fused = {k: combine({**previous[split][k], "C21": pred[split][k]}, "R3", today) for k in truth}
        files.update(export_contents(root/f"exports/v24_{split}", list(fused.values())))
        files.update(export_contents(root/f"exports/C24_{split}", [normalize(r) for r in pred[split].values()]))
        if split == "test":
            conditions = read_csv(root/"data/gt/dieu_kien_test.csv")
            for label, gt in (("gt_v1", truth), ("gt_v2", gt2)):
                detail, part = compare(split, gt, models, fused, today)
                rows.extend(dict(labels=label, **r) for r in detail)
                cases[label].extend(part)
                e3.extend(dict(labels=label, **r) for r in e3_scores(gt, models, conditions))
        else:
            detail, part = compare(split, truth, models, fused, today)
            rows.extend(dict(labels="E4 v2" if split=="e4" else "gt_moi_v1", **r) for r in detail)
            for items in cases.values():
                items.extend(part)
        if split == "e4":
            for condition in eval_e4.CONDITIONS:
                subset = {k:r for k,r in truth.items() if r["condition"]==condition}
                if not subset:
                    continue
                selected = {m:{k:p[k] for k in subset} for m,p in models.items()}
                detail, _ = compare(split, subset, selected, {k:fused[k] for k in subset}, today)
                e4.extend(dict(condition=condition, **r) for r in detail)
    for label, items in cases.items():
        if len(items) != 225:
            raise ValueError("Cần 225 ảnh cho cờ R3.")
        warnings.extend(dict(labels=label, **r) for r in flag_stats(items, "R3", today, splits=(*SPLITS,"chung")))
    counts, errors, stats = breakdown(groups["test"], pred["test"])
    for name, data in [("bang_v24", rows), ("co_v24_test", warnings), ("e3_c24", e3),
                       ("e4_dieu_kien_v24", e4), ("nhom_loi_c24", counts), ("f1_tran_c24", [stats])]:
        files[root/f"results/{name}.csv"] = csv_content(data)
    files[root/"results/phan_loai_loi_c24.csv"] = csv_content(errors) if errors else "image_id,truong,nhom,gt,pred\r\n".encode("utf-8-sig")
    files[root/SUMMARY] = markdown(rows, e3, e4, warnings, counts, stats)
    for path, content in files.items():
        publish(path, content)
    return {p.relative_to(root).as_posix(): digest(p) for p in files}
