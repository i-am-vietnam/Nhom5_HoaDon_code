"""Bảng buổi 2. Đọc nguyên các chỉ số v1.0 đã công bố."""
import csv
from io import StringIO

from . import eval_e4
from .config import FIELDS
from .eval_moi_v10 import scores
from .evaluate import evaluate


def read(root, name):
    with (root/f"results/{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mc_table(root, truth, pred):
    fields = {(r["method"], r["field"]): r["f1"] for r in read(root, "bang_tung_truong")}
    values = {(r["phuong_phap"], r["truong"]): r for r in read(root, "dung_gia_tri_nghiep_vu")}
    keys = ("receipt_accuracy", "eligible_receipts", "correct_receipts", "latency_mean_ms", "latency_median_ms")
    rows = []
    for r in read(root, "bang_chinh"):
        m = r["method"]
        row = dict(split="test", method=m, images=r["images"], errors=r["images_with_error"],
                   macro_f1=r["macro_f1"], cer=r["cer"])
        row.update({"f1_"+f: fields[m, f] for f in FIELDS})
        for attr in ("date", "total_cost_vnd"):
            v = values[m, attr]
            row[attr+"_n"] = v["gt_chuan_hoa_duoc"]
            row[attr+"_pct"] = 100*float(v["ty_le_dung"])
        row.update({k: r[k] for k in keys})
        row["device"] = r["device"]
        rows.append(row)
    new = scores("test", "C21", truth, pred)
    summary = evaluate(truth, pred)["summary"]
    new.update({k: summary[k] for k in keys})
    new["device"] = "Tesla T4"
    return rows+[new]


def fmt(value, digits=4):
    return "—" if value in (None, "") else f"{float(value):.{digits}f}".replace(".", ",")


def slide(mc, new, totals, conditions):
    lines = ["# Buổi 2 · So sánh bốn phương pháp",
             "A, B, C dùng v1.0. C21 dùng Donut v2.1 vòng 6. F1 và CER chấm trước chuẩn hóa.",
             "", "| Tập | Mô hình | F1 vĩ mô | CER | Đúng ngày (%) | Đúng tiền (%) | Đúng cả phiếu | ms/ảnh |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    names = {"test": "MC-OCR", "test_seen": "Đã thấy", "test_unseen": "Chưa thấy"}
    for r in mc+new:
        receipt = f"{r['correct_receipts']}/{r['eligible_receipts']}" if "eligible_receipts" in r else "—"
        lines.append(f"| {names[r['split']]} ({r['images']}) | {r['method']} | {fmt(r['macro_f1'])} | "
                     f"{fmt(r['cer'])} | {fmt(r['date_pct'], 1)} | {fmt(r['total_cost_vnd_pct'], 1)} | "
                     f"{receipt} | {fmt(r.get('latency_mean_ms'), 0)} |")
    lines += ["", "A chạy CPU, B và hai bản Donut chạy T4. Ngày và tiền tính trên nhãn chuẩn hóa được.",
              "", "## E4 · 6 hóa đơn × 5 điều kiện",
              "| Mô hình | CER cửa hàng | CER địa chỉ | Đúng ngày (%) | Đúng tiền (%) |",
              "|---|---:|---:|---:|---:|"]
    for r in totals:
        lines.append(f"| {r['method']} | {fmt(r['SELLER_cer'])} | {fmt(r['ADDRESS_cer'])} | "
                     f"{fmt(r['TIMESTAMP_pct'], 1)} | {fmt(r['TOTAL_COST_pct'], 1)} |")
    labels = dict(ro="rõ", nghieng="nghiêng", bong="bóng", loa="lóa", nhau="nhàu")
    lines += ["", "C21 đúng ngày / tiền (%) theo điều kiện E4", "",
              " · ".join(f"{labels[r['condition']]} {fmt(r['TIMESTAMP_pct'], 1)}/{fmt(r['TOTAL_COST_pct'], 1)}"
                         for r in conditions if r["method"] == "C21"),
              "", "E4 loại trường không đọc được. Chỉ Long Châu có tên trong train mới. "
              "V2.1 đã học cả một ảnh báo cáo két tiền, ảnh này không có trong val hoặc test.", ""]
    return "\n".join(lines)


def report(root, groups, preds, publish):
    mc = mc_table(root, groups["test"], preds["test"])
    new = read(root, "moi_v10")
    for split in ("test_seen", "test_unseen"):
        name = "moi_"+split
        new.append(scores(split, "C21", groups[name], preds[name]))
    new.sort(key=lambda r: (r["split"], r["method"]))
    detail = list(eval_e4.details("C21", groups["e4"], preds["e4"]))
    totals = read(root, "e4_tong")+[dict(method="C21", **eval_e4.summary(detail))]
    conditions = read(root, "e4_dieu_kien")
    for c in eval_e4.CONDITIONS:
        rows = [r for r in detail if r["condition"] == c]
        conditions.append(dict(method="C21", condition=c, **eval_e4.summary(rows)))
    for name, rows in [("bang_v10_v21_mcocr", mc), ("bang_moi_v10_v21", new),
                       ("e4_tong_v21", totals), ("e4_dieu_kien_v21", conditions)]:
        buf = StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        publish(root/f"results/{name}.csv", buf.getvalue().encode("utf-8-sig"))
    summary = slide(mc, new, totals, conditions)
    publish(root/"results/bang_tong_hop_buoi2.md", summary.encode())
    print("BAO CAO", summary)
