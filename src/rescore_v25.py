"""10.15 và 10.15b. Chỉ đọc dự đoán lưu, dùng chung chuẩn hóa v2.5."""
import argparse
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path

from . import prf_levels as prf
from .analyze_test import e3_scores, read_csv
from .config import DRIVE_ROOT, FIELDS
from .evaluate import clean, load_jsonl, paired_images, ratio, validate_method
from .normalize_v25 import normalize_v25, r3_v25
from .post_test import ORACLE_PATH, e2_rows
from .prepare_data import write_new
from .test_v21 import digest
from .test_v25 import DONE, LOCK, START, read, value_cer
from .v22_rules import DAY, MONEY, FLAGS
from .v25_report import CLEAN, NAMES, TITLES as PREVIOUS_TITLES, fmt, metrics

SINGLE = ("A", "B", "C", "C24", "C25")
METHODS = ("A", "B", "C", "C24", "R3_24", "C25", "R3_25")
SIZES = {prf.MC: 115, prf.UNSEEN: 39, prf.SEEN: 41, prf.E4: 30, CLEAN: 173}
TITLES = PREVIOUS_TITLES | {CLEAN: "Thầy sạch", prf.SEEN: "Đã thấy (test_seen)",
                            prf.UNSEEN: "Chưa thấy (test_unseen)"}
CONDITIONS = dict(RO="Rõ", MO_NGHIENG="Mờ-nghiêng", LOA_BONG="Lóa-bóng",
                  **{"PHAI_MUC+NHAU_GAP": "Phai-nhàu"})


def values(row, *, e4=False, vote=None):
    raw = row["fields"]
    if e4:  # Nhãn E4 đã là ISO và số nguyên VND, không có chuỗi in hoặc giờ.
        v = dict(date=raw["TIMESTAMP"], time=None, total_cost_vnd=raw["TOTAL_COST"])
    else:
        v = normalize_v25(row)
    if vote is not None:
        v.update(date=vote[DAY], total_cost_vnd=vote[MONEY])
    return {f: clean(raw[f]) for f in FIELDS[:2]} | {f: v[f] for f in (DAY, MONEY, "time")}


def score(split, gt, models, day):
    target = {k: values(row, e4=split == prf.E4) for k, row in gt.items()}
    fields, bills, pairs = [], [], []
    for method in METHODS:
        source = "C"+method[-2:] if method.startswith("R3_") else method
        pred = models[source]
        paired_images(gt, pred)
        actual = {}
        for k in gt:
            vote = None
            if source != method:
                vote = r3_v25(models["A"][k], models["B"][k], pred[k], day)
            if method == "R3_25":
                pairs.append((target[k], vote))
            actual[k] = values(pred[k], vote=vote)
        base = dict(split=split, method=method, name=NAMES[method])
        parts = []
        for f in (*prf.VALUE, "time"):
            if split == prf.E4 and f == "time":
                continue
            counts = prf.count([(target[k][f], actual[k][f]) for k in gt])
            parts.append(dict(field=f, **counts))
        parts.append(prf.total(parts[:4]))
        for part in parts:
            fields.append(dict(base, **part, cer=value_cer(target, actual, part["field"])))
        bill = dict(base, n=len(gt))
        for name, keys in (("day", (DAY,)), ("money", (MONEY,)), ("day_money", (DAY, MONEY)),
                           ("cap2", prf.VALUE)):
            count = prf.joint(target, actual, keys)
            ok, n = count["tp"], count["gt_fields"]
            bill.update({name+"_ok": ok, name+"_n": n, name+"_pct": ratio(100*ok, n)})
        bills.append(bill)
    return fields, bills, pairs


def flag_stats(split, pairs):
    # Như 10.11, mỗi trường chỉ được tính một lần dù có nhiều lý do gắn cờ.
    counts = Counter(f for _, out in pairs for f in set(out["flags"]))
    marked = [{FLAGS[f] for f in out["flags"] if f in FLAGS} for _, out in pairs]
    n = len(pairs)
    flagged = sum(map(bool, marked))
    row = dict(split=split, n=n, flagged=flagged, flagged_pct=ratio(100*flagged, n),
               any_flagged=sum(bool(out["flags"]) for _, out in pairs))
    for name, keys in (("day", (DAY,)), ("money", (MONEY,)), ("joint", (DAY, MONEY))):
        cases = [(k in flags, gt[k] != out[k]) for (gt, out), flags in zip(pairs, marked, strict=True)
                 for k in keys if gt[k] is not None]
        tp = sum(a and b for a, b in cases)
        fp = sum(a and not b for a, b in cases)
        fn = sum(not a and b for a, b in cases)
        info = dict(n=len(cases), tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn))
        row.update({name+"_"+k: v for k, v in info.items()})
    for f in (*FLAGS, "date_ambiguous", "amount_uncertain"):
        row[f] = counts[f]
    return row


def e2(root, gt, b):
    path = root/ORACLE_PATH
    if not path.exists():
        return [dict(status="không có dự đoán lưu")]
    saved = load_jsonl(path)
    validate_method(saved, "B_GT")
    return e2_rows(root, gt, b, saved, path, set())


def groups(root, csv, start, checked):
    for split, size in SIZES.items():
        if split == CLEAN:
            clean, models, _ = prf.teacher_inputs(root, csv)
            keys = start["filtered"]
            if len(keys) != size or not set(keys) <= clean.keys():
                raise ValueError("Sai danh sách 173 ảnh đã chốt")
            gt = {k: clean[k] for k in keys}
        else:
            gt, models, _ = prf.group_inputs(root, split, checked)
        if len(gt) != size or (split != CLEAN and set(gt) != set(start["lists"][split])):
            raise ValueError(f"Sai tập {split}")
        suffix = prf.TEACHER if split == CLEAN else split
        new = load_jsonl(root/f"preds/C25_{suffix}.jsonl")
        validate_method(new, "C25")
        if split != CLEAN:
            paired_images(gt, new)
        models["C25"] = new
        yield split, gt, {m: {k: models[m][k] for k in gt} for m in SINGLE}


def run(root, dest, csv):
    start, done, lock = read(root/START), read(root/DONE), read(LOCK)
    if (start["commit"] != done["commit"] or done["clean_after_training_check"] != SIZES[CLEAN]
            or start["lock"] != sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            or any(done["sizes"][k] != n for k, n in SIZES.items())):
        raise ValueError("Sai biên bản 10.14")
    for name, expected in lock["teacher_sources_sha256"].items():
        if digest(root/name) != expected:
            raise ValueError(f"Sai nguồn {name}")
    path = root/"results/bang_v25_cap1.csv"
    if digest(path) != done["sha256"][path.name]:
        raise ValueError("Bảng cấp 1 khác biên bản 10.14")
    raw = [r for r in read_csv(path) if r["split"] in SIZES]
    raw_totals = {(r["split"], r["method"]): r for r in raw if r["field"] == "ALL"}
    checked, _ = prf.sources(root)
    fields, bills, flags, pooled = [], [], [], []
    for split, gt, models in groups(root, csv, start, checked):
        parts, receipts, pairs = score(split, gt, models, date.fromisoformat(start["day"]))
        saved = prf.index(root/f"exports/v25_{split}.json")
        paired_images(gt, saved)
        if any(vote != saved[vote["image_id"]] for _, vote in pairs):
            raise ValueError(f"R3+v2.5 khác dự đoán lưu trên {split}")
        if split == prf.MC:
            oracle = e2(root, gt, models["B"])
            conditions = e3_scores(gt, {m: models[m] for m in ("A","B","C","C25")},
                                   read_csv(root/"data/gt/dieu_kien_test.csv"))
        if split != prf.SEEN:
            pooled.extend(pairs)
            flags.append(flag_stats(split, pairs))
        if split not in (CLEAN, prf.E4):
            for row in receipts:
                summary = raw_totals[split, row["method"]]
                row.update(cap1_n=int(summary["eligible_receipts"]), cap1_ok=int(summary["correct_receipts"]),
                           cap1_pct=ratio(100*int(summary["correct_receipts"]), int(summary["eligible_receipts"])))
        fields.extend(parts)
        bills.extend(receipts)
    flags.append(flag_stats("ALL", pooled))
    if len(raw) != 3*len(METHODS)*5:
        raise ValueError("Sai số dòng cấp 1")
    outputs = {"bang_bao_cao_"+name+".csv": prf.csv_table(rows) for name, rows in
               (("cap1", raw), ("cap2", fields), ("hoa_don", bills), ("e3", conditions),
                ("e2", oracle), ("co", flags))}
    outputs["BAO_CAO_10_15.md"] = report(raw_totals, fields, bills, conditions, oracle, flags, start).encode()
    for name, content in outputs.items():
        write_new(dest/name, content)
    print("BAO CAO 10.15", dest, len(raw), len(fields), len(bills), len(conditions), len(oracle), len(flags))


def report(raw, fields, bills, conditions, oracle, flags, start):
    totals = {(x["split"], x["method"]): x for x in fields if x["field"] == "ALL"}
    rows = {(x["split"], x["method"]): x for x in bills}
    mc = prf.MC
    a, b = rows[mc, "R3_24"], rows[mc, "R3_25"]
    pooled = flags[-1]
    out = ["# 10.15 · So sánh trên cùng quy tắc chuẩn hóa", "",
           "**Phạm vi đánh giá — chấm bổ sung, sau test.** "
           f"Dùng dự đoán đã lưu của lượt 10.14 tại `{start['commit'][:10]}` và các bản trước. "
           "Toàn bộ phép tính chạy trên CPU. Giữ nguyên kết quả khóa, mô hình và ngưỡng.", "",
           "## Kết quả chính", "",
           f"- Trên MC-OCR gt_v2, macro-F1 cấp 1 của C v2.4 là {float(raw[mc,'C24']['macro_f1']):.4f}, "
           f"của C v2.5 là {float(raw[mc,'C25']['macro_f1']):.4f}.",
           f"- R3+v2.4 đúng ngày và tiền trên {a['day_money_ok']}/{a['day_money_n']} hóa đơn, "
           f"R3+v2.5 đúng {b['day_money_ok']}/{b['day_money_n']}. Macro-F1 cấp 2 tương ứng là "
           f"{totals[mc,'R3_24']['f1']:.4f} và {totals[mc,'R3_25']['f1']:.4f}. "
           "Chỉ số theo hóa đơn đòi hỏi đúng đồng thời hai giá trị. Macro-F1 còn tính tên và địa chỉ.",
           "- Khi chuyển từ R3+v2.4 sang R3+v2.5, số hóa đơn đúng cả ngày và tiền trên tập chưa thấy "
           f"giảm từ {rows[prf.UNSEEN,'R3_24']['day_money_ok']} xuống {rows[prf.UNSEEN,'R3_25']['day_money_ok']} "
           f"trong {rows[prf.UNSEEN,'R3_25']['day_money_n']} hóa đơn đủ nhãn. "
           "Hai phiên bản có cùng số hóa đơn đúng cả hai trường trên tập đã thấy, E4 và tập thầy sạch.", "",
           "## Quy tắc chấm", "",
           "- Cấp 1 giữ nguyên 105 dòng của 10.14 cho MC-OCR gt_v2, test_unseen và test_seen. "
           "R3 dùng chuỗi thô của C tương ứng. E4 và tập thầy chỉ báo cấp 2.",
           "- Cấp 2 dùng normalize_v25 cho mọi chuỗi ngày, giờ và tiền ở cả hai phía, kể cả tập thầy. "
           "Danh sách thầy sạch giữ đúng 173 ảnh sau lọc ở 10.14. Mẫu số có thể khác 10.14 do bỏ bộ đọc ngày riêng của thầy. "
           "Nhãn E4 đã là ngày ISO và số nguyên VND, không có giờ. "
           "R3 chọn riêng từng giá trị ngày và tiền theo đa số. Nếu thiếu đa số thì lấy giá trị có đầu tiên theo thứ tự C, A, B. "
           "Giờ, SELLER và ADDRESS lấy từ C. Đối chiếu ngày, tiền và cờ R3+v2.5 với bản lưu.",
           "- P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). "
           "Sai giá trị khi hai phía đều có được tính một FP và một FN. "
           "Bỏ trống là thiếu dự đoán khi nhãn có, thừa là có dự đoán khi nhãn trống. "
           "Bộ chấm trả 0 khi mẫu số P/R/F1 trích xuất bằng 0.",
           "- Macro-P/R/F1 là trung bình không trọng số của từng chỉ số trên SELLER, ADDRESS, "
           "TIMESTAMP và TOTAL_COST ở cấp 1, hoặc SELLER, ADDRESS, ngày và tiền ở cấp 2. "
           "Giờ đứng riêng. CER bằng tổng số phép sửa chia tổng số ký tự nhãn. "
           "Cấp 2 biểu diễn ngày dd/mm/yyyy, tiền nguyên VND. "
           "Nhãn tên và địa chỉ của thầy do máy tạo, các chỉ số liên quan và macro trên tập này chỉ để tham khảo.",
           "- Mẫu số phần trăm đúng là số nhãn có giá trị tương ứng. Đúng cả ngày và tiền đòi hỏi nhãn có đủ hai trường. "
           "Dấu — là không áp dụng hoặc mẫu số bằng 0. Các CSV cấp 1, cấp 2 chứa chi tiết từng trường.", ""]
    for s, n in SIZES.items():
        out += [f"## {TITLES[s]} · {n} ảnh", "",
                "| Phương pháp | Macro P/R/F1 cấp 1 | CER 1 | Macro P/R/F1 cấp 2 | CER 2 | Ngày | Tiền | Cả hai |",
                "|---|---|---:|---|---:|---:|---:|---:|"]
        for m in METHODS:
            first = raw.get((s,m))
            second, bill = totals[s,m], rows[s,m]
            one = " / ".join(fmt(float(first[k])) for k in prf.METRICS) if first else "—"
            line = [NAMES[m], one, fmt(float(first["cer"])) if first else "—", metrics(second), fmt(second["cer"])]
            for key in ("day", "money", "day_money"):
                line.append(f"{bill[key+'_ok']}/{bill[key+'_n']} ({fmt(bill[key+'_pct'], 2)}%)")
            out.append("| "+" | ".join(line)+" |")
        out.append("")
    out += ["## E3 · Điều kiện ảnh trên MC-OCR gt_v2", "",
            "Mỗi ô ghi macro-F1 cấp 1 / CER. Nhóm phai-nhàu có ít ảnh, chỉ nên dùng để tham khảo.", "",
            "| Điều kiện | Ảnh | A | B | C v1.0 | C v2.5 |", "|---|---:|---|---|---|---|"]
    for group, label in CONDITIONS.items():
        part = [x for x in conditions if x["nhom_E3"] == group]
        out.append(f"| {label} | {part[0]['so_anh']} | "+" | ".join(
            f"{x['macro_f1']:.4f} / {x['cer']:.4f}" for x in part)+" |")
    out += ["", "## E2 · VietOCR trên MC-OCR gt_v2", ""]
    if "status" in oracle[0]:
        out.append(oracle[0]["status"])
    else:
        out += ["So cùng 115 ảnh và toàn bộ cặp ảnh–trường với nhãn chữ gt_v2. "
            "Vị trí các hộp chuẩn đã được lưu trước khi hiệu chỉnh văn bản. Một số hộp có thể không bao hết phần chữ đã sửa.", "",
                "| Trường | Số cặp | CER B (YOLO) | CER VietOCR (hộp chuẩn) |", "|---|---:|---:|---:|"]
        out.extend(f"| {x['field']} | {x['field_pairs']} | {x['cer_yolo_crops']:.4f} | {x['cer_gt_crops']:.4f} |"
                   for x in oracle)
    names = TITLES | {"ALL": "Gộp"}
    keys = [(k, i) for s, mapping in start["slots"].items() if s != prf.SEEN for k, i in mapping.items()
            if s != "thay_test_636" or k in start["filtered"]]
    out += ["", "## 10.15b · Cờ cảnh báo R3+v2.5", "",
            f"Gộp {pooled['n']} lượt ảnh của bốn tập, không gồm test_seen. "
            f"Có {len(set(k for k, i in keys))} tên tệp và {len(set(i for k, i in keys))} đầu vào khác nhau sau tiền xử lý. "
            "Giữ từng lượt theo tập vì nguồn nhãn khác nhau. Cộng số đếm trước khi chia.", "",
            "Một ảnh có cờ nếu có ít nhất một trong bảy cờ R3 đã khóa. "
            "Precision và recall tính trên các trường ngày, tiền có nhãn hợp lệ. "
            "TP là trường sai có cờ tương ứng, FP là trường đúng có cờ, FN là trường sai không có cờ. "
            "Nhiều cờ trên một trường chỉ tính một lần. P = TP/(TP+FP), R = TP/(TP+FN). "
            "CSV ghi thêm số liệu riêng ngày và tiền.", "",
            "| Tập | Ảnh có cờ | Tỷ lệ | Trường có nhãn | TP | FP | FN | P | R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in flags:
        out.append(f"| {names[x['split']]} | {x['flagged']}/{x['n']} | {x['flagged_pct']:.2f}% | "
                   f"{x['joint_n']} | {x['joint_tp']} | {x['joint_fp']} | {x['joint_fn']} | "
                   f"{fmt(x['joint_precision'])} | {fmt(x['joint_recall'])} |")
    out += ["", "Số lần xuất hiện tính trên mọi ảnh. Hai cờ kỹ thuật date_ambiguous và amount_uncertain "
            "được đếm riêng. Nếu tính cả hai cờ này thì có "
            f"{pooled['any_flagged']}/{pooled['n']} lượt ảnh có ít nhất một cờ trong bản xuất.", "",
            "| Cờ | MC-OCR | Chưa thấy | E4 | Thầy sạch | Gộp |", "|---|---:|---:|---:|---:|---:|"]
    for f in (*FLAGS, "date_ambiguous", "amount_uncertain"):
        out.append(f"| {f} | "+" | ".join(str(x[f]) for x in flags)+" |")
    return "\n".join(out)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--teacher-csv", type=Path)
    args = parser.parse_args()
    run(args.root, args.out or args.root/"results", args.teacher_csv or args.root/"test.csv")


if __name__ == "__main__":
    main()
