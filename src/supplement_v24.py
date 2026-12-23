"""10.10 – phân tích hậu kiểm trên tệp đã lưu, chỉ CPU."""
import argparse
from datetime import date
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from statistics import mean, median

from . import eval_e4
from .analyze_test import table
from .apply_gt_v2 import labels_bytes, revised
from .config import DRIVE_ROOT, FIELDS
from .evaluate import clean, load_jsonl, paired_images, validate_method
from .gt_v2_rules import normalize as convention
from .normalize_business import csv_content, normalize
from .prepare_data import write_new
from .report_v21 import fmt
from .report_v23 import business_truth, comparison, raw_metrics
from .v22_val import flag_stats

NOTICE = "Chấm bổ sung theo quyết định sau khi xem kết quả test. Giữ nguyên bảng chính trên gt_moi_v1 và E4 v2."
TITLES = {"test_seen": "Đã thấy", "test_unseen": "Chưa thấy", "e4": "E4"}
METHODS = ("C", "C21", "C23", "C24")


def sources(root):
    hashes, dates = {}, {}
    for n in (3, 4):
        lock = Path(__file__).resolve().parents[1]/f"logs/test_lock_v2.{n}.json"
        done = json.loads((root/f"logs/test_v2.{n}_done.json").read_bytes())
        if sha256(lock.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != done["start"]["lock"]:
            raise ValueError(f"Biên bản v2.{n} không khớp")
        hashes.update(json.loads(lock.read_bytes())["sha256"])
        hashes.update(done["files"])
        dates[f"C2{n}"] = date.fromisoformat(done["start"]["day"])

    def checked(name):
        path = root/name
        if sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Sai mã băm {name}")
        return path
    return checked, dates


def labels(checked, split):
    if split == "e4":
        with redirect_stdout(StringIO()):
            old = eval_e4.labels(checked("data/e4/test_image_v2.xlsx").read_bytes())
        # E4 lưu ngày ISO và tiền nguyên, giữ kiểu dữ liệu gốc.
        new = {k: {**r, **{f: convention(r[f]) for f in FIELDS if isinstance(r[f], str)}}
               for k, r in old.items()}
        return old, new
    old = load_jsonl(checked(f"data/gt/gt_moi_{split}.jsonl"))
    if len(old) != {"test_seen": 41, "test_unseen": 39}[split]:
        raise ValueError(split)
    return old, revised(old, {})


def predictions(checked, split, gt):
    result = {}
    for m in (METHODS[2:] if split=="test" else METHODS):
        suffix = split if split in ("e4", "test") else "moi" if m=="C" else "moi_"+split
        pred = load_jsonl(checked(f"preds/{m}_{suffix}.jsonl"))
        if suffix == "moi":
            pred = {k: pred[k] for k in gt}
        paired_images(gt, pred)
        validate_method(pred, m)
        result[m] = pred
    return result


def score(checked, dates, split, truth, models):
    target = business_truth(split, truth)
    rows, combos = [], []
    label = "E4 v2q" if split=="e4" else "gt_moi_v2"
    for m, pred in models.items():
        raw = raw_metrics(split, m, truth, pred)
        business = {k: normalize(r) for k,r in pred.items()}
        rows.append(comparison(split, m, target, pred, raw, business))
        if m in dates:
            saved = json.loads(checked(f"exports/v{m[1:]}_{split}.json").read_bytes())
            fused = {r["image_id"]:r for r in saved}
            if len(fused) != len(saved):
                raise ValueError("Trùng mã ảnh kết hợp")
            cases = [(split, target[k], fused[k]) for k in target]
            flags = list(flag_stats(cases, "R3", dates[m], splits=(split,)))[-1]
            combos.append(comparison(split, "R3 v2."+m[-1], target, pred, raw, fused, flags))
    return [dict(ghi_chu=NOTICE, labels=label, **r) for r in rows+combos]


def cause(field, expected, raw, actual):
    if not clean(raw):
        return "c", "Bỏ trống trường"
    digits = re.findall(r"\d+", raw)
    if not digits:
        return "d", "Chỉ có chữ, thiếu toàn bộ số"
    if field == "TIMESTAMP":
        year, month, day = expected.split("-")
        if len(digits) < 3:
            return "d", "Thiếu thành phần ngày"
        same = (int(digits[0]) == int(day) and int(digits[1]) == int(month)
                and digits[2] in (year, year[-2:]))
        if same and actual is None and re.search(r"\d{4}-\d{1,2}:\d{2}", raw):
            return "a", "Dấu gạch nối sát giờ sau năm"
    else:
        same = "".join(digits).lstrip("0") == str(abs(expected)).lstrip("0")
    if same:
        return ("a", "Đủ chữ số nhưng không phân tích được") if actual is None else ("d", "Khác cách diễn giải")
    return "b", "Khác chữ số ngày" if field=="TIMESTAMP" else "Khác chữ số tiền"


def diagnose(gt, models):
    changes, totals = [], []
    for field, attr in (("TIMESTAMP", "date"), ("TOTAL_COST", "total_cost_vnd")):
        counts = dict(truong=field, eligible=0, C23=0, C24=0, lost=0, gained=0)
        for k, truth in gt.items():
            expected = normalize(truth)[attr]
            if expected is None:
                continue
            counts["eligible"] += 1
            values = {m: normalize(models[m][k])[attr] for m in ("C23","C24")}
            for m,v in values.items():
                counts[m] += v == expected
            if (values["C23"] == expected) == (values["C24"] == expected):
                continue
            wrong = "C24" if values["C23"] == expected else "C23"
            counts["lost" if wrong=="C24" else "gained"] += 1
            raw = {m:models[m][k]["fields"][field] for m in values}
            code, note = cause(field, expected, raw[wrong], values[wrong])
            if attr=="total_cost_vnd" and expected == 0:
                note += ". Cảnh báo GT và dự đoán khớp 0 vì chỉ lấy cụm 000 cuối"
            changes.append(dict(image_id=k, truong=field, nhan=truth["fields"][field], gt_value=expected,
                                C23_raw=raw["C23"], C23_value=values["C23"], C24_raw=raw["C24"],
                                C24_value=values["C24"], ban_sai=wrong, nhom=code, ly_do=note))
        totals.append(counts)
    return changes, totals


def timings(split, pred):
    a,b = pred["C23"], pred["C24"]
    for name, keys in [("Tất cả", list(a)), ("Trùng bốn chuỗi", [k for k in a if a[k]["fields"]==b[k]["fields"]])]:
        pairs = [(a[k]["latency_ms"], b[k]["latency_ms"]) for k in keys]
        pairs = [p for p in pairs if None not in p]
        if pairs:
            x,y = zip(*pairs)
            yield dict(split=split, subset=name, n=len(x), C23=mean(x), C24=mean(y),
                       median23=median(x), median24=median(y), slower=sum(j>i for i,j in pairs))


def markdown(counts, scores, details, totals, latency, transitions):
    mc, identical = [r for r in latency if r["split"]=="test"]
    gain = {(r["method"], r["field"]):r["gained"]-r["lost"] for r in transitions if r["split"]=="test_seen"}
    lines = ["# Báo cáo 10.10", "", "**"+NOTICE+"**", "",
             "## G1. Số trường thay đổi khi áp R-a và R-b lên nhãn", "",
             table(["Tập", "Ảnh", *FIELDS, "Tổng"], [r.values() for r in counts]), "",
             "Chỉ thay nhãn văn bản. E4 giữ ngày ISO, tiền dạng số và trạng thái đọc được của từng trường.",
             "", "## G2. Chấm bổ sung", "",
             "F1 so khớp tuyệt đối sau clean. Khớp mềm dùng CER ≤ 0,1. Tỷ lệ ngày và tiền chỉ tính trên nhãn chuẩn hóa được. "
             "R3 dùng chuỗi gốc của Donut và giá trị nghiệp vụ đã xuất. E4 không có nhãn chuỗi ngày và tiền nên không tính macro F1, CER chung hoặc đúng cả phiếu."]
    for split, title in TITLES.items():
        rows = [r for r in scores if r["split"] == split]
        lines += ["", f"### {title} ({rows[0]['images']} ảnh, {rows[0]['labels']})", "", NOTICE, ""]
        e4 = split=="e4"
        metrics = ["SELLER_cer","ADDRESS_cer"] if e4 else ["macro_f1","cer"]
        headers = ["CER tên", "CER địa chỉ"] if e4 else ["Macro F1", "CER"]
        fields = FIELDS[:2] if e4 else FIELDS
        lines.append(table(["Bản", *headers, *["F1 "+f for f in fields], "Ngày %", "Tiền %", "Đúng cả phiếu", "Mềm tên %", "Mềm địa chỉ %"],
                    [[r["method"], *(fmt(r[k]) for k in metrics), *(fmt(r["f1_"+f]) for f in fields),
                      fmt(r["date_pct"],2),fmt(r["total_cost_vnd_pct"],2),
                      "—" if e4 else f"{r['correct_receipts']}/{r['eligible_receipts']}",
                      fmt(r["SELLER_soft_pct"],2),fmt(r["ADDRESS_soft_pct"],2)] for r in rows]))
    lines += ["", "Trên tập đã thấy, thay đổi số trường khớp (địa chỉ, thời điểm) là "
              + ", ".join(f"{m} ({gain[m,'ADDRESS']:+d}, {gain[m,'TIMESTAMP']:+d})" for m in ("C23","C24")) + ". "
              "Ví dụ quy ước bỏ khoảng trắng trước dấu phẩy trong “QL1A ,KP” và thêm khoảng trắng trong “Date:Tue”. "
              "Địa chỉ còn lệch ở 00004577.jpg có khác biệt về dấu trong Binh/Bình và Tinh/Tỉnh. Không sửa tay.",
              "", "## G3. MC-OCR gt_v2", "",
              table(["Trường", "Có giá trị", "C23 đúng", "C24 đúng", "Mất", "Thêm", "Nhãn thô", "C23 khớp", "C24 khớp", "Mất khớp", "Thêm khớp"], [r.values() for r in totals]),
              "", "Khớp cả chuỗi và đúng riêng ngày hoặc tiền là hai tiêu chí khác nhau. Mẫu số nghiệp vụ chỉ gồm nhãn chuẩn hóa được.",
              "", "Nhóm tính cho bản sai. (a) đủ chữ số nhưng chuẩn hóa thất bại. (b) sai chữ số. "
              "(c) bỏ trống cả trường. (d) khác, ở đây là có từ khóa nhưng thiếu số tiền. ∅ là giá trị trống.",
              "", "Ba ngày đúng chữ số bị loại do mẫu DD/MM/YYYY-HH:MM. Điều kiện (?!\\d|[/.-]\\d) sau năm trong DATE chặn dấu gạch nối liền chữ số. "
              "Ở 145014tzbvy, hai chuỗi được tính khớp vì hàm lấy cụm số cuối 000. Không diễn giải thành đọc đúng 554.000 đồng."]
    for f in ("TIMESTAMP","TOTAL_COST"):
        part = [r for r in details if r["truong"] == f]
        lines += ["", "### "+f, "", table(["Ảnh","Nhãn","GT chuẩn","C23 thô","C23 chuẩn","C24 thô","C24 chuẩn","Bản sai","Nhóm","Lý do"],
                  [[v if v is not None else "∅" for k,v in r.items() if k!="truong"] for r in part])]
    lines += ["", "## G4. Độ trễ đã ghi (ms/ảnh)", "",
              table(["Tập","Mẫu","Ảnh","TB C23","TB C24","Trung vị C23","Trung vị C24","C24 chậm hơn"],
                    [[r["split"],r["subset"],r["n"],*(fmt(r[k],1) for k in ("C23","C24","median23","median24")),r["slower"]] for r in latency]),
              "", "Notebook 24 và 27 đều dùng T4, FP16, 1920 × 1440, giải mã tham lam, batch 1, làm nóng 10 ảnh val và đồng bộ CUDA. "
              "Đồng hồ bao gồm đọc ảnh, xử lý ảnh, sinh và tách chuỗi, không tính lưu kết quả. Giới hạn token là 191 và 193. "
              f"MC-OCR tăng {fmt(100*(mc['C24']/mc['C23']-1),1)}%. Trên {identical['n']} ảnh trùng bốn chuỗi, mức tăng là {fmt(100*(identical['C24']/identical['C23']-1),1)}%. "
              "Không có thời gian đọc riêng, số token thực sinh hoặc phép đo lặp cùng phiên để tách nguyên nhân. Không thể quy riêng cho Colab hoặc cấu hình."]
    return "\n".join(lines)+"\n"


def run(root):
    checked, dates = sources(root)
    outputs, counts, scores, latency, transitions = {}, [], [], [], []
    for split in TITLES:
        old, new = labels(checked, split)
        models = predictions(checked, split, new)
        e4 = split == "e4"
        name = "data/e4/gt_e4_v2q.jsonl" if e4 else f"data/gt/gt_moi_{split}_v2.jsonl"
        outputs[name] = labels_bytes({k:dict(image_id=k, **r) for k,r in new.items()} if e4 else new)
        changes = {f:sum(old[k].get("fields",old[k])[f]!=new[k].get("fields",new[k])[f] for k in old) for f in FIELDS}
        counts.append(dict(tap=split, n=len(old), **changes, tong=sum(changes.values())))
        scores.extend(score(checked, dates, split, new, models))
        latency.extend(timings(split, models))
        if not e4:
            for m,p in models.items():
                for f in FIELDS:
                    matches = [(clean(old[k]["fields"][f])==clean(r["fields"][f]),
                                clean(new[k]["fields"][f])==clean(r["fields"][f])) for k,r in p.items()]
                    transitions.append(dict(split=split, method=m, field=f, gained=matches.count((False,True)),
                                            lost=matches.count((True,False))))
    mc = load_jsonl(checked("data/gt/gt_test_v2.jsonl"))
    preds = predictions(checked, "test", mc)
    details, totals = diagnose(mc, preds)
    for row in totals:
        f = row["truong"]
        pairs = [(clean(preds["C23"][k]["fields"][f])==clean(r["fields"][f]),
                  clean(preds["C24"][k]["fields"][f])==clean(r["fields"][f]))
                 for k,r in mc.items() if clean(r["fields"][f])]
        row.update(raw_n=len(pairs), exact23=sum(a for a,b in pairs), exact24=sum(b for a,b in pairs),
                   lost_exact=pairs.count((True,False)), gained_exact=pairs.count((False,True)))
    latency.extend(timings("test", preds))
    for name, rows in [("doi_nhan", counts), ("bo_sung", scores), ("doi_khop", transitions),
                       ("ngay_tien", details), ("tong_ngay_tien", totals), ("do_tre", latency)]:
        outputs[f"results/10_10_{name}.csv"] = csv_content(rows)
    outputs["results/BAO_CAO_10_10.md"] = markdown(counts, scores, details, totals, latency, transitions).encode()
    for path,data in outputs.items():
        write_new(root/path, data)
    print("BAO CAO 10.10", counts, totals, "results/BAO_CAO_10_10.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
