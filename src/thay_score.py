"""Chỉ số riêng bước 10.11, không thay bộ chấm MC-OCR."""
import re
import unicodedata
from statistics import mean

from rapidfuzz.distance import Levenshtein

from .v22_rules import FLAGS, DAY, MONEY

TIERS = ("GOLD_3OF3", "SILVER_2OF3", "NEEDS_REVIEW")
DIMS = ("header_consensus_tier", "era", "bucket")
TESTS = {"ngay": (DAY,), "gio": ("time",), "ngay_gio": (DAY, "time"),
         "tien": (MONEY,), "ngay_tien": (DAY, MONEY)}


def text(value):
    s = " ".join(unicodedata.normalize("NFC", value or "").split()).casefold()
    return re.sub(r"\s*([^\w\s]|_)\s*", r"\1", s)


def pct(n, d):
    return round(100*n/d, 4) if d else None


def groups(rows):
    yield "all", "all", rows
    for dim in DIMS:
        values = sorted({r[dim] for r in rows})
        if dim == DIMS[0]:
            values = list(dict.fromkeys([*TIERS, *values]))
        for value in values:
            yield dim, value, [r for r in rows if r[dim] == value]


def stats(pairs, r3=False):
    out = {"n": len(pairs)}
    for key, fields in TESTS.items():
        ok = [all(gt[f] == p[f] for f in fields) for gt, p in pairs
              if all(gt[f] is not None for f in fields)]
        out[key+"_n"] = len(ok)
        out[key+"_pct"] = pct(sum(ok), len(ok))
    for field in ("seller", "address"):
        scores = []
        for gt, p in pairs:
            label = text(gt[field])
            if label:
                scores.append((Levenshtein.distance(label, text(p[field])), len(label)))
        out[field+"_n"] = len(scores)
        out[field+"_cer"] = sum(d for d, n in scores)/sum(n for d, n in scores) if scores else None
        out[field+"_soft_pct"] = pct(sum(10*d <= n for d, n in scores), len(scores))
    times = [p["ms"] for _, p in pairs if p.get("ms") is not None]
    out.update(ms_n=len(times), ms=mean(times) if times else None,
               loi=sum(bool(p.get("error")) for _, p in pairs))
    marked = [{FLAGS[f] for f in p["flags"] if f in FLAGS} for _, p in pairs]
    out["co_pct"] = pct(sum(map(bool, marked)), len(pairs)) if r3 else None
    for key, fields in (("ngay", (DAY,)), ("tien", (MONEY,)), ("gop", (DAY, MONEY))):
        cases = [(f in flags, gt[f] != p[f]) for (gt, p), flags in zip(pairs, marked)
                 for f in fields if gt[f] is not None] if r3 else []
        tp = sum(a and b for a, b in cases)
        out[key+"_precision_pct"] = pct(tp, sum(a for a, b in cases))
        out[key+"_recall_pct"] = pct(tp, sum(b for a, b in cases))
    return out


def table(split, rows, predictions):
    for dim, value, part in groups(rows):
        for method, records in predictions.items():
            pairs = [(r, records[r["filename"]]) for r in part]
            yield dict(tap=split, theo=dim, nhom=value, ban=method, **stats(pairs, method == "R3"))


def compare_labels(rows, human):
    common = [r for r in rows if r["filename"] in human]
    for dim, value, part in groups(common):
        if dim in ("all", DIMS[0]):
            # Người kiểm làm mẫu số CER. Chỉ tính trường cả hai bên có nhãn.
            pairs = []
            for r in part:
                ref = human[r["filename"]]
                pairs.append(({k: v if r.get(k) not in (None, "") else None for k, v in ref.items()}, r))
            result = stats(pairs)
            yield dict(tier=value, **{k: v for k, v in result.items()
                                     if k in ("n", "ngay_n", "ngay_pct", "tien_n", "tien_pct",
                                              "seller_n", "seller_cer", "address_n", "address_cer")})


def report(scores, labels, counts, reality, audit=None):
    def show(x):
        return "—" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)

    def grid(rows, keys):
        return ["| " + " | ".join(keys) + " |", "|" + "---|"*len(keys),
                *["| " + " | ".join(show(r[k]) for k in keys) + " |" for r in rows]]

    diagnostics = []
    for split, info in (audit or {}).items():
        diagnostics.extend(["", f"### {split}.csv", "",
                            f"{info['rows']} dòng, {info['blank']} timestamp trống. "
                            f"Thiếu ngày hợp lệ {info['missing_date']}, thiếu giờ hợp lệ {info['missing_time']}, "
                            f"thiếu cả hai {info['both_missing']}. Các số này tính cả ô trống."])
        for key, name in (("date", "ngày"), ("time", "giờ")):
            examples = info["examples"][key]
            if examples:
                diagnostics.extend(["", f"Ví dụ thiếu {name} (tối đa 20 ô có nội dung)", ""])
                for sample in examples:
                    value = " ".join(sample["timestamp"].split()).replace(chr(96), "'")
                    diagnostics.append(f"- Dòng {sample['line']} · `{value}`")
    return "\n".join([
        "# 10.11 · Đánh giá ngoài mẫu trên dữ liệu của thầy", "",
        "Nhãn máy đồng thuận có nhiễu. SELLER và ADDRESS chỉ mang tính tham khảo.",
        "Mỗi tỷ lệ đúng dùng các nhãn có giá trị cho đủ trường cần xét. Dấu — là thiếu mẫu số.",
        "Lấy mốc đầu, giữ nguyên giờ SA/CH như in, không quy đổi 12/24 giờ. Năm hai chữ số tính từ 2000. "
        "R3 giữ ngày ISO đã chọn, giờ đọc từ chuỗi C24. Nhãn thiếu ngày hoặc giờ chỉ bị loại khỏi chỉ số cần phần đó.",
        "CER cộng số lỗi rồi chia tổng ký tự sau NFC, gộp khoảng trắng, bỏ khoảng trắng cạnh dấu câu và bỏ phân biệt hoa thường. Khớp mềm khi CER ≤ 0,1.",
        "", "## Lọc ảnh", "", *grid([r for r in counts if r["theo"] == "all"], ["buoc", "n"]),
        "", "Loại trùng tên train/val mới và trùng ngày + tiền với train/val. Khi cả hai có tên cửa hàng, yêu cầu CER tên ≤ 0,5 theo moi_filter. dHash cách ≤ 6 chỉ cảnh báo. Tập mở rộng v1.0 chỉ loại trùng nội dung MC-OCR train/val.",
        "", "## Kết quả (%)", "",
        *grid([r for r in scores if r["theo"] == "all"],
              ["tap", "ban", "n", "ngay_pct", "gio_pct", "ngay_gio_pct", "tien_pct", "ngay_tien_pct",
               "seller_cer", "address_cer", "ms", "loi"]),
        "", "A dùng CPU, B và C dùng T4, mỗi lần một ảnh sau 10 ảnh val làm nóng. R3 dùng tổng thời gian A+B+C24, chưa tính ghép. C là v1.0.",
        "", "## Cờ R3 (%)", "",
        *grid([r for r in scores if r["theo"] == "all" and r["ban"] == "R3"],
              ["tap", "co_pct", "ngay_precision_pct", "ngay_recall_pct", "tien_precision_pct",
               "tien_recall_pct", "gop_precision_pct", "gop_recall_pct"]),
        "", "Tỷ lệ cờ tính theo ảnh với bảy cờ R3 đã khóa. Precision và recall tính theo từng trường có nhãn, coi sai là dương tính. R3 giữ giờ, tên và địa chỉ từ C24. Cột lỗi R3 đếm ảnh có lỗi ở ít nhất một bản thành phần.",
        "", "## Reality", "", *reality, "", "## Đối chiếu nhãn nhóm và thầy", "",
        "Chỉ xét trường có giá trị ở cả hai bên, lấy nhãn nhóm làm tham chiếu. Nhóm kiểm chéo test, mức kiểm tra train/val có thể khác.",
        "", *grid(labels, list(labels[0])), "",
        "Xem thay_test_diem.csv để biết mẫu số, khớp mềm, nhóm đồng thuận, năm và loại hóa đơn. Không dùng kết quả để chọn lại mô hình.",
        "", "## Kiểm kê ngày giờ trước lọc", *diagnostics, ""])
