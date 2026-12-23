"""Báo cáo 10.12, mọi số liệu lấy từ bảng chấm."""
from .analyze_test import table

SPLITS = {"test": "MC-OCR · 115 ảnh", "test_seen": "Cửa hàng đã thấy · 41 ảnh",
          "test_unseen": "Cửa hàng chưa thấy · 39 ảnh", "thay_test_sach": "Tập sạch của thầy · 177 ảnh",
          "e4": "E4 · 6 hóa đơn × 5 điều kiện"}
NAMES = {"A": "A", "B": "B", "C": "C v1.0", "C21": "C v2.1", "C23": "C v2.3",
         "C24": "C v2.4", "R3": "R3 v2.4"}


def number(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}".replace(".", ",")


def triple(row, prefix=""):
    return [number(row.get(prefix+k)) for k in ("precision", "recall", "f1")]


def fraction(row, key):
    if row.get(key) is None:
        return "—"
    n, d = ("pair_tp", "pair_gt_fields") if key == "day_money_pct" else (key[:4]+"_ok", key[:4]+"_n")
    return f"{row[n]}/{row[d]} ({number(row[key], 1)}%)"


def worked(rows, level):
    fields = [r for r in rows if r["split"] == "test" and r["method"] == "C24"
              and r["field"] not in ("ALL", "time")]
    cost = fields[-1]
    tp, fp, fn = (cost[k] for k in ("tp", "fp", "fn"))
    parts = " + ".join(number(r["f1"], 6) for r in fields)
    return [
        f"**Cấp {level}** có {tp} TP, {fp} FP và {fn} FN cho trường tiền.",
        f"- P = {tp}/({tp} + {fp}) = {tp}/{tp+fp} = {number(cost['precision'])}.",
        f"- R = {tp}/({tp} + {fn}) = {tp}/{tp+fn} = {number(cost['recall'])}.",
        f"- F1 = 2 × {tp}/(2 × {tp} + {fp} + {fn}) = {2*tp}/{2*tp+fp+fn} = {number(cost['f1'])}.",
        f"- Macro-F1 = ({parts}) / 4 = {number(sum(r['f1'] for r in fields)/4)}."
    ]


def report(one, two, bills, example):
    def collect(rows, field):
        return {(r["split"], r["method"]): r for r in rows if r["field"] == field}

    first, second = collect(one, "ALL"), collect(two, "ALL")
    pairs = {(r["split"], r["method"]): r for r in bills}
    base = ("test", "C")
    updated = ("test", "C24")
    raw_cost = collect(one, "TOTAL_COST")[updated]
    value_cost = collect(two, "total_cost_vnd")[updated]
    lines = [
        "# 10.12 · Độ chính xác theo chuỗi và theo giá trị hóa đơn",
        "**Cấp 2 là đánh giá bổ sung, được định nghĩa sau khi đã xem kết quả test. "
        "Hai cấp được báo cáo song song. Cấp 1 vẫn là đánh giá chính.**",
        f"Trên MC-OCR, macro-F1 của C v1.0 và C v2.4 lần lượt là {number(first[base]['f1'])} "
        f"và {number(first[updated]['f1'])} ở cấp 1, {number(second[base]['f1'])} và "
        f"{number(second[updated]['f1'])} ở cấp 2. Tuy vậy, số ảnh đúng đồng thời ngày và tiền "
        f"lần lượt là {fraction(pairs[base], 'day_money_pct')} và {fraction(pairs[updated], 'day_money_pct')}. "
        f"C v2.3 đạt {fraction(pairs['test','C23'], 'day_money_pct')} trên cùng chỉ số.",
        f"Ở cửa hàng chưa thấy, A đúng cả ngày và tiền trên {fraction(pairs['test_unseen','A'], 'day_money_pct')}, "
        f"C v2.4 đạt {fraction(pairs['test_unseen','C24'], 'day_money_pct')} và R3 đạt "
        f"{fraction(pairs['test_unseen','R3'], 'day_money_pct')}. "
        f"Không bản nào khớp cả bốn giá trị trên {pairs['test_unseen','C24']['cap2_n']} ảnh đủ nhãn cấp 2 ở nhóm này.",
        f"Trên tập sạch của thầy, R3 đúng cả ngày và tiền ở {fraction(pairs['thay_test_sach','R3'], 'day_money_pct')}, "
        f"so với {fraction(pairs['thay_test_sach','C24'], 'day_money_pct')} của C v2.4. "
        f"Thời gian trung bình tương ứng là {number(pairs['thay_test_sach','R3']['ms'], 0)} và "
        f"{number(pairs['thay_test_sach','C24']['ms'], 0)} ms/ảnh. "
        "Kết quả của R3 phụ thuộc vào cả ba bản thành phần.",
        "## Cách đọc kết quả",
        "Chỉ chấm lại dự đoán đã lưu trên CPU. Dùng MC-OCR gt_v2, hai tập mới gt_moi_v2, E4 v2q và danh sách sạch 10.11a. "
        "Đã thấy và chưa thấy nói về cửa hàng trong tập học mới. A và B là các bản v1.0. R3 dùng chuỗi C v2.4, "
        "giữ tên, địa chỉ và giờ của C v2.4, lấy ngày và tiền từ tệp kết hợp đã lưu.",
        "**Cấp 1.** So sánh sau NFC, bỏ khoảng trắng đầu cuối, gộp khoảng trắng. Giữ hoa thường, dấu câu và thứ tự. "
        "CER là tổng số phép sửa ký tự chia tổng số ký tự nhãn. Khớp mềm tính trên nhãn có nội dung với CER từng trường ≤ 0,1. "
        "Dự đoán thừa đóng góp lỗi chèn vào CER chung.",
        "**Cấp 2.** Tham chiếu bốn trường của [ICDAR 2019 SROIE, nhiệm vụ 3](https://arxiv.org/abs/2103.10213). "
        "Nhóm giữ nguyên cách so tên và địa chỉ, so ngày theo ngày/tháng/năm và tiền theo số nguyên VND. "
        "Dùng normalize_business cho dữ liệu nhóm và parse_thay_timestamp cho cả nhãn lẫn dự đoán trên dữ liệu thầy. "
        "Giờ so đến phút, lấy mốc đầu và giữ SA/CH như in trên dữ liệu thầy. Giờ không tham gia macro, micro hay khớp bốn trường ở cấp 2.",
        "**Cách đếm.** Giá trị có ở cả hai bên và bằng nhau tính một TP. Sai giá trị tính một FP và một FN. "
        "Bỏ trống khi có nhãn tính một FN, dự đoán thừa tính một FP, cùng trống bỏ qua. "
        "Giá trị không đọc được được xem là trống ở cấp 2. P = TP/(TP + FP), R = TP/(TP + FN), F1 = 2TP/(2TP + FP + FN). "
        "Mẫu số bằng 0 nhận 0 theo bộ chấm gốc. Dấu — dành cho chỉ số không áp dụng hoặc thiếu dữ liệu.",
        "**Macro-P, macro-R và macro-F1** lần lượt là trung bình không trọng số của P, R và F1 trên bốn trường. "
        "Macro-F1 = (F1 tên + F1 địa chỉ + F1 thời điểm hoặc ngày + F1 tiền) / 4. "
        "Micro cộng TP, FP, FN trước khi tính. Dòng ALL trong hai CSV dùng P/R/F1 macro và có cột micro riêng. "
        "Tính từ số chưa làm tròn. Các tỷ lệ có ký hiệu % dùng thang 0–100.",
        "## Hai cấp trên nhãn nhóm đã hiệu chỉnh",
        "P là độ chính xác (Precision), R là độ bao phủ (Recall). Mỗi cột P, R, F1 trong ba bảng dưới đây là trung bình macro. "
        "Xem số đếm từng trường, CER, khớp mềm và micro trong "
        "[bảng cấp 1](bang_prf_cap1.csv) và [bảng cấp 2](bang_prf_cap2.csv). R3 dùng chuỗi C v2.4 nên chỉ có dòng riêng ở cấp 2."
    ]
    for split, title in SPLITS.items():
        lines.append("### "+title)
        if split == "thay_test_sach":
            lines.insert(-1, "## Ngày, giờ và tiền trên dữ liệu ngoài")
        if (split, "A") in first:
            rows = []
            for m, name in NAMES.items():
                a, b = first.get((split, m), {}), second[split, m]
                rows.append([name, *triple(a), number(a.get("cer")), *triple(b)])
            lines.append(table(["Bản", "P₁", "R₁", "F1₁", "CER₁", "P₂", "R₂", "F1₂"], rows))
        else:
            if split == "e4":
                lines.append("E4 chỉ có nhãn ngày và tiền dạng giá trị. Không có nhãn giờ hoặc nguyên chuỗi thời điểm và tiền. "
                             "CER bỏ trường đánh dấu không đọc được và không phân biệt hoa thường như bộ chấm E4.")
            else:
                lines.append("Nhãn máy của thầy có nhiễu. CER tên và địa chỉ chỉ để tham khảo, theo quy ước 10.11a bỏ phân biệt hoa thường "
                             "và khoảng trắng cạnh dấu câu. Không có lượt C v2.1 trên đủ 177 ảnh. Không tính macro bốn trường cho hai tập ngoài.")
            rows = []
            for r in two:
                if r["split"] != split:
                    continue
                field = {"date": "Ngày", "time": "Giờ", "total_cost_vnd": "Tiền"}[r["field"]]
                rows.append([NAMES[r["method"]], field, r.get("gt_fields"), r.get("pred_fields"), *triple(r),
                             *([number(r.get(f+"_cer")) for f in ("SELLER", "ADDRESS")] if field=="Ngày" else ["", ""])])
            lines.append(table(["Bản", "Trường", "Nhãn", "Dự đoán", "P", "R", "F1", "CER tên", "CER địa chỉ"], rows))
    lines.extend(["## Kết quả trên từng hóa đơn",
                  "P/R/F1 ở đây chấm cặp (ngày, tiền) như một giá trị. Chỉ coi cặp có giá trị khi có đủ hai phần. "
                  "Tỷ lệ đúng là số ảnh đúng chia số ảnh có đủ nhãn cần xét. Cột bốn trường dùng mẫu số riêng cho từng cấp. "
                  "Hai cột bốn trường trên dữ liệu ngoài chỉ để tham khảo. Cấp 1 của thầy đối chiếu chuỗi trong CSV, "
                  "trong đó tiền đã là số nguyên, khác chuỗi tiền in trên ảnh. E4 tính theo 30 ảnh, không phải 30 hóa đơn độc lập.",
                  "Thời gian là trung bình ms/ảnh từ nhật ký. A dùng CPU, B và C dùng T4. R3 cộng thời gian A + B + C24 trên từng ảnh, "
                  "chưa tính ghép. Hai tập mới dùng thời gian lưu từ đợt chuẩn bị dữ liệu cho A, B và C v1.0, "
                  "không bảo đảm cùng quy trình làm nóng. Xem [bảng hóa đơn](bang_hoa_don.csv)."])
    for split, title in SPLITS.items():
        lines.append("### "+title)
        rows = [[NAMES[r["method"]], *triple(r, "pair_"), fraction(r, "day_money_pct"), fraction(r, "cap1_pct"),
                 fraction(r, "cap2_pct"), number(r.get("ms"), 1)] for r in bills if r["split"] == split]
        lines.append(table(["Bản", "P", "R", "F1", "Ngày và tiền", "4 chuỗi", "4 giá trị", "ms/ảnh"], rows))
    key, expected, actual, amount = example
    lines.extend(["## Ví dụ tính tay · C v2.4 trên MC-OCR gt_v2",
                  f"Ảnh \x60{key}\x60 có nhãn \x60{expected}\x60 và dự đoán \x60{actual}\x60. "
                  f"Chuỗi khác nhau nên cấp 1 cộng một FP và một FN. Cả hai cho {amount:,} VND nên cấp 2 cộng một TP.",
                  f"Khi đọc số tiền, số nhãn có giá trị giảm từ {raw_cost['gt_fields']} xuống {value_cost['gt_fields']} "
                  f"và số dự đoán có giá trị giảm từ {raw_cost['pred_fields']} xuống {value_cost['pred_fields']} "
                  "do có chuỗi không chuyển được sang số nguyên. Bốn F1 dưới đây theo thứ tự tên, địa chỉ, thời điểm hoặc ngày, tiền.",
                  *worked(one, 1), *worked(two, 2)])
    return "\n\n".join(lines)+"\n"
