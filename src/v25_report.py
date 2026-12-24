"""Bảng và biên bản 10.14, chỉ công bố sau khi chấm đủ các tập."""
from collections import defaultdict
from statistics import mean

from . import prf_levels as prf
from .build_gt_moi import json_bytes
from .test_v21 import digest, publish

FULL, REF, DIAG, CLEAN = "thay_test_636", "test_gt_v1", "C24_norm_v25", "thay_sach_v25"
NAMES = {"A": "A", "B": "B", "C": "C v1.0", "C24": "C v2.4", "R3_24": "R3+v2.4",
         "C25": "C v2.5", "R3_25": "R3+v2.5", DIAG: "v2.4 + normalize_v25 (bổ sung)"}
TITLES = {prf.MC: "MC-OCR gt_v2", REF: "MC-OCR gt_v1 (tham chiếu)", prf.SEEN: "test_seen",
          prf.UNSEEN: "test_unseen", prf.E4: "E4", prf.TEACHER: "Thầy · tập sạch 10.11a",
          FULL: "Thầy · toàn bộ, có giao với dữ liệu huấn luyện", CLEAN: "Thầy · sau đối chiếu v2.5"}


def timing(old, new):
    sessions = defaultdict(list)
    for k, a in old.items():
        b = new[k]
        session = a.get("session")
        pair = a["latency_ms"], b["latency_ms"]
        if session and session == b.get("session") and None not in pair:
            sessions[session].append(pair)
    # Nếu bị ngắt, báo riêng từng phiên, không ghép các lần đo khác phiên.
    return [dict(session=s, n=len(p), C24=mean(a for a, b in p), C25=mean(b for a, b in p))
            for s, p in sessions.items()]


def fmt(v, places=4):
    return "—" if v is None else f"{v:.{places}f}"


def metrics(r):
    return " / ".join(fmt(r.get(k)) for k in prf.METRICS) if r and "f1" in r else "—"


def report(lock, commit, tables, times, n_clean, n_jobs, extra):
    a, b, bills = tables
    raw = {(r["split"], r["method"]): r for r in a if r["field"] == "ALL"}
    value = {(r["split"], r["method"], r["field"]): r for r in b}
    receipts = {(r["split"], r["method"]): r for r in bills}
    out = ["# 10.14 · Kiểm thử Donut v2.5", "",
           f"Thẻ v2.5 tại `{commit}`. Chốt vòng {lock['epoch']} trước test, ngưỡng {lock['threshold']}. "
           f"Trọng số `{lock['checkpoint']}`. SHA-256 và phiên bản phiếu trong `logs/test_lock_v2.5.json`.", "",
           "| Vòng | F1 val MC | F1 val mới | Trung bình |",
           "|---:|---:|---:|---:|"]
    for state in lock["validation"]:
        m = state["metrics"]
        out.append(f"| {state['epoch']} | {m['mc_macro_f1']:.5f} | {m['moi_macro_f1']:.5f} | {m['mean_macro_f1']:.5f} |")
    out += ["", "## Phạm vi và cách tính", "",
            f"C v2.5 nhận {n_jobs} lượt ảnh duy nhất. Số lượt bổ sung trên tập thầy gồm "
            + ", ".join(f"{NAMES[m]} {n}" for m, n in extra.items())+". Dùng lại dự đoán đã lưu cho phần còn lại. "
            "Hai bản nhãn MC dùng cùng một lượt. Các tập có thể giao nhau, không cộng số ảnh giữa các bảng.",
            "", f"Trong 177 ảnh sạch gốc, {n_clean} ảnh qua đối chiếu thêm với train thầy v2.5. "
            "Tập đủ 636 chỉ để tham khảo do có ảnh đã dùng huấn luyện hoặc chọn mô hình. "
            "Nhãn thầy do máy tạo. CER tên và địa chỉ ngoài nhóm chỉ để tham khảo.",
            "", "Cấp 1 so chuỗi theo 10.12. CER là tổng số phép sửa chia tổng số ký tự nhãn. "
            "R3 giữ chuỗi thô của C tương ứng. Cấp 2 là đánh giá bổ sung được định nghĩa sau khi đã xem "
            "test các bản trước. Cấp này giữ SELLER và ADDRESS, so ngày và tiền nguyên. Giờ báo riêng. "
            "CER cấp 2 bổ sung dùng ngày dd/mm/yyyy và số nguyên VND, tổng bốn trường không gồm giờ. "
            "R3 chọn ngày và tiền theo đa số, nếu thiếu đa số lấy giá trị có đầu tiên theo thứ tự C, A, B.",
            "", "P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Mẫu số bằng 0 cho điểm 0. "
            "Macro-P, macro-R và macro-F1 là trung bình không trọng số của từng chỉ số trên bốn trường. "
            "Tỷ lệ đúng theo hóa đơn chỉ tính trên nhãn đủ các trường tương ứng. Dấu — là không áp dụng.",
            "", "G4b sửa lỗi gạch sát giờ phát hiện ở 10.10. Dùng normalize_v25 cho cấp 2 của v2.5, "
            "R3+v2.5 và dòng chẩn đoán v2.4. Riêng tập thầy dùng parse_thay_timestamp đối xứng, "
            "giữ giờ in SA/CH, dùng trực tiếp ngày ISO của R3. E4 không có nhãn giờ.",
            "", "## Độ trễ cùng phiên T4", "",
            "Đơn vị ms/ảnh, lô 1, làm nóng 10 ảnh val. Ghép các ảnh thầy được đo mới ở cả hai bản "
            "trong cùng phiên. Cột ms trong bảng hóa đơn bao gồm thời gian đã lưu, R3 cộng A+B+C. "
            "A chạy CPU, B và C chạy T4.", ""]
    if not times:
        out.append("Không có cặp cùng phiên. Không dùng các lượt cũ để thay thế.")
    for i, r in enumerate(times, 1):
        out.append(f"- Phiên {i} có {r['n']} cặp. C v2.4 {r['C24']:.2f} ms/ảnh, C v2.5 {r['C25']:.2f} ms/ảnh.")
    for s, title in TITLES.items():
        if (s, "C25") not in receipts:
            continue
        n = receipts[s, "C25"]["n"]
        out += ["", f"## {title} · {n} ảnh", ""]
        internal = (s, "C25") in raw
        if internal:
            out += ["| Phương pháp | Macro P/R/F1 cấp 1 | CER 1 | Macro P/R/F1 cấp 2 | CER 2 | Ngày và tiền % | Cả 4 cấp 1 % | Cả 4 cấp 2 % |",
                    "|---|---|---:|---|---:|---:|---:|---:|"]
        else:
            out += ["| Phương pháp | Ngày P/R/F1 | Giờ P/R/F1 | Tiền P/R/F1 | Ngày và tiền % |", "|---|---|---|---|---:|"]
        for m, name in NAMES.items():
            r = receipts[s, m]
            line = [name]
            if internal:
                first = raw.get((s, m), {})
                second = value[s, m, "ALL"]
                line += [metrics(first), fmt(first.get("cer")), metrics(second), fmt(second["cer"])]
            else:
                line += [metrics(value[s, m, f]) for f in ("date", "time", "total_cost_vnd")]
            line.append(fmt(r["day_money_pct"], 2))
            if internal:
                line += [fmt(r.get(k), 2) for k in ("cap1_pct", "cap2_pct")]
            out.append("| "+" | ".join(line)+" |")
        if internal:
            old, diag, new = [value[s, m, "ALL"]["f1"] for m in ("C24", DIAG, "C25")]
            out += ["", f"Chênh lệch macro-F1 cấp 2 khi đổi chuẩn hóa trên v2.4 là {diag-old:+.5f}. "
                    f"Khi giữ cùng chuẩn hóa và đổi mô hình là {new-diag:+.5f}. Tổng cộng {new-old:+.5f}."]
        out += ["", "Lỗi dự đoán đơn theo phương pháp (giữ trong mẫu) gồm "
                + ", ".join(f"{NAMES[m]} {receipts[s, m]['errors']}" for m in ("A","B","C","C24","C25"))+"."]
    return "\n".join(out)+"\n"


def finish(root, done, commit, lock, tables, old, new, n_clean, n_jobs, extra):
    times = timing(old, new)
    for row in tables[2]:
        if row["split"] == FULL and row["method"] in ("C24", "C25") and len(times) == 1:
            row.update(same_session_n=times[0]["n"], same_session_ms=times[0][row["method"]])
    note = report(lock, commit, tables, times, n_clean, n_jobs, extra)
    files = {f"bang_v25_{name}.csv": prf.csv_table(rows)
             for name, rows in zip(("cap1", "cap2", "hoa_don"), tables, strict=True)}
    files["BAO_CAO_10_14.md"] = note.encode()
    for name, content in files.items():
        publish(root/"results"/name, content)
    info = dict(commit=commit, sha256={name: digest(root/"results"/name) for name in files},
                sizes={r["split"]: r["n"] for r in tables[2]}, same_session=times,
                C25_jobs=n_jobs, additional=extra, clean_after_training_check=n_clean)
    publish(done, json_bytes(info))
    print("BAO CAO 10.14", commit, "• đủ bốn tệp trong", root/"results")
    print("Cỡ mẫu", info["sizes"], "• qua đối chiếu train thầy", n_clean, "• cùng phiên", times)
    for split in info["sizes"]:
        print(split, "• đúng ngày và tiền (%)",
              " | ".join(f"{r['method']} {fmt(r['day_money_pct'], 2)}" for r in tables[2] if r["split"] == split))
    for i, rows in enumerate(tables[:2], 1):
        print("MC-OCR gt_v2 • macro-F1 cấp", i,
              " | ".join(f"{r['method']} {fmt(r['f1'])}" for r in rows if r["split"] == prf.MC and r["field"] == "ALL"))
    print("Dừng. Không chạy lại, không thay checkpoint.")
