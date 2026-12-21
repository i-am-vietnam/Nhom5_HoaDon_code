"""Hậu xử lý ngày và tiền. Không thay đổi dự đoán thô."""
from collections import Counter
from datetime import date

from .normalize_business import normalize, tidy

RULES = ("R0", "R1", "R2", "R3", "R4")
DAY, MONEY = "date", "total_cost_vnd"
FLAGS = {"tien_qua_nho": MONEY, "tien_lech": MONEY, "ngay_khong_hop_le": DAY,
         "ngay_tuong_lai": DAY, "ngay_lech": DAY, "thieu_ngay": DAY, "thieu_tien": MONEY}


def choose(rule, field, c, a, b):
    if rule == "R0":
        return c
    if rule == "R1":
        return c if c is not None else a
    if rule == "R4" and field == DAY:
        return a if a is not None else c
    votes = [v for v in (c, a, b) if v is not None]
    if rule in ("R3", "R4") and votes:
        value, count = Counter(votes).most_common(1)[0]
        if count >= 2:
            return value
    if rule not in ("R2", "R3", "R4"):
        raise ValueError(rule)
    return votes[0] if votes else None


def combine(pred, rule, today):
    if len({pred[m]["image_id"] for m in ("C21", "A", "B")}) != 1:
        raise ValueError("Khác mã ảnh.")
    values = [normalize(pred[m]) for m in ("C21", "A", "B")]
    out = dict(values[0])
    flags = []
    for field in (DAY, MONEY):
        candidates = [v[field] for v in values]
        selected = choose(rule, field, *candidates)
        out[field] = selected
        if selected is None:
            flags.append("thieu_ngay" if field == DAY else "thieu_tien")
        elif any(v is not None and v != selected for v in candidates):
            flags.append("ngay_lech" if field == DAY else "tien_lech")
    if out[MONEY] is not None and out[MONEY] < 1000:
        flags.append("tien_qua_nho")
    if out[DAY] is not None:
        if date.fromisoformat(out[DAY]) > today:
            flags.append("ngay_tuong_lai")
    else:
        sources = values[:{"R0": 1, "R1": 2, "R4": 2}.get(rule, 3)]
        if any(tidy(v["raw"]["TIMESTAMP"]) for v in sources):
            flags.append("ngay_khong_hop_le")
    out["flags"] = list(dict.fromkeys(out["flags"]+flags))
    return out
