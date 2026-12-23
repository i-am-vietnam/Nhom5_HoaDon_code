"""G4b. Chỉ cấp 2 và R3 v2.5. Sửa lỗi gạch sát giờ tìm thấy ở 10.10."""
import re

from .normalize_business import normalize, normalize_time
from .v22_rules import combine

JOINED = re.compile(r"(?<![\d/.-])(\d{1,2}([/-])\d{1,2}\2\d{4})-(\d{1,2}:\d{2}(?::\d{2})?)(?![\d:])")


def separated(row):
    def insert(m):
        return m[1]+" - "+m[3] if normalize_time(m[3]) else m[0]
    stamp = row["fields"]["TIMESTAMP"]
    if not stamp:
        return row
    return dict(row, fields=dict(row["fields"], TIMESTAMP=JOINED.sub(insert, stamp)))


def normalize_v25(row):
    result = normalize(separated(row))
    result["raw"] = dict(row["fields"])
    return result


def r3_v25(a, b, c25, today):
    votes = {"A": separated(a), "B": separated(b), "C21": separated(c25)}
    result = combine(votes, "R3", today)
    result["raw"] = dict(c25["fields"])
    return result
