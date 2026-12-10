"""Tách và cảnh báo các đề xuất sửa nhãn từ ghi chú H1."""

import re
import unicodedata

from rapidfuzz.fuzz import ratio, partial_ratio

from .config import FIELDS
from .evaluate import without_diacritics
from .normalize_business import normalize_amount, normalize_date

EXPLICIT = r"(?P<field>seller|address|timestamp|total_cost)[ \t]*[:=]"
ADDRESS = r"(?P<ADDRESS>dia\s+chi|d[./ \t-]*c\.?)[ \t]*:"
SELLER = r"(?P<SELLER>nguoi\s+ban|ten\s+cua\s+hang|ten\s+nguoi\s+ban|don\s+vi\s+ban)[ \t]*:"
TIMESTAMP = (r"(?P<TIMESTAMP>thoi\s+gian|ngay(?:\s+(?:gio|ban|mua|lap))?)"
             r"(?:[ \t]*:|(?=[ \t]+\d{1,2}[/.-]\d))")
TOTAL_COST = (
    r"(?P<TOTAL_COST>tong(?:\s+so)?(?:\s+(?:tien|cong))?(?:\s+phai)?"
    r"(?:\s+(?:thanh\s+toan|t[. \t]+toan))?|thanh\s+toan|thanh\s+tien|grand\s+total|total)"
    r"(?:[ \t]+\([^:\r\n]{1,35}\))?(?:[ \t]+vnd)?(?:[ \t]*:|(?=[ \t]+[-−+]?\d))"
)
PREFIX = re.compile(rf"(?<![\w])(?:{EXPLICIT}|{ADDRESS}|{SELLER}|{TIMESTAMP}|{TOTAL_COST})")
DATE_LIKE = re.compile(r"(?<!\d)\d{1,2}(?:[/.-](?:\d{1,2}[/.-]\d{2,4}|\d{5,6})|/(?:0?[1-9]|1[0-2]))"
                       r"(?!\d|[/.-]\d)")
MONEY = re.compile(r"(?<!\d)[-−+]?\d+(?:[.,]\d+|[ \t]+\d{3}(?!\d))*")
THOUSANDS = re.compile(r"(?<=\d)[.,](?=\d{3}(?!\d))")
GLYPHS = str.maketrans({"B": "8", "O": "0", "I": "1", "L": "1", "S": "5", "Z": "2", "G": "6"})
DESCRIPTIVE = re.compile(r"^(?:sua|sai|them chu|thieu chu|bo sung|anh mo)\b")
KEYWORDS = {
    "ADDRESS": re.compile(r"\b(?:dia chi|d\s*c|duong|phuong|quan|huyen|xa|tinh|thanh pho)\b"),
    "TIMESTAMP": re.compile(r"\b(?:ngay|thoi gian)\b"),
    "TOTAL_COST": re.compile(r"\b(?:tong|thanh toan|grand total|total)\b"),
}


def folded(text):
    return " ".join(without_diacritics(text).casefold().split())


def match_prefixes(text):
    # Dùng chữ bỏ dấu để tìm tiền tố nhưng cắt trên văn bản H1 gốc.
    chunks, offsets = [], []
    for offset, char in enumerate(text):
        letters = without_diacritics(char).casefold()
        chunks.append(letters)
        offsets.extend([offset] * len(letters))
    for match in PREFIX.finditer("".join(chunks)):
        explicit = match.lastgroup == "field"
        field = match.group("field").upper() if explicit else match.lastgroup
        yield offsets[match.start()], offsets[match.end() - 1] + 1, field, explicit


def infer_field(value, old_fields, code):
    text = folded(value)
    if DESCRIPTIVE.search(text):
        return None, "Ghi chú mô tả. Cần xác nhận trường và chép lại toàn bộ giá trị."
    keywords = [field for field, pattern in KEYWORDS.items() if pattern.search(text)]
    if DATE_LIKE.search(text) and "TIMESTAMP" not in keywords:
        keywords.append("TIMESTAMP")
    if len(keywords) == 1:
        return keywords[0], "Suy luận từ từ khóa hoặc mẫu ngày. Cần đối chiếu ảnh."
    if len(keywords) > 1:
        return None, "Có dấu hiệu của nhiều trường. Cần tách và xác minh."

    scores = []
    for field in FIELDS:
        old = folded(old_fields.get(field))
        similarity = max(ratio(text, old), 0.87 * partial_ratio(text, old)) if old and len(text) >= 5 else 0
        scores.append((similarity, field))
    (best, field), (second, _) = sorted(scores, reverse=True)[:2]
    if best >= 70 and best - second >= 12:
        return field, f"Suy luận do gần GT cũ của {field} ({best:.0f}/100). Cần đối chiếu ảnh."
    if re.fullmatch(r"[-−+]?(?:\d+(?:[., ]\d{3})+|[1-9]\d{3,7})(?:\s*(?:d|vnd))?", text):
        return "TOTAL_COST", "Suy luận từ dạng số tiền. Cần đối chiếu ảnh."
    if code in {"THIEU_DONG", "SAI_TRUONG"}:
        missing = [field for field in FIELDS if not folded(old_fields.get(field))]
        if len(missing) == 1:
            return missing[0], f"Suy luận do {code} và chỉ {missing[0]} trống trong GT cũ."
    return None, "Không đủ bằng chứng để xác định trường. Cần người duyệt chọn."


def infer_values(value, old_fields, code):
    chunks = [part for part in re.split(r"\r?\n|\|\|\||;", value) if part.strip()]
    proposed = [(*infer_field(part, old_fields, code), part) for part in chunks]
    known = {field for field, _, _ in proposed if field is not None}
    if len(known) > 1:
        return [(field, part, reason) for field, reason, part in proposed]
    field, reason = infer_field(value, old_fields, code)
    return [(field, value, reason)]


def split_values(text, old_fields, code, *, final=False):
    """Trả các bộ (trường đề xuất, giá trị gốc, lý do). Trường mơ hồ trả None."""
    if text is None or not str(text).strip():
        return []
    text = str(text)
    code = str(code or "").strip().upper()
    markers = list(match_prefixes(text))
    if final and any(explicit for _, _, _, explicit in markers):
        markers = [marker for marker in markers if marker[3]]
    boundaries = []
    for marker in markers:
        _, _, field, explicit = marker
        # Ví dụ TOTAL_COST: Tổng thanh toán 85.000đ, nhãn chỉ có một giá trị.
        if boundaries and not explicit and boundaries[-1][2] == field:
            continue
        boundaries.append(marker)

    if not boundaries:
        if final:
            return [(None, text, "Cột gia_tri_cuoi thiếu tiền tố trường.")]
        return infer_values(text, old_fields, code)
    rows = []
    before = text[:boundaries[0][0]]
    if before.strip():
        if final:
            rows.append((None, before, "Có nội dung chưa gán trường trước tiền tố đầu tiên."))
        else:
            rows.extend(infer_values(before, old_fields, code))
    for index, (start, prefix_end, field, explicit) in enumerate(boundaries):
        stop = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        value = text[prefix_end if explicit else start:stop]
        if explicit and value.startswith(" "):
            value = value[1:]
        if stop != len(text):
            value = re.sub(r"(?:\r?\n|[ \t])$", "", value)
        if explicit:
            reason = f"Tiền tố {field}."
        else:
            reason = f"Tiền tố hoặc từ khóa của {field}. Giữ nguyên cụm đầu để người duyệt đối chiếu ảnh."
        rows.append((field, value, reason))
    return rows


def last_money(value):
    matches = MONEY.findall(value)
    return matches[-1] if matches else ""


def signed_amount(token):
    sign = -1 if token.startswith(("-", "−")) else 1
    magnitude = normalize_amount(re.sub(r"[ \t]", "", token).lstrip("-−+"))
    return None if magnitude is None else sign * magnitude


def accent_count(word):
    return sum(unicodedata.category(char) == "Mn" or char in "đĐ"
               for char in unicodedata.normalize("NFD", word))


def lost_accents(old, new):
    old_words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", old).casefold())
    new_words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", new).casefold())
    counts = {}
    for word in old_words:
        plain = without_diacritics(word)
        counts[plain] = max(counts.get(plain, 0), accent_count(word))
    return any(accent_count(word) < counts.get(without_diacritics(word), 0) for word in new_words)


def ocr_confusion(old, new):
    old_tokens = {token for token in re.findall(r"\w+", without_diacritics(old).upper())}
    new_tokens = set(re.findall(r"\w+", without_diacritics(new).upper()))
    if "ONH" in new_tokens - old_tokens:
        return True
    previous = {token.translate(GLYPHS) for token in old_tokens - new_tokens if len(token) > 1}
    return any(len(token) > 1 and token.translate(GLYPHS) in previous
               and any(char.isdigit() for char in token.translate(GLYPHS))
               for token in new_tokens - old_tokens)


def warnings_for(field, old, new):
    """Chỉ thêm cờ để người duyệt kiểm tra, giữ nguyên giá trị."""
    old, new = str(old or ""), str(new or "")
    warnings = []
    if new.strip().casefold() == "null":
        return ["Đề xuất xóa toàn bộ giá trị"]
    if field == "TOTAL_COST":
        before, after = last_money(old), last_money(new)
        old_amount, new_amount = signed_amount(before), signed_amount(after)
        if old_amount is not None and new_amount is not None and old_amount != new_amount:
            warnings.append("Số tiền mới khác số cũ")
        if new.strip() and new_amount is None:
            warnings.append("Số tiền mới chưa rõ định dạng")
        old_seps, new_seps = set(THOUSANDS.findall(before)), set(THOUSANDS.findall(after))
        if old_seps and new_seps and old_seps != new_seps:
            warnings.append("Đổi dấu phân cách nghìn")
    if field == "TIMESTAMP":
        before, after = normalize_date(old), normalize_date(new)
        if new.strip() and after is None:
            warnings.append("Ngày sai định dạng hoặc không hợp lệ")
        if before and after and before != after:
            warnings.append("Ngày mới khác ngày cũ")
    if lost_accents(old, new):
        warnings.append("Có thể mất dấu tiếng Việt")
    if ocr_confusion(old, new):
        warnings.append("Có dấu hiệu lỗi OCR")
    if new != " ".join(new.split()):
        warnings.append("Có xuống dòng hoặc khoảng trắng thừa")
    return warnings
