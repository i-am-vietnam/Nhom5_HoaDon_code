"""Gợi ý mã lỗi từ nhãn, dự đoán và bằng chứng đã lưu sau lượt test."""

from collections import Counter
import re

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .eval_detection import iou
from .normalize_business import DATE, NUMBER, TIME, normalize_amount, normalize_date, normalize_time
from .text_utils import clean


def phrase(value):
    return (clean(value) or "").casefold()


def contains_phrase(value, part):
    return bool(part and re.search(rf"(?<!\w){re.escape(part)}(?!\w)", value))


def repeated(value, copies):
    words = re.findall(r"\w+(?:[.,/:-]\w+)*", phrase(value))
    for size in range(1, len(words) // copies + 1):
        for start in range(len(words) - copies * size + 1):
            chunk = words[start:start + size]
            if words[start:start + copies * size] == chunk * copies:
                return " ".join(chunk)
    return None


def other_fields(truth, field):
    return [(key, normalized) for key, value in truth.get("fields", {}).items()
            if key != field and (normalized := phrase(value))]


def field_boxes(record, field):
    return [box for box in record.get("boxes", []) if box.get("label") == field]


def coordinates(line):
    if line.get("bbox") is not None:
        return line["bbox"]
    if line.get("polygon"):
        xs, ys = zip(*line["polygon"])
        return min(xs), min(ys), max(xs), max(ys)
    return None


def overlap(left, right):
    left, right = coordinates(left), coordinates(right)
    return iou(left, right) if left is not None and right is not None else 0.0


def read_lines(ocr):
    if ocr is None or ocr.get("error") or not isinstance(ocr.get("lines"), list):
        return None
    return [line for line in ocr["lines"] if clean(line.get("text"))]


def chosen_code(field):
    return {"TOTAL_COST": "CHON_SAI_TONG_TIEN", "TIMESTAMP": "SAI_NGAY"}.get(field, "SAI_LOP")


def same_line(left, right):
    if coordinates(left) is not None and coordinates(right) is not None:
        return overlap(left, right) >= 0.5
    return bool(phrase(left.get("text")) and phrase(left.get("text")) == phrase(right.get("text")))


def classify_a(field, expected, actual, truth, pred, ocr):
    lines = read_lines(ocr)
    selected = field_boxes(pred, field)
    targets = [box for box in field_boxes(truth, field) if clean(box.get("text"))] or [{"text": expected}]
    if lines is None or ocr.get("partial"):
        paired = match_regions(targets, selected)
        if actual and len(paired) == len(targets) == len(selected) and all(
            fuzz.ratio(phrase(targets[index]["text"]), phrase(box.get("text"))) >= 80
            for index, box in paired.items()
        ):
            if len(selected) > 1 and Counter(clean(box["text"]) for box in selected) == Counter(
                clean(box["text"]) for box in targets
            ):
                return "GHEP_SAI_DONG", "CAO", "Các dòng A đã gán khớp hộp và văn bản GT, chuỗi ghép khác GT."
            return "DOC_SAI_KY_TU", "CAO", "Các dòng A đã gán cùng vùng GT (IoU ≥ 0,50) và có lỗi ký tự."
        code = "DOC_SAI_KY_TU" if actual else "BO_SOT_VUNG"
        return code, "THAP", "Thiếu cache PP-OCR đầy đủ của ảnh để đối chiếu các dòng đã đọc và đã gán."

    chosen_correctly = []
    missing, multiple = 0, False
    for target in targets:
        target_text = phrase(target["text"])
        similar = [line for line in lines if fuzz.ratio(target_text, phrase(line["text"])) >= 80]
        if not similar:
            missing += 1
            continue
        by_position = [line for line in similar if overlap(line, target) >= 0.5]
        candidates = by_position or similar
        best = max(candidates, key=lambda line: (overlap(line, target), fuzz.ratio(target_text, phrase(line["text"]))))
        multiple |= len(candidates) > 1
        chosen_correctly.append(any(same_line(box, best) for box in selected))

    if missing:
        positioned = any(overlap(line, target) >= 0.5 for line in lines for target in targets)
        confidence = "THAP" if multiple or any(chosen_correctly) or positioned else "CAO"
        return "BO_SOT_VUNG", confidence, (
            f"Cache PP-OCR thiếu dòng đạt độ tương đồng 80% cho {missing}/{len(targets)} dòng GT."
            + (" Có thêm dấu hiệu ở các dòng đã nhận diện." if confidence == "THAP" else "")
        )
    if not all(chosen_correctly) or len(selected) > len(targets):
        confidence = "THAP" if multiple or any(chosen_correctly) or (actual and not selected) else "CAO"
        return chosen_code(field), confidence, "Cache PP-OCR có dòng gần với GT. Luật gán đã bỏ hoặc chọn khác dòng."
    if Counter(clean(box.get("text")) for box in selected) == Counter(clean(box["text"]) for box in targets):
        return "GHEP_SAI_DONG", "THAP" if multiple else "CAO", "Các dòng đã chọn khớp GT, chuỗi ghép khác GT."
    return "DOC_SAI_KY_TU", "THAP" if multiple else "CAO", "Luật gán chọn đúng dòng gần với GT, văn bản OCR còn sai ký tự."


def match_regions(targets, detected):
    """Ghép riêng từng hộp, mỗi hộp dự đoán được dùng tối đa một lần."""
    candidates = []
    for target in targets:
        overlaps = [(overlap(target, box), index) for index, box in enumerate(detected)]
        candidates.append([index for score, index in sorted(overlaps, reverse=True) if score >= 0.5])
    assigned = {}

    def assign(target_index, seen):
        for index in candidates[target_index]:
            if index in seen:
                continue
            seen.add(index)
            if index not in assigned or assign(assigned[index], seen):
                assigned[index] = target_index
                return True
        return False

    for target_index in range(len(targets)):
        assign(target_index, set())
    return {target_index: detected[index] for index, target_index in assigned.items()}


def clips_target(target, detected):
    # B v1.0 cắt rộng thêm 3 px theo x và 2 px theo y.
    gx0, gy0, gx1, gy1 = coordinates(target)
    dx0, dy0, dx1, dy1 = coordinates(detected)
    return (gx0 < dx0 - 3 or gy0 < dy0 - 2 or gx1 > dx1 + 3 or gy1 > dy1 + 2)


def classify_b(field, expected, actual, truth, pred, oracle):
    targets = field_boxes(truth, field)
    detected = field_boxes(pred, field)
    if (not targets or not isinstance(pred.get("boxes"), list)
            or any(coordinates(box) is None for box in targets + pred["boxes"])):
        return "KHAC", "THAP", "Thiếu tọa độ hộp GT hoặc YOLO để đối chiếu vùng."

    matches = match_regions(targets, detected)
    missing, wrong_class, cuts, text_differences = 0, 0, 0, 0
    other_boxes = [box for box in pred["boxes"] if box.get("label") != field]
    oracle_value = clean(oracle.get("fields", {}).get(field)) if oracle and not oracle.get("error") else None
    oracle_matches = match_regions(targets, field_boxes(oracle, field)) if oracle_value else {}
    oracle_cer = Levenshtein.distance(expected, oracle_value) / len(expected) if oracle_value else None
    oracle_good = oracle_cer is not None and oracle_cer <= 0.05
    for index, gt_box in enumerate(targets):
        predicted = matches.get(index)
        if predicted is None:
            if any(overlap(gt_box, box) >= 0.5 for box in other_boxes):
                wrong_class += 1
            else:
                missing += 1
            continue
        gt_text, predicted_text = clean(gt_box.get("text")), clean(predicted.get("text"))
        if gt_text == predicted_text:
            continue
        oracle_text = clean(oracle_matches.get(index, {}).get("text"))
        if oracle_text is None and len(targets) == 1:
            oracle_text = oracle_value
        line_good = bool(gt_text and oracle_text and Levenshtein.distance(gt_text, oracle_text) / len(gt_text) <= 0.05)
        if oracle_good and line_good and clips_target(gt_box, predicted):
            cuts += 1
        else:
            text_differences += 1

    if missing or wrong_class:
        confidence = "THAP" if sum(bool(n) for n in (missing, wrong_class, cuts, text_differences)) > 1 else "CAO"
        code = "BO_SOT_VUNG" if missing else "SAI_LOP"
        reasons = []
        if missing:
            reasons.append(f"{missing} vùng GT thiếu hộp YOLO riêng có IoU ≥ 0,50")
        if wrong_class:
            reasons.append(f"{wrong_class} vùng GT khớp hộp YOLO lớp khác ở IoU ≥ 0,50")
        if cuts or text_differences:
            reasons.append("các vùng đã ghép còn khác văn bản")
        return code, confidence, ". ".join(reasons) + "."
    gt_lines = Counter(clean(box.get("text")) for box in targets)
    matched_lines = Counter(clean(box.get("text")) for box in matches.values())
    if None not in gt_lines and gt_lines == matched_lines:
        return "GHEP_SAI_DONG", "CAO", "Các dòng ở hộp đã ghép khớp GT. Chuỗi ghép có thứ tự hoặc số dòng khác."
    if oracle_good and (cuts or text_differences):
        reason = f"VietOCR trên hộp GT có CER {oracle_cer:.2%}, văn bản trên vùng YOLO đã ghép còn sai."
        if cuts:
            reason += f" Hộp YOLO thiếu mép ở {cuts} dòng đã đối chiếu."
        if text_differences:
            reason += f" Chưa đủ bằng chứng vùng cắt ở {text_differences} dòng khác GT."
        return "CAT_MAT_CHU", "THAP" if text_differences else "CAO", reason
    if not oracle_value:
        return "DOC_SAI_KY_TU", "THAP", "Vùng khớp đúng lớp. Thiếu kết quả VietOCR trên hộp GT để phân biệt lỗi đọc và cắt."
    return "DOC_SAI_KY_TU", "THAP" if oracle_good else "CAO", (
        f"Vùng khớp đúng lớp. VietOCR trên hộp GT có CER {oracle_cer:.2%}."
    )


def ocr_supports(value, lines):
    text = phrase(value)
    available = [phrase(line["text"]) for line in lines]
    if any(fuzz.ratio(text, line) >= 80 for line in available):
        return True
    return contains_phrase(" ".join(available), text)


def amount_on_receipt(amount, lines):
    for line in lines:
        text = TIME.sub(" ", DATE.sub(" ", line["text"]))
        for match in NUMBER.finditer(text):
            token = match.group()
            if normalize_amount(token) == amount and (
                "." in token or "," in token or re.search(r"\b(?:tiền|giá|tổng|vnd|đồng|vnđ)\b|₫", text, re.I)
            ):
                return True
    return False


def classify_c(field, expected, actual, truth, ocr):
    if not actual:
        return "BO_SOT_VUNG", "CAO", "GT có giá trị, Donut bỏ trống trường."
    alternatives = [key for key, value in other_fields(truth, field) if value == phrase(actual)]
    candidates = []
    if loop := repeated(actual, 3):
        candidates.append(("DONUT_SINH_SAI", "CAO", f"Donut lặp liền cụm «{loop}» ít nhất ba lần."))
    if alternatives:
        candidates.append(("SAI_LOP", "CAO", f"Chuỗi Donut trùng giá trị GT của trường {', '.join(alternatives)}."))
    lines = read_lines(ocr)
    if not expected:
        if not alternatives:
            candidates.append(("DONUT_SINH_SAI", "THAP", "Donut sinh giá trị cho trường GT trống."))
    elif field == "TOTAL_COST":
        wanted, predicted = normalize_amount(expected), normalize_amount(actual)
        if wanted is not None and predicted is not None and wanted != predicted and lines is not None:
            if amount_on_receipt(predicted, lines):
                candidates.append(("CHON_SAI_TONG_TIEN", "CAO", "Số tiền khác GT xuất hiện trong các dòng PP-OCR."))
    elif field == "TIMESTAMP":
        differences = []
        recognized = True
        for label, normalize in (("ngày", normalize_date), ("giờ", normalize_time)):
            wanted, predicted = normalize(expected), normalize(actual)
            if wanted and predicted and wanted != predicted:
                differences.append(label)
                recognized &= bool(lines and any(normalize(line["text"]) == predicted for line in lines))
        if differences:
            candidates.append(("SAI_NGAY", "CAO" if recognized else "THAP",
                               f"{' và '.join(differences).capitalize()} Donut đọc khác giá trị GT."))
    full_ocr = lines is not None and not ocr.get("partial")
    if full_ocr and not ocr_supports(actual, lines):
        if not candidates or all(code != "CHON_SAI_TONG_TIEN" for code, _, _ in candidates):
            if not any(code == "DONUT_SINH_SAI" for code, _, _ in candidates):
                candidates.insert(0, ("DONUT_SINH_SAI", "THAP", "Cache PP-OCR chưa có nội dung tương ứng để kiểm chứng."))

    if candidates:
        code, confidence, reason = candidates[0]
        if len(candidates) > 1 or len(alternatives) > 1:
            confidence = "THAP"
            reason = " ".join(item[2] for item in candidates)
    else:
        code, confidence, reason = "DOC_SAI_KY_TU", "THAP", "Chuỗi Donut sai khác GT, cần đối chiếu ký tự trên ảnh."
    if not full_ocr and confidence == "THAP":
        reason += " Thiếu cache PP-OCR đầy đủ của ảnh."
    return code, confidence, reason


def classify(method, detail, truth, pred, *, oracle=None, ocr=None):
    """Trả mã lỗi gợi ý, mức tin cậy và lý do cho một trường sai."""
    field, expected, actual = detail["field"], detail["gt"], detail["pred"]
    if loop := repeated(expected, 2):
        return "KHAC", "THAP", f"Nghi nhãn sai. GT có cụm lặp liền «{loop}»."
    for key, value in other_fields(truth, field):
        if contains_phrase(phrase(expected), value):
            return "KHAC", "THAP", f"Nghi nhãn sai. GT chứa trọn giá trị GT của trường {key}."
    if pred.get("error") and not (method == "C" and pred["error"] == "parse_fail"):
        return "KHAC", "THAP", f"Ảnh có lỗi suy luận ({pred['error']}). Thiếu bằng chứng ở mức trường."
    if method == "C":
        return classify_c(field, expected, actual, truth, ocr)
    if not expected:
        return "KHAC", "THAP", "GT để trống trường, cần đối chiếu dự đoán thừa trên ảnh."
    if method == "A":
        return classify_a(field, expected, actual, truth, pred, ocr)
    if method == "B":
        return classify_b(field, expected, actual, truth, pred, oracle)
    raise ValueError(f"Phương pháp không hợp lệ {method!r}")
