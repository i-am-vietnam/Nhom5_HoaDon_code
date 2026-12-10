"""Đo vòng mã hóa–giải mã và tạo hai ứng viên tokenizer Donut v2."""

import json

from rapidfuzz.distance import Levenshtein

MIN_EXACT = 0.995
MAX_UNK = 0.01


def encode(tokenizer, value):
    return tokenizer(value, add_special_tokens=False, verbose=False)["input_ids"]


def round_trip(tokenizer, targets, *, diagnose=False):
    exact = errors = characters = lost = token_count = unknown = longest = collisions = 0
    examples, traces = [], []
    for key, target in targets.items():
        ids = encode(tokenizer, target)
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        token_count += len(ids)
        longest = max(longest, len(ids) + 1)
        unknown += ids.count(tokenizer.unk_token_id)
        characters += len(target)
        exact += target == decoded
        if target == decoded:
            continue
        edits = Levenshtein.editops(target, decoded)
        errors += len(edits)
        missing = [edit.src_pos for edit in edits if edit.tag != "insert" and target[edit.src_pos].isspace()
                   and (edit.tag == "delete" or not decoded[edit.dest_pos].isspace())]
        lost += len(missing)
        row = {"image_id": key, "target": target, "decoded": decoded, "lost_spaces": len(missing)}
        if len(examples) < 10:
            examples.append(row)
        if diagnose:
            # Nếu hai đầu vào khác nhau có cùng IDs, không decoder nào biết đầu vào nào là đúng.
            for pos in missing:
                stripped = target[:pos] + target[pos + 1:]
                if encode(tokenizer, stripped) == ids:
                    collisions += 1
                    if len(traces) < 3:
                        traces.append({**row, "removed_space_at": pos, "without_space": stripped,
                                       "ids": ids, "tokens": tokenizer.convert_ids_to_tokens(ids)})
                    break
    if not targets or not token_count:
        raise ValueError("Không có chuỗi đích chứa token.")
    return {"sequences": len(targets), "exact": exact, "exact_rate": exact / len(targets),
            "cer": errors / characters if characters else 0.0, "lost_spaces": lost,
            "unk": unknown, "tokens": token_count, "unk_rate": unknown / token_count, "max_length": longest,
            "encode_collisions": collisions, "examples": examples, "traces": traces}


class BackendView:
    """Giao diện round-trip tối thiểu để chấm ứng viên trước khi lưu processor."""

    def __init__(self, backend):
        self.backend = backend
        self.unk_token_id = backend.token_to_id("<unk>")

    def __call__(self, value, *, add_special_tokens, **kwargs):
        return {"input_ids": self.backend.encode(value, add_special_tokens=add_special_tokens).ids}

    def decode(self, ids, *, skip_special_tokens, **kwargs):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def convert_ids_to_tokens(self, ids):
        return [self.backend.id_to_token(key) for key in ids]


def candidate_backends(legacy_backend, targets):
    from tokenizers import Tokenizer, decoders, pre_tokenizers

    configuration = json.loads(legacy_backend.to_str())
    if configuration["model"]["type"] != "Unigram":
        raise ValueError("Tokenizer Donut hiện tại cần có từ vựng Unigram.")
    vocab = configuration["model"]["vocab"]
    floor = min(score for _, score in vocab) - 1
    # Giữ nguyên ID của token gốc lẫn token đã thêm. Ký tự thiếu là phần dự phòng trong Unigram.
    for token in sorted(configuration["added_tokens"], key=lambda token: token["id"]):
        index, value = token["id"], token["content"]
        if index < len(vocab):
            if vocab[index][0] != value:
                raise ValueError(f"Token {value!r} xung đột tại ID {index}.")
        elif index == len(vocab):
            vocab.append([value, floor])
        else:
            raise ValueError(f"ID token không liên tiếp: {index}.")
    characters = {char for target in targets.values() for char in target}
    new_chars = sorted(characters - {piece for piece, _ in vocab})
    vocab.extend([char, floor] for char in new_chars)
    configuration["normalizer"] = None

    variants = {
        "metaspace_never": (pre_tokenizers.Metaspace(prepend_scheme="never"),
                            decoders.Metaspace(prepend_scheme="never")),
        "dau_cach_tuong_minh": (None, decoders.Fuse()),
    }
    return {name: Tokenizer.from_str(json.dumps({
        **configuration, "pre_tokenizer": json.loads(pre.__getstate__()) if pre else None,
        "decoder": json.loads(decoder.__getstate__()),
    }, ensure_ascii=False)) for name, (pre, decoder) in variants.items()}


def candidate_results(legacy_backend, train):
    backends = candidate_backends(legacy_backend, train)
    measurements = {name: round_trip(BackendView(backend), train) for name, backend in backends.items()}
    qualified = [name for name, scores in measurements.items()
                 if scores["exact_rate"] >= MIN_EXACT and scores["unk_rate"] <= MAX_UNK]
    if not qualified:
        raise ValueError(f"Không có tokenizer đạt khớp {MIN_EXACT:.1%} và <unk> ≤ {MAX_UNK:.0%}. "
                         f"Kết quả: {[(name, row['exact_rate'], row['unk_rate']) for name, row in measurements.items()]}")
    chosen = min(qualified, key=lambda name: (-measurements[name]["exact_rate"], measurements[name]["unk_rate"],
                                               measurements[name]["max_length"]))
    return chosen, backends[chosen], measurements
