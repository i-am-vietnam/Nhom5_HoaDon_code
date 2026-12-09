"""Kiểm tra định dạng đích, token chưa biết và quy tắc chọn checkpoint."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.config import FIELDS
from src.donut_prepare import STRUCTURAL_TOKENS, adapt_tokenizer, parse_sequence, target_sequence
from src.donut_train import encoded_labels, is_oom, rank_score


class DonutTest(unittest.TestCase):
    def test_target_preserves_raw_fields_and_has_all_tags(self):
        fields = dict.fromkeys(FIELDS)
        fields.update(SELLER="A & B", TOTAL_COST="250.000đ")
        sequence = target_sequence(fields)
        self.assertEqual(sequence, "<s_seller>A & B</s_seller><s_address></s_address>"
                                  "<s_timestamp></s_timestamp><s_total_cost>250.000đ</s_total_cost>")
        self.assertEqual(parse_sequence(sequence), (fields, True))
        self.assertEqual(parse_sequence("dòng không có thẻ"), (dict.fromkeys(FIELDS), False))
        self.assertEqual(parse_sequence("<s_seller></s_seller>"), (dict.fromkeys(FIELDS), True))

    def test_unknown_spans_are_ranked_and_added_then_remeasured(self):
        class Tokenizer:
            unk_token_id = 0
            is_fast = True

            def __init__(self):
                self.known = {"a"}

            def add_special_tokens(self, tokens, **kwargs):
                self.stated_tags = tokens["extra_special_tokens"]

            def __call__(self, text, **kwargs):
                if text in self.known:
                    return {"input_ids": [1], "offset_mapping": [(0, len(text))]}
                return {"input_ids": [int(c in self.known) for c in text],
                        "offset_mapping": [(i, i + 1) for i in range(len(text))]}

            def add_tokens(self, tokens):
                self.known.update(tokens)
                return len(tokens)

            def __len__(self):
                return len(self.known)

        tokenizer = Tokenizer()
        backend = SimpleNamespace(AddedToken=lambda span, **kwargs: span)
        with patch.dict("sys.modules", tokenizers=backend):
            report = adapt_tokenizer(tokenizer, ["aậậử", "a"])
        self.assertEqual(tokenizer.stated_tags, STRUCTURAL_TOKENS)
        self.assertEqual(report["before"]["top_30"], [("ậ", 2), ("ử", 1)])
        self.assertEqual(report["before"]["top_30_words"], [("aậậử", 3)])
        self.assertEqual(report["after"]["unk"], 0)
        self.assertEqual(report["after"]["max_length"], 2)

    def test_target_length_counts_eos_without_cutting(self):
        class Tokenizer:
            eos_token_id = 15

            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(len(text)))}

        labels, length = encoded_labels(Tokenizer(), {"a": {"target": "abc"}, "b": {"target": "x"}})
        self.assertEqual(labels, {"a": [0, 1, 2, 15], "b": [0, 15]})
        self.assertEqual(length, 4)

    def test_rank_uses_macro_f1_then_lower_cer(self):
        self.assertGreater(rank_score({"macro_f1": .7, "cer": .3}), rank_score({"macro_f1": .7, "cer": .4}))
        self.assertGreater(rank_score({"macro_f1": .8, "cer": .9}), rank_score({"macro_f1": .7, "cer": .1}))
        self.assertTrue(is_oom(RuntimeError("CUDA out of memory")))
        self.assertFalse(is_oom(RuntimeError("image not found")))
