import unittest

from src.donut_tokenizer import BackendView, candidate_results, round_trip


class TokenizerRoundTripTests(unittest.TestCase):
    def test_manufactured_collision_proves_encode_is_lossy(self):
        class Tokenizer:
            unk_token_id = 99

            def __call__(self, value, **kwargs):
                return {"input_ids": [ord(char) for char in value if char != " "]}

            def decode(self, ids, **kwargs):
                return "".join(map(chr, ids))

            def convert_ids_to_tokens(self, ids):
                return list(map(chr, ids))

        result = round_trip(Tokenizer(), {"one": "A B", "two": "C"}, diagnose=True)
        self.assertEqual(result["exact_rate"], 0.5)
        self.assertEqual(result["cer"], 0.25)
        self.assertEqual(result["lost_spaces"], 1)
        self.assertEqual(result["encode_collisions"], 1)

    def test_candidates_keep_token_ids_and_restore_vietnamese_spacing(self):
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

        pieces = [("<unk>", 0.0), ("▁", -1.0), ("a", -2.0), ("T", -2.0)]
        legacy = Tokenizer(models.Unigram(pieces, unk_id=0))
        legacy.pre_tokenizer = pre_tokenizers.Metaspace()
        legacy.decoder = decoders.Metaspace()
        legacy.add_special_tokens(["<s_seller>", "</s_seller>"])
        legacy.add_tokens([AddedToken("Tiền", normalized=False, single_word=True)])
        train = {"one": "<s_seller>Tổng Tiền</s_seller>", "two": "<s_seller>Tiền  ở đây</s_seller>",
                 "three": "<s_seller>Tiền ở\tđây\n</s_seller>"}
        chosen, candidate, metrics = candidate_results(legacy, train)
        self.assertIn(chosen, metrics)
        self.assertEqual(len(metrics), 2)
        self.assertEqual(round_trip(BackendView(candidate), train)["exact_rate"], 1)
        self.assertEqual(round_trip(BackendView(candidate), train)["unk_rate"], 0)
        for token in ("▁", "a", "Tiền", "<s_seller>"):
            self.assertEqual(legacy.token_to_id(token), candidate.token_to_id(token))
