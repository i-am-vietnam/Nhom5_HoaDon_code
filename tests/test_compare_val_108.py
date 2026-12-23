import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src import compare_val_108 as v


class Comparison(unittest.TestCase):
    def test_only_missing_split_on_t4(self):
        torch = Mock()
        torch.cuda.get_device_name.return_value = "Tesla T4"
        run = "v24_03"
        state = dict(checkpoint_id=v.RUNS[run], epoch=3, signature=v.SIGNATURE,
                     metrics={}, smoke=False)
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"torch": torch}), \
                patch.object(v, "log_metrics", return_value={}), \
                patch.object(v, "load_checkpoint", return_value=(Mock(), Mock(), v.SIZE, 193)), \
                patch.object(v, "predict_fields", return_value=(dict.fromkeys(v.FIELDS), False)) as predict:
            root = Path(tmp)
            v.publish(root/f"models/donut_v24/epoch_03_{v.RUNS[run]}/state.json", json.dumps(state).encode())
            v.publish(v.cache(root, run, "mc"), b"saved")
            v.infer_missing(root, run, {"mc": {}, "moi": {"x.jpg": {}}})
            self.assertEqual(predict.call_args.args[-3:], ("x.jpg", v.SIZE, 193))
            self.assertEqual(v.cache(root, run, "mc").read_bytes(), b"saved")
            self.assertEqual(v.load_jsonl(v.cache(root, run, "moi"))["x.jpg"]["error"], "parse_fail")

    def test_fixed_threshold_and_log_guard(self):
        logs = {name: dict.fromkeys(v.METRICS, .6) for name in v.RUNS}
        rows = [dict(run=k, labels="v1" if k=="v23_04" else "v2", **metrics)
                for k, metrics in logs.items()]
        rows.append(dict(run="v23_04", labels="v2", mean_macro_f1=.595))
        self.assertEqual(v.decide(rows, logs), (.005, True))
        rows[-1]["mean_macro_f1"] = .59500001
        self.assertFalse(v.decide(rows, logs)[1])
        rows[1]["moi_cer"] = .59
        with self.assertRaisesRegex(ValueError, "Dừng G4"):
            v.decide(rows, logs)

    def test_cached_five_rows_and_unchanged_predictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = {p: {p: dict(image_id=p, fields=dict.fromkeys(v.FIELDS, "Hoà"))} for p in ("mc","moi")}
            new = {p: v.revised(group, {}) for p, group in old.items()}
            for run, cid in v.RUNS.items():
                for p in old:
                    pred = dict(image_id=p, method="C", fields=old[p][p]["fields"], checkpoint_id=cid,
                                error=None, boxes=[], latency_ms=1)
                    v.publish(v.cache(root, run, p), v.labels_bytes({p:pred}))
                scores = {k: int(run=="v23_04") if "f1" in k else (2/3 if run!="v23_04" else 0)
                          for k in v.METRICS}
                version, epoch = run.split("_")
                entry = dict(epoch=int(epoch), **scores) if version=="v23" else dict(
                    epoch=int(epoch), signature=v.SIGNATURE, checkpoint_id=cid, size=v.SIZE,
                    max_length=193, smoke=False, metrics=scores)
                v.publish(root/f"logs/donut_{version}_epoch_{epoch}.json", json.dumps(entry).encode())
            with patch.object(v,"truths",return_value=(old,new,{})), patch.object(v,"load_checkpoint") as load:
                report = v.run_comparison(root, infer=True)
                self.assertEqual(report, v.run_comparison(root))
                load.assert_not_called()
                self.assertFalse(report["passed"])
                self.assertEqual(len(report["rows"]),5)
                self.assertEqual(report["rows"][0]["mc_macro_f1"],1)
                self.assertEqual(report["rows"][1]["mc_macro_f1"],0)
