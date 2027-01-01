"""Exercise joint factor arithmetic and provenance with synthetic CPU fixtures."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import joint_factors as factors
import formal_stats as stats
import publish_checks
import quality
from test_formal_stats import adaptive_predictions, make_row, prediction


_PAIRS = [("base", "other")]


def fixture():
    rows = [make_row(f"{prefix}{i}", state, f"p{i // (n // 2)}")
            for prefix, state, n in (("v", "visible", 96), ("n", "normal", 48), ("i", "invisible", 48))
            for i in range(n)]
    panel = quality.Panel("dev1", 42, False, rows)
    design = {
        "base": {0: (1, 0), 1: (1, 1), 2: (0, 1), 48: (1, 1), 50: (1, 1), 51: (1, 0), 52: (1, 1)},
        "other": {0: (1, 1), 1: (1, 0), 2: (1, 1), 49: (1, 1), 50: (1, 1), 51: (1, 0), 52: (0, 1)},
    }
    swapped = rows[51]["questions"]["type"]
    swapped.update(letters=["B", "A", "C"], target=1)
    for name, cases in design.items():
        panel.specs[name] = dict(name=name, k=16, model=dict(seed=43))
        panel.pred[name] = adaptive_predictions(name, rows)
        for i, row in enumerate(rows[:96]):
            g, d = cases.get(i, (0, 0))
            panel.pred[name][f"v{i}-vis"] = prediction(name, row, "vis", [0, 2] if g else [2, 0])
            for field in ("type", "loc"):
                logits = [3, 0, 1] if d else [0, 3, 1]
                if i == 51:
                    logits = [3, 0, 1]
                panel.pred[name][f"v{i}-{field}"] = prediction(name, row, field, logits)
    panel.pred["other"]["v50-type"] = prediction("other", rows[50], "type", [3, 3, 1], pred="B")
    panel.pred["base"]["v51-type"] = prediction("base", rows[51], "type", [3, 3, 1], pred="A")
    panel.pred["base"]["v52-type"] = prediction("base", rows[52], "type", [3, 0, 1], pred="INVALID")
    return panel


class JointFactorsTest(TestCase):
    def test_excludes_parent_combined_question(self):
        panel = fixture()
        old = factors.analyze(panel, _PAIRS)
        for r in panel.rows:
            r["questions"]["combined"] = {"question_id": "unasked-" + r["group_id"]}
        self.assertEqual(factors.analyze(panel, _PAIRS), old)

    def test_exact_residual_and_paired_product_intervals(self):
        panel = fixture()
        (pair,), exceptions, mismatches = factors.analyze(panel, _PAIRS)
        for key, value in dict(
            g0d0=3, g0d1=2, g1d0=3, g1d1=4, d_at_g0_rescued=1, d_at_g0_lost=2,
            d_at_g1_rescued=2, d_at_g1_lost=1, d_both_gate_n=4, d_both_gate_rescued=1, d_both_gate_lost=1,
            gate_effect_numerator=2, detail_effect_numerator=0, gd_numerator=1, residual_numerator=-2,
            j_before=4, j_after=3, j_delta=-1/96, gate_effect_ci_lo=0, gate_effect_ci_hi=1/48,
            detail_effect_ci_lo=0, detail_effect_ci_hi=0, residual_ci_lo=-2/48, residual_ci_hi=0,
        ).items():
            self.assertEqual(pair[key], value, key)
        self.assertEqual([r["factor_mismatch_full_vocab_tie_break"] for r in exceptions], [1, 1])
        self.assertEqual([r["factor_mismatch_invalid"] for r in exceptions], [0, 0])
        self.assertEqual([r["invalid_type"] for r in exceptions], [1, 0])
        self.assertEqual([(r["workpiece"], r["residual"]) for r in mismatches["base"]], [("v51", 1)])
        self.assertEqual([(r["workpiece"], r["residual"]) for r in mismatches["other"]], [("v50", -1)])
        original = stats.score(panel.rows, panel.pred, [], draws=0)
        for arm, key in (("base", "j_before"), ("other", "j_after")):
            self.assertEqual(pair[key], original["arms"][arm]["overall"]["visible_joint"]["numerator"])

    def test_rejects_non_dev1_duplicate_pairs_and_prediction_mismatch(self):
        panel = fixture()
        with self.assertRaisesRegex(RuntimeError, "duplicate paired"):
            factors.analyze(panel, _PAIRS * 2)
        with patch.dict(panel.pred["base"]["v0-vis"], option_order=["Yes", "No"]):
            with self.assertRaisesRegex(ValueError, "option or prompt drift"):
                factors.analyze(panel, _PAIRS)
        panel.split = "dev2"
        with self.assertRaisesRegex(RuntimeError, "complete dev1"):
            factors.analyze(panel, _PAIRS)

    def test_collect_ignores_unselected_workers_and_rejects_mixed_scope(self):
        panel = fixture()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / "runs" / "stub-run" / "attempt-01"
            attempt.mkdir(parents=True)
            unused = dict(name="unused", k=16, model=dict(seed=44))
            jobs = [dict(support_seed=42, reorder=False, batch=3, module="study", action="evaluate",
                         split="dev1", decoder="B3: synthetic", arms=arms)
                    for arms in ([unused, panel.specs["base"]], [unused], [panel.specs["other"]])]
            config = dict(spec=dict(jobs=jobs), manifests={"dev1.jsonl": "synthetic"}, e001="e", model="m", data="d")
            path = attempt / "config.json"
            factors.e.write(path, config)
            config_hash = factors.e.digest(path)
            files = {name: "synthetic" for name in factors.analysis_record.RAW}
            factors.e.write(attempt / "evidence.json", {
                f"worker-{rank}/{file}": {"sha256": digest}
                for rank in (0, 2) for file, digest in files.items()
            })
            panel.sources = [dict(path=str(attempt / f"worker-{rank}"), config=config_hash, files=files, arms=[arm])
                             for rank, arm in ((0, "base"), (2, "other"))]
            sealed = {attempt: (config, config_hash, {}, {})}
            names = set(panel.specs)
            (root / ".ops-20270101").mkdir()
            factors.e.write(root / ".ops-20270101" / "latest.json", dict(remaining=16))
            with patch.object(factors.e, "ROOT", root), \
                 patch.object(factors.analysis_record, "check_sources", return_value=({}, sealed, {})) as sources, \
                 patch.object(factors.analysis_record, "validate_panel_inputs", return_value={}), \
                 patch.object(quality, "collect", return_value=panel) as load:
                self.assertEqual(factors._collect([attempt], names)[1]["training_seed"], 43)
                sources.assert_called_once_with(root, panel.sources, "dev1", require_registered=True)
                load.assert_called_once_with([attempt], names)
                load.reset_mock()
                jobs[1]["reorder"] = True
                path.unlink()
                factors.e.write(path, config)
                with self.assertRaisesRegex(RuntimeError, "mixed split"):
                    factors._collect([attempt], names)
                jobs[1]["split"] = "dev2"
                path.unlink()
                factors.e.write(path, config)
                with self.assertRaisesRegex(RuntimeError, "outside the dev1"):
                    factors._collect([attempt], names)
                load.assert_not_called()

    def test_report_tables_are_publishable_by_pair(self):
        panel = fixture()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            panel.sources = [dict(path=str(root / "worker-0"), arms=["base", "other"])]
            with patch.object(factors, "_collect", return_value=(panel, dict(manifests={}))), \
                 patch.object(factors.analysis_record, "quota"):
                factors.report(root / "audit", [root / "synthetic"], _PAIRS)
            publish_checks.export(root / "audit", root / "publication", pairs=_PAIRS)
            receipt = factors.e.read(root / "audit" / "receipt.json")
            self.assertEqual(receipt["shapley_denominator"], 2)
            self.assertEqual(receipt["bootstrap"]["draws"], 2000)
            with (root / "publication" / "joint-factor-exceptions.csv").open(newline="") as stream:
                self.assertEqual([row["arm"] for row in csv.DictReader(stream)], ["base", "other"])

    def test_locked_selection_is_the_only_confirmation_source(self):
        import confirmation
        import fixed_gate
        import utilization
        panel=fixture()
        panel.split='dev2'
        panel.thresholds={n:dict(value=0.3) for n in panel.specs}
        with TemporaryDirectory() as td:
            p=Path(td)
            job=dict(tag='s43',model_seed=43,design=dict(pairs=_PAIRS),factor_pairs=_PAIRS)
            lock=dict(tag='s43',index=str(p/'index.json'))
            parent=p/'receipt.json'
            panel.sources=[dict(arms=sorted(panel.specs),path=str(p/'source/attempt-01/worker-0'))]
            doc=dict(arms=panel.specs,sources=panel.sources,outputs={})
            factors.e.write(parent,doc)
            factors.e.write(p/'thresholds.json',panel.thresholds)
            factors.e.write(p/'s43.json',dict(thresholds=panel.thresholds,arms=list(panel.specs.values())))
            with patch.object(factors.analysis_record,'receipt_inputs',return_value=(doc,job['design'])), \
                 patch.object(factors.analysis_record,'quota'), \
                 patch.object(fixed_gate,'_dev2_inputs',return_value=({}, {}, lock)), \
                 patch.object(confirmation,'inspect',return_value=[job]), \
                 patch.object(utilization,'collect_receipts',return_value=(panel,[])):
                with self.assertRaisesRegex(RuntimeError,'unregistered'):
                    factors.confirmed(p/'failed',parent)
                with patch.object(Path,'is_file',return_value=True):
                    output=factors.confirmed(p/'ok',parent)
                    self.assertEqual([(r['base'],r['other']) for r in output],_PAIRS)
                    self.assertEqual(factors.e.read(p/'ok'/'receipt.json')['split'],'dev2')
                    panel.thresholds['base']['value']=1.5
                    with self.assertRaisesRegex(RuntimeError,'changed confirmation'):
                        factors.confirmed(p/'changed',parent)
