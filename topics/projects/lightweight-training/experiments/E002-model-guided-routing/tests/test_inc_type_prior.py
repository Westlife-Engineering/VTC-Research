"""Synthetic CPU tests of F5 menu, fixed-gate and provenance contracts."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

from e002 import inc_type_prior as f


def scores(**kwargs):
    return {code: kwargs.get(code, -4.) for code in f.CODES}


def example():
    menu = dict(zip(f.LETTERS, (*reversed(f.CODES), f.NONE)))
    text = f.body("type", menu)
    q = dict(question_id="v::type", pair_id="pair", role="visible", product="p", camera="C2", view_id="v",
             kind="type", truth_letter="A", truth_semantic="ZW", body=text, max_new_tokens=8)
    rows = {}
    for i, arm in enumerate(f.ARMS):
        cells = list(range(24)) if i < 2 else list(range(1, 25))
        hashes = ["a"*64, "b"*64, str(i)*64, ("c" if i < 2 else "d")*64]
        sel = dict(support="R2", support_view_id="sup", ref_mode="pool", query_cells=cells,
                   ref_anchors=[144*y+6*x for y in range(4) for x in range(4)], query_mode=arm.split(".")[0],
                   source="feature", source_hash="x", pos_sha256="pos", row_hashes=hashes,
                   template_sha256="body", expression="refvalue" if i else None, changed_rows=24 if i else 0,
                   support_at_cells_sha=hashes[2], support_z_sha="sup",
                   blind=dict(donor_pair="other", support="R1", cells=cells) if i == 2 else None)
        rows[arm] = dict(q, answer=dict(decode_ok=True, first_token=1, ids=[1], steps=1), selection=sel,
                         arm=arm, asked_id=q["question_id"], support="R2", variant="r2",
                         key=[arm, "r2", q["question_id"]], status="passed", fingerprint="signature",
                         body_sha256=hashlib.sha256(text.encode()).hexdigest(),
                         input=dict(rows_ref=16, rows_query=24, length=145, text_tokens=105,
                                    query_index=[593+c for c in cells]))
    return rows, q, {"support": {"R2": "sup"}}


class TypePriorTest(unittest.TestCase):
    def test_visible_letter_order_and_none_exclusion(self):
        menu = dict(zip(f.LETTERS, (f.NONE, *reversed(f.CODES))))
        prompt = f.body("type", menu)
        logits = {k: 99. if v == f.NONE else -1. for k, v in menu.items()}
        s = f.semantic(f.visible_menu(prompt), logits)
        self.assertEqual(list(s), list(reversed(f.CODES)))
        z = f.readout("CH", s, s, s, s)
        self.assertEqual((z["actual"], z["matched"], z["tie_matched"], z["QS_plus1"]), ("CH", "ZW", 1, "QS"))
        with self.assertRaises(ValueError):
            f.visible_menu(prompt.replace("Scratch", "Damage"))
        with self.assertRaises(ValueError):
            f.semantic(menu, dict(logits, A=float("nan")))

    def test_actual_none_and_invalid_retained(self):
        original = scores(QS=-1., HS=-0.5)
        alt = scores(QS=-5., HS=-0.5)
        for actual in ("HS", f.NONE, "invalid"):
            z = f.readout(actual, original, alt, scores(), scores())
            self.assertEqual((z["forced_matched"], z["forced_blind"], z["forced_normal17"]), ("QS", "HS", "HS"))
            self.assertEqual(z["matched"], "QS" if actual == "HS" else actual)
            self.assertEqual(z["scores"], actual)
            if actual != "HS":
                self.assertTrue(all(z[k] == actual for k in f.METHODS))

    def test_global_prior_omits_entire_product(self):
        data = [(p, scores(QS=100. if p == 2 else 0.)) for p in range(18) for _ in range(10)]
        means = f.normal_priors(data)
        self.assertEqual(means[2]["QS"], 0.)
        self.assertAlmostEqual(means[3]["QS"], 100 / 17)
        with self.assertRaises(ValueError):
            f.normal_priors(data[:-1])

    def test_cross_support_body_and_keys(self):
        rows, q, pair = example()
        for row in rows.values():
            f.validate(row, q, pair, "R2", "signature")
        for change in (dict(body_sha256="b"), dict(support="R1"), dict(key=[f.MATCH, "base", "v::type"]),
                       dict(asked_id="w::type"), dict(pair_id="other"), dict(fingerprint="wrong")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                f.validate(dict(rows[f.MATCH], **change), q, pair, "R2", "signature")
        rows[f.BLIND]["selection"]["blind"]["donor_pair"] = "pair"
        with self.assertRaises(ValueError):
            f.validate(rows[f.BLIND], q, pair, "R2", "signature")

    def test_identical_rows_positions_and_hashes(self):
        rows, _, _ = example()
        f.align(rows)
        for key in ("pos_sha256", "support_z_sha", "template_sha256", "query_cells", "source_hash"):
            bad = deepcopy(rows)
            bad[f.MATCH]["selection"][key] = "other"
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.align(bad)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            path.write_bytes(b"{}")
            sha = f.record(path, {})
            path.write_bytes(b"{ }")
            with self.assertRaises(ValueError):
                f.record(path, {}, sha)

    def test_product_paired_gain_loss_and_zero_truth_class(self):
        rows = []
        for p, target in enumerate(("QS", "QS", "HS")):
            z = f.readout("HS", scores(HS=-1), scores(QS=-9), scores(), scores())
            rows.append(dict(z, product=str(p), role="visible", truth=target, bf16_tie=0))
        gain = next(x for x in f.summary(rows, "visible") if x["method"] == "matched" and x["reference"] == "actual")
        self.assertEqual((gain["saved"], gain["lost"], gain["net_without_best"]), (2, 1, 0))
        self.assertLess(gain["lo95_pp"], 0)
        self.assertGreater(gain["hi95_pp"], 0)
        self.assertEqual(f.paired([], "matched", "actual")["n"], 0)
        normal = [dict(rows[0], truth=f.NONE, role="normal")]
        self.assertIsNone(f.paired(normal, "forced_matched", "forced_scores")["correct"])
