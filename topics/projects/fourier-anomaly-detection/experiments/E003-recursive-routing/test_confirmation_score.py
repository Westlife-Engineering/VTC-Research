"""Fabricated rows only. Compare every returned value with paired.py on synthetic A."""
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import paired as p
from confirmation_score import compute


def fixture(split):
    arms = ["native", "candidate", "b", "c"]
    d = dict(arms=arms, pairs=[[arms[1], arms[0]], ["b", "c"]], factorials={"fx": arms},
             budgets=dict(native=0, candidate=192, b=72), timed_arms=arms[:2])
    evaluation, calibration, pred, timings = [], [], [], []
    for ds, prod in (("VisA", "x"), ("MVTec", "y"), ("VisA", "y")):
        for role, kinds in ((split, "ttnonotn" if ds == "MVTec" or prod == "y" else "oonononn"),
                            ("calibration", "n"*21)):
            for j, kind in enumerate(kinds):
                i = f"{ds}_{prod}_{role == 'calibration'}_{j}"
                g = i.rsplit("_", 1)[0]+"_g"+str(max(1, j))
                m = dict(id=i, role=role, sha256="synthetic-"+i, group_id=g, image="/synthetic/"+i,
                         label=int(kind != "n"), tiny=kind == "t", dataset=ds, product=prod)
                (evaluation if role == split else calibration).append(m)
                for z, a in enumerate(arms):
                    width = [0, 192, 72, 192][z]
                    # Calibration K95 equals 19+z. Include exact ties in the queries.
                    score = j+z if role == "calibration" else 18+z+(j+z)%4
                    pred.append(dict(id=i, role=role, sha256=m["sha256"], arm=a, score=score,
                        branch="left" if (j+z)%3 else "right", selected=list(range(z, z+width)),
                        hit=(2 if not width else (j+z)%3) if m["label"] else None,
                        defect=2 if m["label"] else None))
                if role == split:
                    for pass_id in (0, 1):
                        order = d["timed_arms"][::(-1 if (j+pass_id)%2 else 1)]
                        for a in order:
                            timings.append(dict(id=i, role=role, sha256=m["sha256"], arm=a,
                                ms=10+j*j+(pass_id+1)*(.25 if a == "native" else j/10),
                                pass_id=pass_id, peak_bytes=250+j, bank_bytes=j, all_products_bytes=12))
    return [d, evaluation, calibration, pred[::-1], deepcopy(evaluation[::-1]), timings]


def run_rows(split, parts):
    d, *tables = parts
    cases = StringIO()
    streams = [iter(t) if t is not None else None for t in tables]
    result, detail = compute(split, d, *streams, cases)
    json.dumps([result, detail], allow_nan=False)
    return result, detail, cases.getvalue()


def paired_reference(parts):
    d, *tables = parts
    with TemporaryDirectory() as tmp:
        paths = []
        for j, rows in enumerate(tables):
            path = Path(tmp)/str(j)
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            paths.append(path)
        p.design(d)
        ids = p.manifests(*paths[:2])
        pred, budgets, ignored = p.predictions(ids, d, [paths[2]], False)
        timed, ratios = p.latency(ids, d, paths[3], [paths[4]])
        cases = StringIO()
        summary, details = p.quality(ids, pred, d, cases)
        summary.update(timing=timed, ratios=ratios, seed=p.SEED, resamples=p.REPS, split="A",
                       design=d, selected_counts=budgets, ignored_prediction_rows=ignored)
        return summary, details, cases.getvalue()


class ConfirmationScoreTest(unittest.TestCase):
    def test_full_equivalence(self):
        parts = fixture("A")
        original = deepcopy(parts)
        reference = paired_reference(parts)
        self.assertEqual(run_rows("A", parts), reference)
        self.assertEqual(parts, original)
        # Independent fabrication with the other role. No loading or relabeling.
        other = fixture("B")
        before = deepcopy(other)
        summary, details, cases = run_rows("B", other)
        self.assertEqual(other, before)
        self.assertEqual(summary, dict(reference[0], split="B"))
        self.assertEqual(details, reference[1])
        self.assertEqual(cases, reference[2])
        self.assertTrue(cases)
        self.assertEqual(summary["ratios"][-1]["dataset"], "mixed")
        self.assertEqual(summary["pairs"][-1]["dataset"], "equal")
        self.assertEqual(summary["timing"][-1]["observations"], 48)
        self.assertEqual(len(details["leave_product"]), 4)
        product = details["products"][0]
        self.assertEqual(product["thresholds"]["candidate"]["point"], 20.)
        # On the three tiny queries, 20 ties the line, 21 and 22 clear it.
        self.assertEqual(product["quality"][1]["numerator"]["tiny_recall"], 2.)
        self.assertEqual(summary["selected_counts"]["c"], 192)
        self.assertEqual(summary["resamples"], 2000)

    def test_quality_only_reordering(self):
        rows = fixture("B")
        rows[4:] = [None, None]
        result = run_rows("B", rows)
        for table in rows[1:4]:
            table.reverse()
        self.assertEqual(run_rows("B", rows), result)
        self.assertEqual(result[0]["timing"], [])
        self.assertEqual(result[0]["ratios"], [])

    def test_role_lock(self):
        rows = fixture("B")
        for split in ("A", None, "auto", "calibration"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                run_rows(split, rows)
        for idx in range(1, 6):
            for change in ("missing", "A"):
                parts = deepcopy(rows)
                if change == "missing":
                    del parts[idx][0]["role"]
                else:
                    parts[idx][0]["role"] = change
                with self.subTest(table=idx, change=change), self.assertRaises(ValueError):
                    run_rows("B", parts)
        for idx in (3, 4, 5):
            parts = deepcopy(rows)
            parts[idx][0]["sha256"] = "wrong"
            with self.assertRaises(ValueError):
                run_rows("B", parts)

    def test_inputs(self):
        rows = fixture("A")
        for idx, update in (
            (1, dict(tiny=False, gold=0)), (2, dict(group_id=rows[1][0]["group_id"])),
            (2, dict(label=1)), (3, dict(score=float("nan"))), (3, dict(arm="extra")),
            (3, dict(selected=[1]*192)), (3, dict(dataset="unknown")),
            (4, dict(image="elsewhere")), (5, dict(pass_id=1)), (5, dict(ms=0)),
            (5, dict(bank_bytes=13)), (5, dict(all_products_bytes=14)),
        ):
            parts = deepcopy(rows)
            parts[idx][0].update(update)
            with self.subTest(table=idx, change=update), self.assertRaises(ValueError):
                run_rows("A", parts)
        for idx in (3, 4, 5):
            for add in (False, True):
                parts = deepcopy(rows)
                if add:
                    parts[idx].append(parts[idx][0])
                else:
                    parts[idx].pop()
                with self.subTest(table=idx, add=add), self.assertRaises(ValueError):
                    run_rows("A", parts)

    def test_clock_group_and_pairing(self):
        parts = fixture("B")
        with self.assertRaises(ValueError):
            run_rows("B", [*parts[:4], None, parts[5]])
        # Remove a single member and all its observations from an otherwise complete pair.
        partial = deepcopy(parts)
        i = partial[4].pop()["id"]
        partial[5] = [row for row in partial[5] if row["id"] != i]
        with self.assertRaisesRegex(ValueError, "split timing group"):
            run_rows("B", partial)
        parts[5][2:4] = parts[5][2:4][::-1]
        with self.assertRaisesRegex(ValueError, "reversed order"):
            run_rows("B", parts)


if __name__ == "__main__":
    unittest.main()
