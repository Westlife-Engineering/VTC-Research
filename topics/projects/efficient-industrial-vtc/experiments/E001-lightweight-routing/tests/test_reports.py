import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mmad import SOURCES, TASKS
from ivt.downstream import Outcomes
from ivt.stratify import area_ratio


class Tables(unittest.TestCase):
    def test_p95_independent_nine_digit_rounding(self):
        from ivt.report_tables import check_p95_change
        check_p95_change("1123.65231", "1117.43957", "6.21273853")
        check_p95_change("731.557094", "1120.98993", "-389.432838")
        with self.assertRaises(AssertionError):
            check_p95_change("1123.65231", "1117.43957", "6.21272")
        with self.assertRaises(AssertionError):
            check_p95_change("10.0000001", "10", "-0.0000001")

    def test_appendix_joins_and_savings_endpoints(self):
        from ivt.report_tables import ARM, MAIN, budget, index, saving, transition
        from ivt.timing import ALL, FREE_COMPARE
        self.assertEqual(set(MAIN), {a.name for a in FREE_COMPARE})
        self.assertEqual({a for a in ARM if a != "full"}, {n for n in ALL if not
                         n.startswith(("AP192-", "P61-", "merger-only-", "prefix-"))})
        for a in MAIN:
            self.assertEqual(budget(a), ALL[a].count(576))
        self.assertEqual(saving(dict(ratio=".95", ratio_lo=".88", ratio_hi="1.04")),
                         "+5.00 [-4.00, +12.00]")
        self.assertEqual(transition(dict(wrong_to_right=2, right_to_wrong=3, net=-1, cand_correct=5,
                                         ref_correct=6, retained=".5")), "2 / 3 / -1")
        with self.assertRaises(AssertionError):
            index([{"arm":"a"}]*2, "arm")

    def test_physical_card_labels(self):
        from ivt.tables import check_devices
        rows = [dict(job="a",gpu=1),dict(job="b",gpu=1)]
        with patch("ivt.tables.read", return_value=dict(index=1, device="GPU-1")):
            check_devices(rows)
        for index, uid in ((1, "GPU-2"),(2, "GPU-1")):
            rows[1]["gpu"] = index
            with patch("ivt.tables.read", side_effect=lambda p: dict(index=1,device="GPU-1")
                       if p.parent.name=="a" else dict(index=index,device=uid)):
                with self.assertRaises(AssertionError):
                    check_devices(rows)

    def test_drop_only_empty_timing_draws(self):
        from ivt.tables import task_draws
        import numpy as np
        weights = np.array([[2,0],[1,1],[0,2]])
        kept, missing = task_draws(np.array([0,0]),weights)
        self.assertEqual(missing, 1)
        np.testing.assert_array_equal(kept, weights[:2])
        self.assertEqual(task_draws([0,1],weights)[1],0)

    def test_segment_labels_match_route(self):
        from ivt.evidence import check_segments
        from ivt.route import Arm
        fields = set("preprocess vision embed compact prefill projection decode residual".split())
        check_segments(Arm("full"), fields, {})
        with self.assertRaises(AssertionError):
            check_segments(Arm("full"), {"undefined"}, {})
        method = "P61-160510"
        fields.update("select features bank_transfer patch_search merger_search risk window window_transfer".split())
        check_segments(Arm(method, 3), fields, dict(method=method, branch="B"))
        with self.assertRaises(AssertionError):
            check_segments(Arm(method, 3), fields, dict(method=method, branch="U"))

    def test_finite_mask_draws(self):
        from ivt.stratify import finite_interval
        import numpy as np
        self.assertEqual(finite_interval(np.array([1,0,2]), np.array([4,0,8])), [25.,25.])
        self.assertEqual(finite_interval(np.zeros(20), np.zeros(20)), (None,None))

    def test_hardware_diagnostic_first_complete_distinct_from_first_clean(self):
        from ivt.tables import Pair, first_completed, check_selection
        def trial(job, start, rc, clean, selected, gpu):
            return dict(tag="a", length=1, job=job, start=start, rc=rc, clean=clean,
                        accepted=selected, gpu=gpu)
        rows = [trial("measured",9,0,True,True,4), trial("partial",1,None,False,False,2),
                trial("flagged",3,0,False,False,2), trial("late",10,0,True,False,1)]
        first = first_completed(rows)
        self.assertEqual(first["measured",1], dict(job="flagged", moved=True, excluded=1,
                                                 partial=1, flagged=True))
        pair = Pair("legacy","uniform-3","last","wall",1)
        clean = dict(dataset="legacy",projection="last",arm="uniform-3",fixed=1,blocks=1,
                     images=1,requests_per_arm=2,ratio=.9,tail_ratio=1.02)
        fake = ([dict(e2e=100)]*2,[dict(e2e=95)]*2,[0,0],None,None)
        with patch("ivt.tables.pair_rows",return_value=fake) as consume:
            observed=check_selection(pair,["measured"],first,clean)
        consume.assert_called_once_with(pair,["flagged"])
        self.assertAlmostEqual(observed["savings_shift_pp"],5)
        self.assertAlmostEqual(observed["tail_savings_shift_pp"],-7)
        self.assertEqual(observed["first_flagged"],1)
        rows[0]["accepted"], rows[3]["accepted"] = False, True
        with self.assertRaises(AssertionError):
            first_completed(rows)

    def test_hardware_diagnostic_length_is_part_of_key(self):
        from ivt.tables import first_completed
        base = dict(tag="a", job="original", gpu=1, start=1, rc=0)
        rows = [dict(base,length=8,clean=True,accepted=True),
                dict(base,length=1,clean=False,accepted=False),
                dict(base,length=1,clean=True,accepted=True,job="retry",start=2)]
        original = first_completed(rows)
        self.assertFalse(original["original",8]["flagged"])
        self.assertTrue(original["retry",1]["flagged"])
        self.assertFalse(original["retry",1]["moved"])

    def test_device_change_requires_companion_for_exact_length(self):
        from ivt.evidence import MATCH
        from ivt.tables import check_causal_cards
        kept = {(f"causal.{mode}.all.8",k):"gpu3" for mode in ("explicit","implicit") for k in (1,8)}
        with patch("ivt.tables.read", side_effect=lambda path:{"device":path.parent.name}):
            check_causal_cards(kept)
            kept["causal.explicit.all.8",1] = "replacement"
            with self.assertRaises(AssertionError):
                check_causal_cards(kept)
            kept[MATCH,1] = "replacement"
            check_causal_cards(kept)
            kept["causal.implicit.all.8",8] = "replacement"
            with self.assertRaises(AssertionError):
                check_causal_cards(kept)
            kept["causal.implicit.all.8",8] = "gpu3"
            del kept["causal.implicit.all.8",1]
            with self.assertRaises(AssertionError):
                check_causal_cards(kept)

    def test_bank_time_does_not_collide_with_residual(self):
        import ast
        from ivt.spec import E1
        tree = ast.parse((E1/"bank/router.py").read_text())
        names = {node.args[0].value for node in ast.walk(tree) if isinstance(node,ast.Call)
                 and isinstance(node.func,ast.Name) and node.func.id == "segment"}
        self.assertNotIn("residual", names)
        self.assertIn("residual_gram", names)

    def test_segment_projection_name_and_time(self):
        from ivt.tables import Pair, aggregate
        pair = Pair("high","prefix-3","last","segments",1)
        obs = [dict(e2e=4.,parts={"vision":2., "projection":1., "residual":1.})]
        sample = (obs,obs,[0],None,["calibration"])
        with patch("ivt.tables.pair_rows", return_value=sample), patch(
                "ivt.tables.context", return_value={"projection":"last"}):
            rows, details = aggregate(pair,["calibration"])
        self.assertFalse(details)
        self.assertEqual([row["side"] for row in rows], ["full","candidate"])
        for r in rows:
            self.assertEqual(r["projection"],"last")
            self.assertEqual(r["projection_ms"],1)
            self.assertEqual(sum(v for k,v in r.items() if k.endswith("_ms")), r["total"])

    def test_table_roundtrip(self):
        names = [(c, name) for c in ("last","all") for name in ("full","uniform-3","balanced-3")]
        images = []
        for src in SOURCES:
            for n in range(10):
                qs = [dict(id=str(len(images))+"-"+t,task=t,answer="A",
                           options=["Yes.","No."] if t==TASKS[0] else ["first","second"])
                      for t in ([TASKS[0],TASKS[5],TASKS[6]] if n%2 else TASKS[:6])]
                images.append(dict(id=str(len(images)), reference_sha256=src + str(n//2),
                                   source=src,category="one",questions=qs,status="normal" if n%2 else "abnormal"))
        data = Outcomes(names,images)
        for im in images:
            for q in im["questions"]:
                for col,arm in names:
                    pred = "A" if arm == "full" else ("B" if col=="last" else "invalid")
                    data.add((col,arm),dict(projection=col,arm=arm,raw_response=pred,option_logits=[0.,1.],
                                           id=q["id"],image_id=im["id"],nt=2,stop="eos",selected=None,route={}))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            data.score(out, repeats=151)
            with (out/"quality.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows),len(names))
            self.assertEqual(float(rows[0]["mean"]),100.)
            self.assertEqual(int(rows[-1]["invalid"]),180)
            self.assertEqual(int(rows[-1]["normal_other"]),20)
            with (out/"joint.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(all(not r["pct"] for r in rows if r["n"]=="0"))

    def test_zero_mass_and_hit(self):
        r = dict(mass=[3,6],cells=[0,1])
        self.assertEqual(area_ratio([1,3],r),(2/3, .5))
        self.assertEqual(area_ratio([2,3],r),(0.,0.))
