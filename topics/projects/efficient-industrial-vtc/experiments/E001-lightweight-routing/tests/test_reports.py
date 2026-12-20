import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mmad import SOURCES, TASKS
from ivt.downstream import Outcomes
from ivt.stratify import area_ratio


class Tables(unittest.TestCase):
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
