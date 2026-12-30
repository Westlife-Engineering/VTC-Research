"""CPU-only V7 checks on synthetic paired trials."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from e002 import inc_compete_stats as m


def case(i, arm="a", support="R1"):
    treated = arm == "y"
    v, n = (1, -1) if treated else (1, 1)
    row = dict(arm=arm, support=support, model="qwen", pair_id=str(i), product="p%d" % (i//20),
               camera="C%d" % (1+i%5), batch="expand_%d" % (1+i//10%2),
               bin="tiny" if i%7 == 0 else "small", code="QS" if i%2 else "ZW",
               v=v, n=n, D=v-n, C=(v+n)/2, rank=int(v > n), both_binary=int(treated),
               combined_batches_hit10=0, combined_batches_fp10=1, combined_batches_t10=900)
    for q in m.QUESTIONS:
        truth = {"V_binary": "Yes", "N_binary": "No"}.get(q, "A" if q[0] == "V" else "B")
        if q == "V_location" and i < 32:
            truth = ""
        pred = truth
        if q == "N_binary" and not treated:
            pred = "Yes"
        if q == "V_type" and i%2 == int(treated):
            pred = ""
        if not q.endswith("binary"):
            row[q+"_gate"] = 1 if truth else ""
        row[q+"_truth"], row[q+"_pred"] = truth, pred
        row[q+"_tie"] = row[q+"_library_changed"] = 0 if truth else ""
        row[q] = int(pred == truth) if truth else ""
    row.update(N_joint=1, V_joint=row["V_type"] if row["V_location"] else "")
    for k in m.TASKS:
        for field, value in (("E", 2), ("E_control", 1), ("rank1", 1), ("beats_normal", 1)):
            row[k+"_"+field] = value if row["V_"+k] != "" else ""
    return {k: str(v) for k, v in row.items()}


def select(rows, **key):
    row, = [z for z in rows if all(z[k] == v for k, v in key.items())]
    return row


class Competition(unittest.TestCase):
    def test_end_to_end(self):
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            folder, out = root/"summary/compete", root/"summary/compete-stats"
            folder.mkdir(parents=True)
            path = folder/"cases.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, case(0).keys())
                writer.writeheader()
                for s in m.SUPPORTS:
                    for arm in m.ARMS:
                        ids = range(360) if arm == "a" else reversed(range(360))
                        writer.writerows(case(i, arm, s) for i in ids)
            meta = dict(manifest=m.X_MANIFEST, stage="compete01", n=360, sha={path.name: "incorrect"})
            audit = folder/"audit.json"
            audit.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "audit"):
                m.run(root, out)
            self.assertFalse(out.exists())
            meta["sha"][path.name] = m.digest(path)
            audit.write_text(json.dumps(meta))
            m.run(root, out)
            with self.assertRaisesRegex(ValueError, "fresh"):
                m.run(root, out)
            result = json.loads((out/"audit.json").read_bytes())
            self.assertEqual((result["draws"], result["seed"]), (4000, 42))
            self.assertEqual(select(result["decision"], support="both")["three"], 1)
            for filename, sha in result["sha"].items():
                self.assertEqual(m.digest(out/filename), sha)

            def read(name):
                with (out/(name+".csv")).open(newline="") as stream:
                    return list(csv.DictReader(stream))
            key = dict(arm="y", support="R2")
            answers = read("answers")
            self.assertEqual(sum(int(r["n"]) for r in answers), 2128*16)
            self.assertEqual(select(answers, **key, question="V_type")["invalid"], "180")
            self.assertEqual(select(answers, **key, question="V_location")["n"], "328")
            thresholds = read("thresholds")
            self.assertEqual(len(thresholds), 18*2*16)
            self.assertTrue(all(t["donors"] == t["ties"] == "170" and t["fp"] == "0" for t in thresholds))
            key["reference"] = "a"
            contrasts = read("contrasts")
            for k, expected in (("within_auc", .5), ("rank", 1), ("D", 2), ("C", -1), ("N_yes", -1),
                                ("hit10", 1), ("frozen_hit10", 0), ("fp10", 0)):
                row = select(contrasts, **key, metric=k)
                self.assertEqual([float(row[f]) for f in ("lo", "value", "hi")], [expected]*3)
            self.assertEqual(select(contrasts, **key, metric="location_E_gap")["n"], "328")
            events = select(read("changes"), **key, metric="V_type")
            self.assertEqual((events["added"], events["lost"]), ("180", "180"))
            flips = select(read("flips"), **key, pair_id="0")
            self.assertEqual((flips["N_yes"], flips["V_type"], flips["V_location"]), ("-1", "1", ""))
            group = select(read("strata"), **key, metric="V_joint", axis="product", level="p0")
            self.assertEqual((group["pairs"], group["n"]), ("20", "0"))

    def test_repeated_products_excluded_and_frozen_gates(self):
        g = np.repeat(np.arange(5), 8)
        batch = np.tile(np.repeat([0, 1], 4), 5)
        w = np.array([[1]*5, [2, 0, 2, 0, 1], [0, 1, 1, 3, 0]])
        n = np.arange(40)//3 + 100*batch
        v = n + 3
        rows = [dict(case(i), n=str(n[i]), v=str(v[i])) for i in range(40)]
        _, values, cuts = m.measure(rows, g, batch, w)
        other = [dict(z, n=str(n[i]+4), v=str(v[i]+4)) for i, z in enumerate(rows)]
        _, shifted, _ = m.measure(other, g, batch, w, cuts)
        for j, copies in enumerate(w):
            ids = np.repeat(np.arange(40), copies[g])
            thresholds = []
            for i in ids:
                donors = ids[(batch[ids] == batch[i]) & (g[ids] != g[i])]
                thresholds.append(sorted(n[donors], reverse=True)[len(donors)//10])
            for k, scores in (("hit10", v), ("fp10", n)):
                self.assertEqual(values[k][0][j], (scores[ids] > thresholds).mean())
                self.assertEqual(shifted[k][0][j], values[k][0][j])
                self.assertEqual(shifted["frozen_"+k][0][j], (scores[ids]+4 > thresholds).mean())

    def test_validation(self):
        for patch in (dict(D="1"), dict(v="inf"), dict(N_binary_truth="Yes"), dict(V_location="0"),
                      dict(location_rank1="1"), dict(V_type="1"), dict(type_E_control="3"),
                      dict(both_binary="1"), dict(V_joint="0"), dict(N_type_gate="nan")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                m.check_case(dict(case(0), **patch))
        for patch, error in (({}, "duplicate"), (dict(support="R2", code="XY"), "cohort drift"),
                             (dict(arm="s", batch="expand_2"), "cohort drift"),
                             (dict(model="ad"), "case key"), (dict(arm="z"), "case key"),
                             (dict(pair_id="1"), "coverage")):
            buf = io.StringIO()
            writer = csv.DictWriter(buf, case(0).keys())
            writer.writeheader()
            writer.writerows([case(0), dict(case(0), **patch)])
            buf.seek(0)
            with self.assertRaisesRegex(ValueError, error):
                m.load(buf)

    def test_boundary_and_controls(self):
        points = {"N_yes": -.02, "V_binary": 0, "hit10": .03, "fp10": .01, "within_auc": .04}
        points.update({s+"_"+k: -.02 for s in "VN" for k in ("type", "location", "joint")})
        rows = [dict(support=s, arm="y", reference=a, metric=k, value=v, lo=(-.01 if a in "qw" else .01))
                for s in m.SUPPORTS for a in "amesqwd" for k, v in points.items()]

        def rules():
            return select(m.decision(rows), support="both")
        self.assertTrue(all(rules().values()))
        for a, k, field, value, gate in (
                ("a", "N_yes", "value", -.019, "binary"), ("a", "hit10", "value", .029, "binary"),
                ("a", "fp10", "value", .011, "binary"), ("a", "V_binary", "value", -.001, "binary"),
                ("a", "within_auc", "lo", 0, "binary"), ("a", "N_location", "value", -.021, "three"),
                ("m", "within_auc", "lo", 0, "row"), ("e", "hit10", "value", 0, "row"),
                ("s", "within_auc", "lo", 0, "row"), ("q", "within_auc", "value", 0, "normal_dose"),
                ("w", "hit10", "value", 0, "normal_dose"), ("d", "within_auc", "lo", 0, "direction")):
            row = select(rows, support="R2", reference=a, metric=k)
            old, row[field] = row[field], value
            self.assertEqual(rules()[gate], 0)
            if gate != "binary":
                self.assertEqual(rules()["binary"], 1)
            row[field] = old


if __name__ == "__main__":
    unittest.main()
