"""Synthetic M8 quality controls, including full product folds. No files or checkpoints."""
import csv
from collections import defaultdict
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_compact_stats as m
from e002.inc_score import folds

grid = m.grid


def synthetic(n):
    i = np.arange(n)
    g, batch = i//10 % 18, i//180
    v, normal = i % 30 + 4., i % 30 + 0.
    x = np.stack([v, normal], axis=1)
    feat = np.stack([x, x % 7], axis=2)
    cases, old = {}, {}
    for s in grid.SUPPORTS:
        for mode in (*m.MODES, *grid.CONTROLS):
            arm = grid.name(s, mode)
            shift = 10 if mode == "c" else 0
            group = cases[arm] = {}
            for j in range(n):
                pid = str(j)
                loc = "" if j % 10 == 0 else "1"
                bad = s == "R2" and mode == "i" and j % 10 == 0
                group[pid] = dict(arm=arm, support=s, mode=mode, pair_id=pid, product=str(g[j]),
                    camera="C1", code="AK", batch=str(batch[j]), bin="tiny" if j % 2 else "small",
                    v=str(v[j]+shift), n=str(normal[j]+shift), g_v=str(feat[j,0,1]), g_n=str(feat[j,1,1]),
                    rank="1", D="4", C=str(normal[j]+2+shift), coverage="0.5", vote=loc,
                    V_location=loc, V_joint=loc, V_type="1", N_type="1",
                    N_location="0" if bad else "1", N_joint="0" if bad else "1",
                    V_binary="1", N_binary="1", V_binary_pred="Yes", N_binary_pred="No")
                for side in ("v", "n"):
                    group[pid]["vote_"+side] = "upper-left"
                    group[pid]["anchors_"+side] = group[pid]["cells_"+side] = json.dumps(list(range(12)))
            for t in grid.TARGETS:
                hit, fp, _ = folds(v+shift, normal+shift, g, t/100)
                for j, z in enumerate(group.values()):
                    z["hit"+str(t)], z["fp"+str(t)] = str(int(hit[j])), str(int(fp[j]))
            if mode in ("a", *grid.CONTROLS):
                for method in ("m", "m+g16"):
                    active = feat[:, :, grid.METHODS[method]]
                    _, cuts, flags = grid.fit(active, active, g, batch)
                    for j in range(n):
                        z = old[arm,method,str(j)] = {}
                        for k, t in enumerate(grid.TARGETS):
                            z["t"+str(t)] = cuts[j,k]
                            z["hit"+str(t)], z["fp"+str(t)] = flags[j,:,k]
    return cases, old


class CompactTests(unittest.TestCase):
    def test_both_sizes_and_controls(self):
        for n in (360, 720):
            data, old = synthetic(n)
            out = m.summarize(data, old, draws=8)
            self.assertEqual(len(out["decision"]), 48)
            self.assertEqual([(z["support"], z["mode"], z["metric"]) for z in out["decision"]
                              if not z["passed"]], [("R2", "i", "N_location")])
            rows = {(z["reference"], z["metric"]): z for z in out["paired"]
                    if z["support"] == "R1" and z["mode"] == "c"}
            for r in ("a", "b", "i", "global", "full"):
                ref = grid.name("R1", r)
                for k in m.LIMITS:
                    z = rows[ref, k]
                    self.assertEqual(z["draws"], 8)
                    self.assertAlmostEqual(z["contrast"], 0.)
                    self.assertAlmostEqual(z["lo"], 0.)
                    self.assertAlmostEqual(z["hi"], 0.)
                self.assertEqual(rows[ref, "V_location"]["n"], n*9//10)
                self.assertEqual(rows[ref, "batch_tiny_hit10"]["n"], n//2)
            for r in ("a", "b", "i"):
                ref = grid.name("R1", r)
                self.assertGreater(rows[ref, "fixed_fp10"]["lo"], 0)
                self.assertGreater(rows[ref, "fixed_tiny_hit10"]["contrast"], 0)
            by_product = [z for z in out["strata"] if z["axis"] == "product" and z["mode"] == "i"
                          and z["support"] == "R2" and z["reference"] == grid.name("R2", "a")]
            self.assertEqual(len(by_product), 18)
            self.assertEqual(sum(z["N_location_lost"] for z in by_product), n//10)
            self.assertEqual(sum(z["N_location_added"] for z in by_product), 0)

    def test_cohort_and_case_digest(self):
        root = Path("/synthetic")
        manifest = grid.X_MANIFEST
        folder = root/"summary/compact"
        data, old = synthetic(360)
        questions = []
        for group in data.values():
            for pid, z in group.items():
                for role, side in grid.audit.SIDES.items():
                    for kind in ("binary", "type", "location"):
                        k = side.upper()+"_"+kind
                        if kind == "location":
                            z["location_"+side] = ("upper-left" if side == "v" else "no-visible-defect") if z[k] else ""
                        truth = z.get(k+"_pred", "A")
                        z[k+"_truth"] = truth if z[k] else ""
                        z[k+"_pred"] = ("B" if z[k] == "0" else z[k+"_truth"])
                        if z[k] and z["arm"] == "core12.pool":
                            questions.append(json.dumps(dict(pair_id=pid, role=role, kind=kind, truth_letter=truth,
                                truth_semantic=z.get("location_"+side, ""), menu={"A":"upper-left"})))
        raw = ("\n".join(questions)+"\n").encode()
        pairs = {i: {k:z[k] for k in grid.IDENTITY} for i,z in data["core12.pool"].items()}
        controls = {a:g for a,g in data.items() if g["0"]["mode"] in ("a", *grid.CONTROLS)}
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(data["core12.pool"]["0"]))
        writer.writeheader()
        for group in data.values():
            if group["0"]["mode"] in m.MODES:
                writer.writerows(group.values())
        cases = buf.getvalue().encode()
        meta = dict(n=360, manifest=manifest, root=str(root), sha={"cases.csv":m.sha(cases)})
        files = {folder/"audit.json":json.dumps(meta).encode(), folder/"cases.csv":cases,
                 root/"dataset/data/questions.jsonl":raw,
                 root/"dataset/data/MANIFEST.sha256":(m.sha(raw)+" questions.jsonl").encode()}
        with patch.object(Path, "read_bytes", lambda p: files[p]), \
             patch.object(grid.fuse, "cohort", return_value=(pairs, {}, manifest)), \
             patch.object(grid, "controls", return_value=(defaultdict(dict, controls), old)):
            _, _, actual, _ = m.load(root)
            self.assertEqual(len(actual), 12)
            self.assertEqual(actual["core12.pool-c"]["0"]["vote"], "")
            self.assertEqual(actual["core12.pool-c"]["1"]["vote"], 1)
            files[folder/"cases.csv"] += b"extra"
            with self.assertRaises(AssertionError):
                m.load(root)
            files[folder/"audit.json"] = json.dumps(dict(meta, manifest=m.Y_MANIFEST)).encode()
            with self.assertRaisesRegex(ValueError, "compact cohort"):
                m.load(root)


if __name__ == "__main__":
    unittest.main()
