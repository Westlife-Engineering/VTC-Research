from collections import defaultdict
import unittest

import numpy as np
import torch

from lt import scan_audit as a
from lt import scan_order as worker


def answer(label):
    return dict(raw=label, forced=label, vis=True, type=True, binding=True, vis_gap=1., alarm=True,
                loc_gap=1., tie=False, forced_type=True, scores={q: float(q == label) for q in a.x1.QUADS})


class Audit(unittest.TestCase):
    def test_independent_dense_enumeration(self):
        for k in (16, 64):
            for seed in range(24):
                idx = sorted(np.random.default_rng(seed).choice(256, k, replace=False).tolist())
                for policy in a.POLICIES:
                    self.assertEqual(a.order(idx, policy), worker.permutation(idx, policy))
                    p = a.order(idx, policy)
                    inv = sum(y < x for j, x in enumerate(p) for y in p[j+1:])
                    self.assertEqual(a.structure(idx, policy)["inversions"], inv)
        same_col = list(range(0, 256, 16))
        self.assertIsNone(a.structure(same_col, "half")["left_first"])
        self.assertEqual(a.structure(same_col, "column_rev")["top_first"], 1)
        self.assertEqual(a.structure(list(range(16)), "quad_rev")["left_first"], 0)

    def test_dense_replay_and_tampering(self):
        for k in (16, 64):
            idx = torch.randperm(256, generator=torch.Generator().manual_seed(10))[:k].sort().values
            ref = torch.arange(16)*4
            seq = ([5, 13], 19)
            parts = []
            for i in range(19):
                base = i+15*sum(v < i for v in seq[0])
                if i in seq[0]:
                    ids = ref if i == 5 else idx
                    parts.extend([[base, base+v//16, base+v%16] for v in ids.tolist()])
                else:
                    parts.append([base]*3)
            pos = torch.tensor(parts).T
            z = torch.arange(len(parts)*16).reshape(-1, 16).bfloat16()
            packed = z, pos, [], [(5, 21), (28, 28+k)]
            q = dict(idx=idx, sources=[[i] for i in idx.tolist()], meta=dict(name="wide", hw=[16, 16]),
                     z=z[28:28+k])
            ledger = dict(idx=idx.tolist(), adapted_sha256=a.rs.signature(q["z"]))
            support = dict(idx=ref.tolist(), feature_sha256=a.rs.signature(z[5:21]))
            for policy in a.POLICIES:
                after, meta = worker.transform(packed, [dict(idx=ref), q], policy, return_meta=True)
                args = policy, seq, support, ledger, a.rs.signature(after[1]), len(parts)
                self.assertEqual(a.spatial(meta, *args), meta["permutation"])
                for key in ("inverse", "source_idx", "rope_idx", "source_yx", "input_idx", "restored_sha256",
                            "positions_before_sha256", "reference_idx", "permutation", "origin"):
                    with self.assertRaisesRegex(ValueError, key):
                        a.spatial({**meta, key: None}, *args)

    def test_true_margins_exclude_empty(self):
        # Logits are additive with left +2 and bottom +5, so both marginal gaps are exact.
        for i, q in enumerate(a.x1.QUADS):
            obs = answer("lower-left")
            obs["scores"] = dict(zip(a.x1.QUADS, (1002., 1000., 1007., 1005.)))
            obs["raw"] = a.NONE
            m = a.metrics(obs, q)
            self.assertAlmostEqual(m["margin_h"], -2. if i & 1 else 2.)
            self.assertAlmostEqual(m["margin_v"], 5. if i & 2 else -5.)
            self.assertEqual(m["forced_h"], not i & 1)
            self.assertEqual(m["forced_v"], bool(i & 2))
            self.assertEqual(m["forced"], i == 2)
            self.assertFalse(m["loc"] or m["loc_h"] or m["loc_v"])
            neg = a.metrics(obs, None)
            self.assertTrue(neg["loc"] and neg["three"])
            self.assertNotIn("margin_h", neg)

    def test_paired_changes_and_near_filter(self):
        rows = [dict(loc=q, category=str(i//2), view_id=i) for i, q in enumerate(a.x1.QUADS)]
        by = {p: {r["view_id"]: answer(r["loc"]) for r in rows} for p in a.POLICIES}
        stats = {(r["view_id"], p): dict(inversions=0) for r in rows for p in a.POLICIES}
        for i, r in enumerate(rows):
            by["quad_rev"][i] = answer(a.x1.mirror(r["loc"], "h"))
            stats[i, "quad_rev"] = dict(inversions=[0, 6, 7, 1][i])
        tab = defaultdict(list)
        a.contrasts(tab, dict(k=16, subset="visible"), rows, by, stats, 64, 12)
        match = next(r for r in tab["match"] if r["a"] == "quad_rev")
        self.assertEqual((match["exact"], match["near"], match["near_products"]), (1, 3, 2))
        effects = {r["metric"]: r for r in tab["effects"] if r["a"] == "quad_rev" and r["match"] == "all"}
        h = effects["forced_h"]
        self.assertEqual((h["up"], h["down"], h["lo"], h["hi"]), (4, 0, 1., 1.))
        self.assertEqual(effects["forced_v"]["delta"], 0)
        self.assertEqual(effects["forced_left"]["delta"], 0)
        move = next(r for r in tab["moves"] if r["a"] == "quad_rev" and r["field"] == "forced")
        self.assertEqual((move["source"], move["target"], move["n"]), ("mirror", "truth", 4))

    def test_full_panel_summary(self):
        rows = [dict(category=str(i % 24), group_id=str(i), view_id=i, loc=a.x1.QUADS[i % 4],
                     visibility=("visible", "visible", "normal", "invisible")[i//24 % 4])
                for i in range(384)]
        panels = {"a": rows[:192], "b": rows[192:]}
        idx = sorted(np.random.default_rng(42).choice(256, 64, replace=False).tolist())
        raw = {(i, k): (idx[:k], "x") for i in range(384) for k in (16, 64)}
        values = {(k, ad, p): {r["view_id"]: answer(a.x1.mirror(r["loc"], "h")
            if p == "half_rev" else r["loc"]) for r in rows}
            for k, ad in a.GRID for p in a.POLICIES}
        tab = a.summarize(panels, values, raw, 32, 1)
        self.assertEqual(len(tab["order"]), 384*2*8)
        self.assertEqual(len(tab["match"]), 4*3*5)
        for name in ("match", "order", "effects", "moves"):
            keys = list(tab[name][0])
            self.assertTrue(all(list(v) == keys for v in tab[name]))
        effect = next(x for x in tab["effects"] if x["panel"] == "pooled" and x["metric"] == "loc"
                      and x["match"] == "all" and x["subset"] == "visible" and x["a"] == "half_rev")
        self.assertEqual((effect["n"], effect["products"], effect["delta"]), (192, 24, 1.))

    def test_grid_without_run_access(self):
        plan, parents = a.plans()
        self.assertEqual(len(plan), 12)
        self.assertEqual(set(parents), {f"X1-{k}-{ad}-0" for k, ad in a.GRID})
        for module, expected in a.WORKERS.items():
            self.assertEqual(a.digest(a.EXP/f"lt/{module}.py"), expected)


if __name__ == "__main__":
    unittest.main()
