from collections import defaultdict
import copy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import selector_audit as audit


def point(name, k, shift=0):
    idx = list(range(shift, shift+k))
    return dict(idx=idx, sources=[[i] for i in idx], feature_sha256="a"*64,
                meta=dict(k=k, hw=[16, 16], name=name))


def selector(k=16, shift=0):
    slot = point("selector", k, shift)
    slot["meta"].update(cutoff=1., strict=k-1, tied=2,
                        scores=[0.]*shift+[2.]*(k-1)+[1., 1.]+[0.]*(255-k-shift))
    return slot


def pooled(k):
    groups = audit.pool_groups(448, k)
    grid = [4, 4] if k == 16 else [8, 8]
    return dict(idx=[g[0] for g in groups], sources=groups, feature_sha256="b"*64,
                meta=dict(k=k, hw=[16, 16], name="pool", grid=grid))


class TestSelector(unittest.TestCase):
    def test_registration_required(self):
        root, exp = Path("/unregistered"), Path("/missing")
        with self.assertRaisesRegex(ValueError, "missing registration"):
            audit.registered(root/"runs/vs", root, exp)
        with patch.object(Path, "is_file", return_value=True), patch.object(
                audit, "read", return_value=dict(status="failed")):
            with self.assertRaisesRegex(ValueError, "unaccepted"):
                audit.registered(root/"runs/vs", root, exp)
        with patch.object(audit, "release", return_value=({}, "", {})):
            with self.assertRaisesRegex(ValueError, "incomplete VS1"):
                audit.frozen(root, exp, [], [])

    @unittest.skipUnless(os.environ.get("LT_SELECTOR_PRIOR") == "1", "registered CPU replay only")
    def test_registered_prior_no_masks(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        root, exp = map(Path, (os.environ["LT_ROOT"], os.environ["LT_EXP"]))
        head, gate_file, gate = audit.release(exp)
        jobs = list(audit.old_jobs(root, exp, True))
        files, trace, official = [], defaultdict(dict), {}
        panels = audit.load_panels(root/"manifests", audit.DEVS, 1, files)
        tok = audit.Tokenizer.from_file(str(audit.fo.TOKENIZER))
        compared = 0
        for job in jobs:
            d, c, _, adapter, routes = job
            if adapter.startswith("vs2_"):
                audit.training(c, audit.read(d/"result.json"), "wide", root, exp, head, gate_file)
            pred, run = audit.ingest(job, root, panels, files, tok, trace, gate)
            for route in routes:
                key = c["k"], adapter, route
                if c["label"].startswith("VS0-"):
                    official[key] = pred[route]
                elif key in official:
                    stats = audit.replay_old(official[key], pred[route], run, route)
                    self.assertEqual((stats["changed_first"], stats["changed_scores"]), (0, 0))
                    compared += stats["questions"]
        seen = set()
        for part in panels.values():
            for r in part:
                q, ref = r["view_id"], r["support_view_ids"][0]
                for v, sha in ((q, r["image_sha256"]), (ref, r["support_sha256s"][0])):
                    if v in seen:
                        continue
                    seen.add(v)
                    a, _, _ = audit.cached(root, v, sha, audit.TAPS)
                    b, _, _ = audit.cached(root, v, sha, [16])
                    self.assertTrue(all(torch.equal(a[key], b[key]) for key in ("z", "h16")))
                    slots = ([trace["support"][v]] if v == ref else
                             [s for (_, _, vid), s in trace["query"].items() if vid == q])
                    self.assertTrue(slots)
                    for slot in slots:
                        self.assertEqual(audit.slot_hash(a["z"], slot), slot["feature_sha256"])
        print("prior", len(jobs), "matched questions", compared, "images", len(seen),
              "queries", len(trace["query"]), "positions", len(trace["position"]),
              "ambiguous", sum(t["ambiguous"] for t in trace["cutoff"].values()))

    def test_exact_grid(self):
        self.assertEqual(len(audit.expected("VS1")), 4)
        second = audit.expected("VS2-dev")
        self.assertEqual(len(second), 11)
        self.assertNotIn("VS2-dev-64-pool", second)
        self.assertEqual(second["VS2-dev-16-r69-1s"], (16, "vs2_16_r69_1s", "r69-1s"))
        self.assertIn("VS2-dev-16-full", second)
        self.assertNotIn("full", audit.ROUTES[16])
        self.assertIn("full", audit.ROUTES[64])

    def test_topk_legal_tie_and_drift(self):
        a = selector()
        b = copy.deepcopy(a)
        b["idx"][-1] = 16
        b["sources"][-1] = [16]
        self.assertEqual(audit.cutoff(a), audit.cutoff(b))
        self.assertEqual(audit.cutoff(a)["ambiguous"], 1)
        trace = defaultdict(dict)
        for slot in (a, b):
            check = audit.validate_slot(slot, "selector", 16, "q", trace, None)
            if slot is a:
                audit.stable(trace["query"], (16, "selector", "q"), check, "layout")
            else:
                with self.assertRaisesRegex(ValueError, "layout"):
                    audit.stable(trace["query"], (16, "selector", "q"), check, "layout")
        b["idx"][0] = 15  # two equal entries displace one strictly better entry
        with self.assertRaisesRegex(ValueError, "tie"):
            audit.cutoff(b)
        a["meta"]["tied"] = 3
        with self.assertRaisesRegex(ValueError, "tie"):
            audit.cutoff(a)
        a["meta"]["scores"][-1] = .1
        with self.assertRaisesRegex(ValueError, "BF16"):
            audit.cutoff(a)

    def test_tie_envelope_preserves_observation(self):
        slot = selector()
        old = copy.deepcopy(slot)
        pixels = np.zeros(256, int)
        pixels[16] = 4
        bound = audit.tie_envelope(pixels, slot)
        self.assertEqual((bound["min_hit"], bound["max_hit"], bound["hit_sensitive"]), (0, 1, 1))
        pixels[0] = 1
        bound = audit.tie_envelope(pixels, slot)
        self.assertEqual((bound["min_mass"], bound["max_mass"], bound["hit_sensitive"]), (.2, 1., 0))
        self.assertEqual(old, slot)

    def test_source_replay_and_area(self):
        z = torch.arange(256*8, dtype=torch.float32).reshape(256, 8).bfloat16()
        p = np.zeros(256, int)
        p[17] = 64
        for k in (16, 64):
            s = pooled(k)
            audit.validate_slot(s, "pool", k, "v", {}, None)
            r = audit.area(p, s)
            self.assertEqual(r["support_cells"], 256)
            self.assertEqual(r["mean_weighted_mass"], k/256)
            self.assertEqual(r["max_occupancy"], 64/(4096*(256/k)))
            self.assertNotIn(17, s["idx"])
            self.assertNotEqual(audit.slot_hash(z, s), audit.rs.signature(z[s["idx"]]))
            s["sources"][0][1] = 17
            with self.assertRaisesRegex(ValueError, "pool"):
                audit.validate_slot(s, "pool", k, "v", {}, None)
        dense = point("full", 256)
        audit.validate_slot(dense, "full", 64, "v", {}, None)
        self.assertEqual(audit.slot_hash(z, dense), audit.rs.signature(z))
        a = audit.area(p, point("wide", 16))
        self.assertEqual((a["support_hit"], a["uniform_point_hit"]), (0, 1/16))

    def test_gate_and_scores_across_budgets(self):
        trace = defaultdict(dict)
        gate = dict(sha256="stamp", cut=2.)
        r = point("r69-1s", 16)
        r["meta"].update(F=2., shot=1, cut=2., gate_sha256="stamp", branch="ub")
        audit.validate_slot(r, "r69-1s", 16, "v", trace, gate)
        r["meta"]["branch"] = "lf"
        with self.assertRaisesRegex(ValueError, "gate"):
            audit.validate_slot(r, "r69-1s", 16, "v", trace, gate)
        audit.validate_slot(selector(), "selector", 16, "v", trace, gate)
        with self.assertRaisesRegex(ValueError, "scores across"):
            audit.validate_slot(selector(64), "selector", 64, "v", trace, gate)

    def test_endpoint_match_tracks_logit_only_drift(self):
        run = dict(label="prior", k=16, match_adapter="m512", protocol=dict(taps=[16]))
        obs = {"a": dict(first_id=32, logits=[1., .5])}
        new = {"a": dict(first_id=32, logits=[1., .25])}
        stats = audit.replay_old(obs, new, run, "wide")
        self.assertEqual((stats["changed_first"], stats["changed_scores"], stats["max_abs"]), (0, 1, .25))

    def test_distinct_layout_and_prediction_flows(self):
        panels = {name: [dict(group_id=i, category=str(i), view_id=str(i),
                              visibility="visible" if i < 4 else "normal", mask_pixels=int(i < 4))
                         for i in indices] for name, indices in zip(audit.DEVS, ([0, 1, 4], [2, 3, 5]))}
        pixels = np.zeros(256, int)
        pixels[0] = 1
        trace = defaultdict(dict)
        answers = defaultdict(dict)
        for k, routes in audit.ROUTES.items():
            for name in routes:
                for i in range(6):
                    hit = i in ((0, 2) if name == "selector" else (1, 2))
                    if name == "selector":
                        s = selector(k, int(not hit))
                        trace["cutoff"][k, str(i)] = audit.cutoff(s)
                    elif name == "pool":
                        s = pooled(k)
                    elif name == "full":
                        s = point("full", 256)
                    else:
                        s = point(name, k, int(not hit))
                    trace["query"][k, name, str(i)] = s
                    yes = i in ((0, 3) if name == "selector" else (1,))
                    pred = dict(alarm=yes, invalid=False)
                    if i < 4:
                        pred.update(loc_response=yes, loc=yes, type=yes, singles=yes, forced_loc=True,
                                    forced_type=True, forced_both=True)
                    answers[k, "m512", name][i] = pred
        calls = []
        def mask(row):
            calls.append(row["group_id"])
            return pixels
        tabs = audit.summarize(panels, trace, answers, 16, 42, mask)
        self.assertEqual(calls, [0, 1, 2, 3])
        self.assertFalse(any(r["route"] in ("full", "pool") for r in tabs["points"]))
        self.assertEqual(len(tabs["support"]), 4*11)
        self.assertEqual(len(tabs["ties"]), 6*2)
        matched = [r for r in tabs["effects"] if r["panel"] == "pooled" and r["subset"] == "visible"
                   and r["k"] == 16 and r["base"] == "wide"]
        scores, = [r for r in matched if r["adapter"] == "m512" and r["metric"] == "loc"]
        self.assertEqual((scores["up"], scores["down"], scores["up_new"], scores["down_lost"]), (2, 1, 1, 1))
        hit, = [r for r in matched if r["adapter"] == "layout" and r["metric"] == "hit"]
        self.assertEqual((hit["up"], hit["down"], hit["delta"]), (1, 1, 0.))
        for rows in tabs.values():
            self.assertTrue(all(row.keys() == rows[0].keys() for row in rows))


if __name__ == "__main__":
    unittest.main()
