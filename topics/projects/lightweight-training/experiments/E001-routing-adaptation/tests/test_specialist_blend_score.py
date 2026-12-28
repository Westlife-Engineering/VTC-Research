"""A13d synthetic panels and mock registrations. Never open a real score or model."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from lt import specialist_blend_score as score

sr, sb = score.sr, score.sb


def synthetic():
    status = ["visible"] * 4 + ["normal"] * 2 + ["invisible"] * 2
    rows = [dict(category=i//8 % 24, group_id=i, visibility=status[i % 8]) for i in range(384)]
    panels = dict(dev1=rows[:192], dev2=rows[192:])
    obs = {}
    template = dict.fromkeys((*sr.nr.OUTCOMES["visible"], *sr.EXTRA, "ce", "invalid"), 0)
    for a in sr.NETS:
        for route in sr.ROUTES:
            obs[a, "shared", "start", 0, route] = [template.copy() for _ in rows]
            for mode in ("base", "slow"):
                for train in ("mean", "wide", "div"):
                    obs[a, train, mode, 192, route] = [template.copy() for _ in rows]
    # Item 0 flips in opposite directions. Items 1 and 192 share a product across panels.
    for key, ids in ((("wide", "wide"), [0]), (("mean", "div"), [0, 1, 192]),
                     (("mean", "wide"), [1, 8, 192]), (("div", "div"), [16]),
                     (("div", "wide"), [24]), (("shared", "wide"), [32, 40])):
        train, route = key
        m, step = ("start", 0) if train == "shared" else ("base", 192)
        for i in ids:
            obs["m512", train, m, step, route][i]["singles"] = 1
    for route in sr.ROUTES:
        obs["t320", "div", "slow", 192, route][24]["singles"] = 1
    mean = obs["m512", "mean", "base", 192, "wide"]
    mean[4]["vis_alarm"] = 1
    mean[6]["vis_alarm"] = 1
    mean[1].update(ce=1., type_ce=3., binding_hit=1, loc_hit=1)
    return panels, obs


class BlendScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = score.analyze(*synthetic(), draws=120)

    def effect(self, metric="singles", subset="visible", route="both", ref="specialist", panel="pooled"):
        r, = [r for r in self.tables["effects"] if (r["arch"], r["mode"], r["panel"], r["metric"],
              r["subset"], r["route"], r["reference"]) == ("m512", "base", panel, metric, subset, route, ref)]
        return r

    def test_product_pairing_and_discordance(self):
        rows = self.tables["primary"]
        self.assertEqual({(r["arch"], r["mode"]) for r in rows}, set(score.GRID))
        r = self.effect()
        self.assertEqual((r["n"], r["products"], r["pairs"]), (192, 24, 384))
        self.assertEqual((r["up"], r["down"], r["pair_up"], r["pair_down"]), (3, 1, 6, 2))
        delta = np.zeros(192)
        delta[[1, 4, 8, 96]] = [1., .5, -.5, 1.]
        self.assertEqual(r["delta"], delta.mean())
        products = np.tile(np.repeat(np.arange(24), 4), 2)
        expected = sr.fc.product_matrix(products, draws=120) @ delta
        np.testing.assert_allclose((r["lo"], r["hi"]), sr.fc.ci(expected), atol=1e-15)
        self.assertEqual(self.effect(panel="dev2")["delta"], 1/96)

    def test_control_uses_same_deployment(self):
        self.assertEqual(self.effect(route="wide")["delta"], 2/192)
        self.assertEqual(self.effect(route="div", ref="opposite")["delta"], 3/192)
        self.assertEqual(self.effect(route="wide", ref="start")["delta"], 1/192)
        self.assertEqual(self.effect(route="div", ref="start")["delta"], 3/192)
        for subset in ("normal", "invisible"):
            self.assertEqual(self.effect("vis_alarm", subset, "wide")["delta"], 1/96)
        self.assertEqual(self.effect("binding_hit")["delta"], .5/192)
        ce = self.effect("ce", "all")
        self.assertEqual(ce["delta"], .5/384)
        self.assertIsNone(ce["pair_up"])
        self.assertIsNone(ce["down"])

    def test_dominance_requires_one_fixed_weight_and_strict_win(self):
        rows = {r["fixed_train"]: r for r in self.tables["dominance"]
                if (r["arch"], r["mode"], r["panel"]) == ("t320", "slow", "pooled")}
        self.assertEqual((rows["wide"]["fixed_ahead_both"], rows["div"]["fixed_ahead_both"]), (0, 1))
        self.assertEqual(rows["div"]["wide_delta"], -1/192)

    def test_reject_wrong_grid_bad_values_and_repeat(self):
        panels, obs = synthetic()
        key = "m512", "div", "slow", 192, "wide"
        obs[key][0]["ce"] = np.nan
        self.assertRaisesRegex(ValueError, "invalid metric", score.analyze, panels, obs)
        obs["m512", "div", "slow", 96, "wide"] = obs.pop(key)
        self.assertRaisesRegex(ValueError, "coverage", score.analyze, panels, obs)
        panels["dev2"][0]["group_id"] = 0
        self.assertRaisesRegex(ValueError, "duplicate item", score.analyze, panels, obs)

    def test_blend_parent_and_result_checks(self):
        info = dict(weights="mixed")
        for r in sr.ROUTES:
            info[r] = dict(run=r, init=r, weights=r, sha256=r)
        sources = {("m512", r, "base", 192): info[r] for r in sr.ROUTES}
        c = dict(sr.st.COMMON, **sb.COMMON, **sb.job("m512", "base", info), seed=42,
                 manifests=sr.MANIFESTS, source_dir="src", source_hash="sha", commit="c", soft_limit=1580)
        res = dict(blend=deepcopy(info), weights="mixed", processed=384, cache_hits=768, cache_writes=0)
        card = dict(parent_run_ids=["wide", "div"], acceptance=dict(weights="mixed"))
        meta = dict(configuration={}, definitions={}, runs=[dict(protocol=dict(env_hash=c["env_hash"]))])
        args = ("m512", "base", "stub", sources, meta)
        with patch.object(sr.vs, "registered", return_value=(c, res, {})), \
             patch.object(sr.nt, "planned", return_value="spec"), \
             patch.object(sb, "build", return_value=(None, info)), \
             patch.object(sb, "digest", side_effect=lambda p: sr.MANIFESTS[str(p)]), \
             patch.object(sr.nr, "definitions", return_value={}), patch.object(score, "read", return_value=card):
            self.assertEqual(score.deployment(*args)[1], info)
            card["parent_run_ids"].reverse()
            self.assertRaisesRegex(ValueError, "parent runs", score.deployment, *args)
            card["parent_run_ids"].reverse()
            res["blend"]["div"]["sha256"] = "changed"
            self.assertRaisesRegex(ValueError, "blend weights", score.deployment, *args)
            res["blend"] = info
            c["micro_eval"] = 3
            self.assertRaises(ValueError, score.deployment, *args)

    def test_reject_layout_and_host_drift(self):
        trace = dict(query=dict.fromkeys(range(768), 1), position=dict.fromkeys(range(3072), 2),
                     support={0: 3}, host=dict.fromkeys(score.HOST, 4))
        meta = dict(trace={k: sr.nr.trace_hash(trace[k]) for k in ("query", "position", "support")},
                    runs=[dict(protocol=trace["host"].copy())])
        score.verify_layout(trace, meta)
        for name in trace:
            altered = deepcopy(trace)
            altered[name][next(iter(altered[name]))] = "changed"
            self.assertRaisesRegex(ValueError, "mismatch", score.verify_layout, altered, meta)

    def test_mock_cli_full_grid_and_output(self):
        panels, items = synthetic()
        fixed = {key: v for key, v in items.items() if key[1] != "mean"}
        mapping, sources = sr.bind({(a, r, m, step): dict(
            weights=(name := f"{a}-{r if step else 'shared'}-{m}"), run=name, sha256=name)
            for a in sr.NETS for r in sr.ROUTES for m, step in (("start", 0), ("base", 192), ("slow", 192))})
        controls = [dict(arch=a, train=t, mode=m, step=step, label=source["run"], run_id=source["run"],
                         protocol=dict(weights=source["weights"]))
                    for (a, t, m, step), source in sources.items()]
        meta = dict(choice=None, training_receipt=sb.RECEIPT, files=[], runs=controls)
        names = {sb.label(a, m): (a, m) for a, m in score.GRID}
        spec = dict(jobs=[dict(label=k) for k in names])

        def fake_job(a, m, run, source, history):
            return (run, dict(parents=[source[a, r, m, 192]["run"] for r in sr.ROUTES])), dict(weights=run)

        def ingest(job, *args):
            label = job[0]
            a, m = names[label]
            raw = {r: items[a, "mean", m, 192, r] for r in sr.ROUTES}
            return raw, dict(run_id=label, label=label, protocol=dict(weights=label), batches=[4])

        target = score.ROOT / "scores/a13d-mock-no-write"
        def fake_digest(path):
            return sb.PLAN if path.name == "SPECIALIST-BLEND.md" else sb.RECEIPT

        with patch.object(score.sys, "argv", ["score", "--out", str(target)]), \
             patch.object(score.os, "sched_getaffinity", return_value={32}), \
             patch.dict(score.os.environ, CUDA_VISIBLE_DEVICES=""), \
             patch.object(score, "digest", side_effect=fake_digest), patch.object(score, "read", return_value=spec), \
             patch.object(sr, "prepare", return_value=(mapping, sources, {"a13-dev-fixed": {}}, None)), \
             patch.object(sr, "collect", return_value=(panels, fixed, [], meta, {})), \
             patch.object(sr.rd.fd, "registrations", return_value={n: n for n in names}), \
             patch.object(sb, "spec", return_value=spec), patch.object(sr.fit_read, "tokenizer"), \
             patch.object(score, "deployment", side_effect=fake_job), patch.object(score, "verify_layout") as layout, \
             patch.object(sr.vs, "ingest", side_effect=ingest), patch.object(sr, "observe",
                 side_effect=lambda row, pred: pred[row["group_id"]]), patch.object(sr.vs, "save") as save, \
             patch("builtins.print"):
            score.main()
        self.assertEqual(layout.call_count, 4)
        out, tables, summary = save.call_args.args
        self.assertEqual(out, target)
        self.assertEqual(len(summary["arms"]), 28)
        self.assertEqual((len(tables["primary"]), len(tables["endpoints"]), len(tables["dominance"])), (4, 14, 24))
        self.assertTrue(all(rows and all(row.keys() == rows[0].keys() for row in rows) for rows in tables.values()))
        self.assertEqual((summary["bootstrap"], summary["seed"]), (2000, 20261228))
        json.dumps(summary, allow_nan=False)

    def test_no_selection(self):
        with patch.object(score, "digest", side_effect=[sb.PLAN, sb.RECEIPT]), \
             patch.object(sr, "prepare", return_value=({}, {}, {}, "forbidden")) as prepare, \
             patch.object(sr, "collect") as collect:
            self.assertRaisesRegex(ValueError, "fixed controls", score.collect)
            prepare.assert_called_once_with(None)
            collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
