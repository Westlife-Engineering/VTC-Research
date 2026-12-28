"""CPU-only counterexamples for A6. All rows, responses and trajectories are synthetic."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch, Mock

import numpy as np

from lt import fit_choice as fc, fit_read as fr, fit_probe as fp


def panel():
    return [dict(category=i, visibility=state)
            for i in range(4) for state in ("normal", "visible", "visible", "invisible")]


def curves(train, validation):
    rows = panel()
    indices = fc.unique_keys()
    summaries, data = [], {}
    for a, phase, s in indices:
        i = fc.GRID.index(s)
        summaries.append(dict(arch=a, phase=phase, step=s, cohort="fixed192", ce=train[i]))
        ce = np.broadcast_to(validation[i], (len(rows),)).astype(float)
        data[a, phase, s] = {fc.HOLD["select"]: {"ce": ce}}
    with patch.object(fc, "manifest", return_value=(rows, "dummy")), \
         patch.object(fc, "summary_tables", return_value=summaries):
        return fc.choose_curves(data)


class IndependentFit(unittest.TestCase):
    def test_grid_and_selection_cost(self):
        # Shared steps occur once, late steps twice per architecture.
        self.assertEqual(fc.GRID, (0, 24, 48, 96, 192, 288, 384))
        self.assertEqual(len(fc.unique_keys()), 40)
        _, points, decisions, needed = curves(range(7, 0, -1), [7, 6, 5, 4, 1, 1, 3])
        self.assertEqual((len(points), len(decisions), len(needed)), (56, 8, 24))
        self.assertEqual({x["minimum"] for x in decisions}, {192})
        self.assertEqual({s for _, _, s in needed}, {0, 96, 192, 384})
        _, _, zeros, baseline = curves(range(7, 0, -1), [1]*7)
        self.assertEqual({r["minimum"] for r in zeros}, {0})
        self.assertEqual({s for _, _, s in baseline}, {0, 96, 384})

    def test_product_draws_observation_weighted(self):
        # Unequal product sizes distinguish block resampling from product macro-averaging.
        products = ["x", "y", "x"]
        w = fc.product_matrix(products)
        self.assertEqual(w.shape, (2000, 3))
        np.testing.assert_array_equal(w, fc.product_matrix(products, seed=20261228))
        unique, counts = np.unique(w, axis=0, return_counts=True)
        np.testing.assert_allclose(unique, [[0., 1., 0.], [1/3]*3, [.5, 0., .5]])
        np.testing.assert_allclose(counts / 2000, [.25, .5, .25], atol=.04)
        # The same product-specific nuisance term cancels on every paired draw.
        x = np.array([0., 100., 0.])
        _, _, _, sd, delta = fc.select(np.stack([x + 1, x]), w)
        np.testing.assert_allclose(delta[:, 0], 1)
        np.testing.assert_allclose(sd, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            fc.product_matrix(["x", "x"])

    def test_one_se_inclusive_tie_and_nonfinite(self):
        w = np.array([[1., 0.], [.5, .5], [0., 1.]])
        # The earlier gap draws 0, 1, 2 have sample SD exactly 1. The first draw ties.
        x = np.array([[2., 4.], [2., 2.]])
        best, early, p, sd, _ = fc.select(x, w)
        self.assertEqual((best, early), (1, 0))
        np.testing.assert_array_equal(sd, [1, 0])
        np.testing.assert_allclose(p, [1/3, 2/3])
        x[0] += 1e-6
        self.assertEqual(fc.select(x, w)[:2], (1, 1))
        x[1, 1] = np.nan
        with self.assertRaises(ValueError):
            fc.select(x, w)

    def test_selection_optimism(self):
        # Across all four equally probable two-product draws the two arms have equal risk.
        # Choosing the smaller draw mean biases the apparent improvement by 0.5.
        w = np.array([[1., 0.], [.5, .5], [.5, .5], [0., 1.]])
        x = np.array([[2., 0.], [0., 2.]])
        best, _, p, _, gaps = fc.select(x, w)
        self.assertEqual(best, 0)
        np.testing.assert_allclose(p, [.75, .25])
        self.assertEqual(gaps.min(axis=1).mean(), -.5)
        held_out = np.array([1., 1.])
        self.assertEqual(p @ held_out, held_out[best])

    def test_learning_and_separation(self):
        dec = list(range(7, 0, -1))
        validation = [7, 6, 5, 4, 1, 2, 3]
        for train, val, end, split, positive in (
            (dec, dec, True, False, False),
            (dec, [7, 6, 5, 4, 3, 1, 2], False, False, False),
            (dec, validation, False, True, True),
            ([7, 6, 5, 4, 3, 1, 2], validation, False, False, False),
            (dec, validation[:5] + [np.repeat([0., 2., 2., 2.], 4), 3], False, True, False),
        ):
            with self.subTest(training=train, validation=val):
                _, _, ds, _ = curves(train, val)
                for d in ds:
                    self.assertEqual((d["improving_at_boundary"], d["sustained_divergence"],
                                      d["positive_lower_limits"]), (end, split, positive))

    def test_triplet_order_menu_tie_and_calibration(self):
        self.addCleanup(fr.positions.cache_clear)
        row = dict(group_id="g", object_id="o", view_id="v", support_view_ids=["support"],
                   visibility="visible", questions={})
        layout = dict(panel="warm", index=0, id=100, route="global", view_id="v",
                      positions=["0"*64]*3, slots=[])
        for n, method in [(16, "pool"), (64, "global")]:
            layout["slots"].append(dict(idx=list(range(n)), meta=dict(name=method, k=n),
                                        feature_sha256="0"*64))
        answers = []
        for f, ids, z in [("vis", ["Yes", "No"], [0., -1000.]),
                          ("type", ["AK", "CH", fr.NONE], [1., 1., 2.]),
                          ("loc", ["upper-left", "upper-right", fr.NONE], [0., -1., 2.])]:
            letters = list("ABC"[:len(ids)])
            row["questions"][f] = dict(letters=letters, option_ids=dict(zip(letters, ids)),
                    target=0, answer="A", question_id=f, prompt=f)
            pred = letters[np.argmax(z)]
            answers.append(dict(run_id="run", field=f, question_id=f, view_id="v", object_id="o",
                    group_id="g", support_view_ids=["support"], layout_id=100, adapter="test",
                    route="global", kq=64, kr=[16], kextra=0, length=100, panel="warm", index=0,
                    prompt_sha256=sha256(f.encode()).hexdigest(), logits=z, target=0,
                    option_order=ids, pred=pred, first_id=32+letters.index(pred),
                    ce=np.logaddexp.reduce(z)-z[0]))

        def score(triple):
            tok = Mock()
            tok.decode.side_effect = lambda ids, **kw: chr(33+ids[0])
            with patch.object(fr, "tokenizer", return_value=tok), \
                 patch.object(fr, "offsets", return_value=[5, 10, 22]):
                return fr.triplet(Path("run"), dict(adapter="test"), row, "warm", 0, 100, layout, triple)

        pos, length = fr.fo.positions([5, 10, 22], layout["slots"], 16)
        self.assertEqual(length, 100)
        layout["positions"] = [pos]*3
        out = score(answers)
        self.assertEqual((out["type_strict"], out["loc_strict"], out["singles"]), (False, True, False))
        self.assertAlmostEqual(out["ce"], sum(a["ce"] for a in answers)/3)
        self.assertAlmostEqual(out["hit"], 1/3)
        self.assertAlmostEqual(out["vis_brier"], 0.)
        tied = deepcopy(answers)
        tied[0].update(pred="?", first_id=30, logits=[0., 0.], ce=np.log(2.))
        obs = score(tied)
        self.assertEqual((obs["vis_hit"], obs["vis_invalid"], obs["vis_menu_hit"]), (False, True, .5))
        summary = fc.line([row], {k: np.array([v]) for k, v in obs.items()}, "toy", "all")
        self.assertAlmostEqual(summary["menu_confidence_minus_accuracy"], obs["confidence"]-1/6)
        with self.assertRaises(ValueError):
            score(answers[::-1])
        for key, value in (("length", 101), ("first_id", 32), ("layout_id", 0),
                           ("group_id", "other"), ("support_view_ids", ["x"]),
                           ("prompt_sha256", "0"*64), ("question_id", "loc"), ("target", 1),
                           ("option_order", ["CH", "AK", fr.NONE]), ("kq", 16), ("pred", "A"),
                           ("ce", answers[1]["ce"]+2.1e-5)):
            bad = deepcopy(answers)
            bad[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(bad)

    def test_selection_interaction(self):
        # The same nuisance shock is shared across architectures. Even a product-level
        # bootstrap must cancel it in the paired interaction, at both fixed budgets.
        rows = panel()
        noise = np.repeat([1., 2., 3., 4.], 4)
        data, decisions = {}, []
        for arch in fc.ARCHES:
            main = arch == "m512"
            for phase in fc.PHASES:
                step = 192 if main else 288
                decisions.append(dict(arch=arch, phase=phase, minimum=step))
                for s in (*fc.START, step):
                    val = {0: 7, 96: 4 if main else 5, step: 3 if main else 2, 384: 6}[s]
                    ce = val + noise*(2 if s == step else 1)
                    mock = {field: ce for field in ("ce", "vis_ce", "type_ce", "loc_ce", "brier")}
                    for f in ("hit", "singles", "joint_strict", "vis_alarm", "loc_hit", "type_hit"):
                        mock[f] = np.tile([0., 1., 0., 1.] if main else [0., 0., 1., 1.], 4)
                    data[fc.key(arch, phase, s)] = {fc.HOLD["recheck"]: mock}
        with patch.object(fc, "manifest", return_value=(rows, "dummy")), \
             patch.object(fc, "summary_tables", return_value=[]):
            _, comparisons = fc.recheck_tables(data, decisions)
        for phase in fc.PHASES:
            part = [r for r in comparisons if r["arch"]=="t320" and r["phase"]==phase]
            ce = {(r["comparison"], r["common_reference"] or r["before_step"]): r
                  for r in part if r["metric"] == "ce"}
            for key, value in [
                (("equal_steps", 96), 1), (("equal_steps", 384), 0),
                (("selected_vs_selected", 192), -1),
                (("selection_interaction", 96), -2), (("selection_interaction", 384), -1),
            ]:
                self.assertEqual([ce[key][field] for field in ("delta", "lo", "hi")], [value]*3)
            vis, = [r for r in part if r["comparison"]=="selected_vs_selected" and r["metric"]=="singles"]
            self.assertEqual((vis["n"], vis["up"], vis["down"], vis["delta"]), (8, 4, 4, 0.))

    def test_preload_guard(self):
        # Validate config metadata only. No manifests are opened.
        name = fp.HOLD["select"]
        root = Path("/toy")
        with patch.object(fp, "ROOT", root), patch.dict(fp.LOCK, {name:"toy"}):
            path = str(root/"manifests"/(name+".jsonl"))
            cfg = dict(action="prepare", panels=[name], manifests={path:"toy"}, side=448, taps=[16],
                       slots=[0], ref_k=[16], start=0, stop=None, stride=6, label="A6-cache-select-0")
            fp.precheck(cfg)
            for changed in (dict(action="train"), dict(fit_gate=True), dict(manifests={"other":"toy"}),
                            dict(manifests={path:"wrong"}), dict(start=6)):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    fp.precheck({**cfg, **changed})
            cfg = fp.plan("select", "t320", "shared", 96)
            cfg.update(action="eval", fit_count=fp.SIZE, fit_sha256="toy",
                       manifests={path:"toy", str(root/"manifests/warm.jsonl"):fp.DATA["warm"][1]})
            fp.precheck(cfg)
            for changed in (dict(manifests={**cfg["manifests"], "foreign":"other"}), dict(fit_count=12),
                            dict(vision_position="zero"), dict(fit_sha256="other"), dict(fit_choice="bad")):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    fp.precheck({**cfg, **changed})

    def test_snapshot_identity(self):
        path = Path("/toy/runs/example/step-00096.pt")
        receipt = (dict(label="A1-m512", arch="m512"), {path.name: dict(sha256="file")})
        state = dict(arch="m512", step=96, stream="frozen", weights={"up": fr.torch.zeros(1)})
        read_weight = fr.weight.__wrapped__
        args = path, "A1-m512", "m512", 96
        with patch.object(fr, "receipt", return_value=receipt), patch.object(fr, "digest", return_value="file"), \
             patch.object(fr, "read", return_value={"stream":"frozen"}), \
             patch.object(fr.torch, "load", return_value=state) as load:
            self.assertEqual(read_weight(*args)[1], "file")
            self.assertEqual(load.call_args.kwargs["map_location"], "cpu")
            for changed in (dict(arch="m128"), dict(step=192), dict(stream="different")):
                load.return_value = {**state, **changed}
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    read_weight(*args)
            load.reset_mock()
            with patch.object(fr, "digest", return_value="unregistered"), self.assertRaises(ValueError):
                read_weight(*args)
            load.assert_not_called()
