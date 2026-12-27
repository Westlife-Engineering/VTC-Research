"""G06 synthetic CPU tests. All records and support values are generated here."""
from collections import defaultdict
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

import binary_gate as b
import gate_replay as g
import paired
from frontend import Fields, native
from test_gate_replay import normal, digest, fixture


class Product:
    def __init__(self):
        self.normal = normal()
        self.stats = {p: g.old.fit(self.normal[:, :4 if bg == "p" else 1])
                      for bg, p in g.PARENTS.items()}
        self.source_sha, self.normal_sha = "synthetic-bank", "synthetic-normal"
        self.n = len(self.normal)


def inputs():
    flat = np.full((4, 576), 1.5, np.float32)
    concentrated = np.zeros_like(flat)
    concentrated[:, :8] = 2
    return [*normal(), flat, concentrated, np.zeros_like(flat)]


def registry(root):
    """A fake, self-contained study registry. No imports of the actual study runner."""
    run = root/"parent"
    run.mkdir()
    folder = root/"bank/ds/prod"
    folder.mkdir(parents=True)
    np.save(folder/"normal.npy", normal())
    paired.write(folder/"verified.json", dict(product="ds/prod", revision=g.MODEL,
                 files={"bank.safetensors": {"sha": "bank"}}))
    cert = root/"bank/certified.json"
    paired.write(cert, dict(products={"ds/prod": digest(folder/"normal.npy")}))
    predictions, cache, samples = [], {}, {}
    for role, maps in zip(("A", "calibration"), inputs()[-2:], strict=True):
        sample = dict(id=role, role=role, group_id=role, label=0, tiny=False, dataset="ds",
                      product="prod", sha256=role, image=role)
        paired.write(root/role, sample)
        samples[role] = digest(root/role)
        rows, entry, _ = fixture(root, sample, maps)
        predictions.extend(rows.values())
        cache[role] = entry
    index = run/"cache_index.json"
    paired.write(index, cache)
    paired.write(run/"review.json", dict(details=dict(cache_index=digest(index))))
    path = run/"predictions.jsonl"
    path.write_text("".join(json.dumps(x)+"\n" for x in predictions))
    cfg = dict(model=g.MODEL, k=192, write_cache=True, size=672, cache_run=None, backend="sdpa",
               dtype="BF16", tf32=False, readout="all; FP32 log_softmax Yes 9454 - No 2753",
               arms=list(rows))
    frozen = dict(config=cfg, samples=samples, assets={str(cert): digest(cert)})
    def info(name):
        assert name == "R01"
        return run, frozen, dict(receipt="ok"), [str(path)]
    api = NS(info=info, get=lambda f: json.loads(Path(f).read_text()), R=root,
             manifest=lambda name: root/name, sha=digest)
    study = root/"study.json"
    paired.write(study, dict(config=dict(kind="replay", parents=["R01"], pred=["R01"], samples=list(samples)),
                             samples=samples, parents=[run.name], receipts=dict(R01="ok")))
    return study, api


class Gates(unittest.TestCase):
    def test_shared_binding(self):
        bank = Product()
        bank.raw = {k: NS(is_pinned=lambda: True, nbytes=4096) for k in b.needs("b6_p_orig")[1]}
        for arm, (bg, mode) in b.SPECS.items():
            host = b.bind(bank, arm)
            self.assertTrue(host.metadata["pinned"])
            self.assertTrue(all(t is bank.raw[k] for k, t in host.raw.items()))
            self.assertEqual("MS0297" in host.fit, mode in ("orig", "u"))
            if bg in g.PARENTS:
                self.assertIs(host.fit["layers"], bank.stats[g.PARENTS[bg]]["layers"])
                self.assertEqual(host.new_statistic_bytes, 0)
            else:
                self.assertEqual(host.new_statistic_bytes, host.metadata["statistic_bytes"])

    def test_gate_equivalence_and_interventions(self):
        product = Product()
        fits = g.prepare(product.normal)
        self.assertEqual((len(b.ARMS), len(b.ONLINE_ARMS), len(b.ALIASES)), (11, 17, 6))
        self.assertEqual(set(b.ONLINE_ARMS) - set(b.ARMS), set(b.ALIASES))
        self.assertEqual(set(b.ALIASES.values()), {*b.PARENTS.values(), "p_lf", "m_lf"})
        for arm, (bg, mode) in b.SPECS.items():
            fit = b._fit(product, bg, mode in ("orig", "u"))
            ref = fits[b.KEY[bg]]
            self.assertEqual("MS0297" in fit, mode in ("orig", "u"))
            for key in fit:
                np.testing.assert_array_equal(fit[key], ref[key])
            routes = set()
            for x in inputs():
                keep = b.KEEP[bg]
                data = x[list(keep)]
                orig = g.classify(x, ref, keep, False)
                routes.add(orig[0])
                branch, action, signals = b.classify(arm, data, fit)
                self.assertEqual(signals["PKB0131"], orig[2]["PKB0131"])
                if orig[0] == "L" and mode in ("l", "bin", "swap"):
                    self.assertEqual((branch, action), ("L", g.old.UP_BASE if mode == "swap" else g.old.LOW_FIXED))
                    self.assertEqual(set(signals), {"PKB0131"})
                elif orig[0] != "L" and mode in ("u", "bin", "swap"):
                    self.assertEqual((branch, action), ("H", g.old.LOW_FIXED if mode == "swap" else g.old.UP_BASE))
                    self.assertEqual(set(signals), {"PKB0131"})
                else:
                    self.assertEqual((branch, action, signals), orig)
                if bg in ("p", "m") and mode == "orig":
                    self.assertEqual(b.classify(arm, data, fit, 72), g.old.policy(data, fit, 72))
            self.assertEqual(routes, {"L", "B", "U"})

    def test_online_vs_native_and_aliases(self):
        from test_tracks import concentrated_case
        bank = Product()
        gram, _, residual = concentrated_case(2)
        for x in inputs():
            f = NS(p=NS(shape=(24, 24)), bank=bank, gram=gram, a=torch.from_numpy(x[0]),
                   layer=lambda i: torch.from_numpy(x[i//8]), local=x[0, ::-1].copy(), residual=residual)
            for arm, (bg, mode) in b.SPECS.items():
                rows, info = b.pick(f, arm)
                action = info["action"]
                expected, _ = native.select(action, (24, 24), 192, gram,
                                             f.local if action == g.old.SIDE else x[0], residual)
                np.testing.assert_array_equal(rows, expected)
                self.assertEqual(info["maps_sha"], g.sha_array(x[list(b.KEEP[bg])]))
                self.assertEqual(info["steps"], 370 if info["branch"] == "U" else 192)
                self.assertEqual(info["local_used"], action == g.old.SIDE)
                self.assertEqual(info["residual_used"], info["dual"] or action not in (g.old.SIDE, g.old.UP_BASE))
                if info["dual"]:
                    _, truth = native.select(None, (24, 24), 192, gram, x[0], residual)
                    self.assertEqual({key: info[key] for key in truth}, truth)
                if bg in ("p", "m") and mode == "l":
                    orig = g.old.policy(x[list(b.KEEP[bg])], bank.stats[b.PARENTS[bg]], 192)
                    self.assertEqual((info["branch"], action, info["x"]), g.resolve(orig, info["x"], "lf"))

    def test_physical_banks_and_deferred_search(self):
        rng = torch.Generator().manual_seed(73)
        def raw(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)
        p = NS(shape=(24, 24), query=raw(576, 8), inverse=None,
               blocks={n: raw(2304, 1280) for n in (8, 16, 24)})
        product = Product()
        product.raw = dict(merger=raw(2053, 8), window3=torch.stack([torch.zeros(576), torch.ones(576)]))
        product.raw.update({f"layer{n}": raw(16, 1280) for n in p.blocks})
        quality = Fields(p, product)
        deferred = b._online_fields()(p, product)
        self.assertTrue(torch.equal(quality.a, deferred.a))
        self.assertTrue(torch.equal(quality.indices, deferred.indices))
        np.testing.assert_array_equal(quality.residual, deferred.residual)
        self.assertIsNone(deferred._sim_parts)
        for arm, (bg, mode) in b.SPECS.items():
            host = b._Host(product, arm)
            taps, keys = b.needs(arm)
            self.assertEqual(taps, {"p": (8,16,24), "m": (), "h": (8,16), "s": (16,)}[bg])
            self.assertEqual("window3" in keys, mode in ("orig", "l"))
            self.assertEqual(set(host.raw), set(keys))
            bytes_fit = 16 * (1 + len(taps) + 1 + int(mode in ("orig", "u")))
            self.assertEqual(host.metadata["statistic_bytes"], bytes_fit)
            self.assertEqual(host.new_statistic_bytes, bytes_fit if bg in ("h", "s") else 0)
            self.assertEqual(host.resident_bytes, sum(product.raw[k].nbytes for k in keys)+bytes_fit)
            rows, info = host.pick(p)
            truth, ref = b.pick(quality, arm)
            np.testing.assert_array_equal(rows, truth)
            self.assertEqual(info.pop("bank_bytes"), sum(product.raw[k].nbytes for k in keys
                             if k != "window3" or info["local_used"]))
            ref.pop("maps_sha")
            self.assertEqual(info, ref)

    def test_replay_matches_live_selection(self):
        from test_tracks import concentrated_case
        bank = Product()
        gram, _, residual = concentrated_case(2)
        fits = g.prepare(bank.normal)
        with tempfile.TemporaryDirectory() as tmp:
            for i, x in enumerate(inputs()[-3:]):
                sample = dict(id=str(i), sha256="sim", role="A", group_id="group",
                              dataset="ds", product="p", label=0)
                rows, _, cached = fixture(Path(tmp), sample, x)
                _, pos, qpos, _ = cached
                f = NS(p=NS(shape=(24, 24)), bank=bank, gram=gram, a=torch.from_numpy(x[0]),
                       layer=lambda n: torch.from_numpy(x[n//8]), local=x[0, ::-1].copy(), residual=residual)
                for action in g.ACTIONS:
                    order, _ = native.select(action, (24, 24), 192, gram,
                                             f.local if action == g.old.SIDE else x[0], residual)
                    live = np.ones(613, bool)
                    live[qpos] = False
                    live[qpos[order]] = True
                    rows[action].update(order=order.tolist(), selected=sorted(order.tolist()),
                                        position_hash=g.sha_array(pos[:, :, live]))
                for bg, name in g.PARENTS.items():
                    branch, action, d = g.resolve(g.old.policy(x[list(b.KEEP[bg])], bank.stats[name], 192),
                                                  g.disagreement(rows))
                    rows[name].update({key: rows[action][key] for key in (*g.READOUT, "order")})
                    rows[name].update(action=action, x=d, readout_arm=action, branch=branch)
                out = io.StringIO()
                groups = defaultdict(lambda: defaultdict(list))
                b.replay(sample, rows, cached, fits, b.ARMS, out, groups)
                for row in map(json.loads, out.getvalue().splitlines()):
                    order, info = b.pick(f, row["arm"])
                    self.assertEqual(row["order"], order.tolist())
                    self.assertEqual({key: row[key] for key in info}, info)

    def test_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file, api = registry(root)
            b.main(file, api)
            out = root/"out"
            self.assertEqual({p.name for p in out.iterdir()},
                             {"predictions.jsonl", "summary.json", "audit.json", "groups.jsonl", "actions.jsonl"})
            ids = paired.manifests(root/"A", root/"calibration")
            path = out/"predictions.jsonl"
            paired.predictions(ids, {"arms": list(b.ARMS)}, [path], False)
            summary = api.get(out/"summary.json")
            self.assertEqual(summary["parent_matches"], {g.P61: 2, g.MERGER: 2})
            self.assertEqual(len(summary["changes"]), 22)
            for r in summary["changes"]:
                bg, mode = b.SPECS[r["arm"]]
                self.assertEqual(r["parent"], b.PARENTS[bg])
                self.assertEqual(r["groups"], 1)
                if r["role"] == "A":
                    self.assertEqual(r["branch_changes"], int(mode != "l"))
            for row in paired.records([path]):
                self.assertTrue(set(g.SIGNATURE).union(g.READOUT, ("sha256","steps","signals")) <= row.keys())
                self.assertEqual(row["steps"], sum(row["tracks"].values()))
                if row["branch"] == "U":
                    self.assertEqual((row["x"], row["prefix"], row["steps"]), (1, 178, 370))
            audit = api.get(out/"audit.json")
            self.assertEqual(len(audit["outputs"]), 4)
            for entry in audit["outputs"]:
                self.assertEqual(digest(entry["path"]), entry["sha256"])

    def test_rejects_aliases_or_wrong_sources(self):
        for edit in (dict(arms=list(b.ONLINE_ARMS)), dict(pred=["G02"]), dict(samples=["A"])):
            cfg = dict(kind="replay", pred=["R01"], parents=["R01"], samples=["A","calibration"])
            cfg.update(edit)
            api = NS(get=lambda _: {"config": cfg}, sha=None, R=None)
            with self.assertRaises(ValueError):
                b.main("synthetic", api)
        with self.assertRaises(KeyError):
            b.needs("b6_m_swap")
        with self.assertRaises(ValueError):
            b.classify("b6_h_bin", normal()[0], {})


if __name__ == "__main__":
    unittest.main()
