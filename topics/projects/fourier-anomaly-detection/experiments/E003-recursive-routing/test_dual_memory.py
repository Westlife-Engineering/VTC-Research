"""In-memory G15 fixtures. No model, data files, or registered parents are opened."""
from copy import deepcopy
import io
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import dual_memory as m
from test_joint_diagnostics import prediction, sample, toy


def fixture(i=0, p=True, s=False):
    rec = sample(i)
    base, _, r12 = toy(rec)
    rows = {m.jd.BASE: base}
    for j, name in enumerate(("ag", m.sw.P61, m.sw.MERGER, m.bi.LOW, m.bi.HIGH,
                              "fg", "ff", "uniform"), 1):
        order = list(range(192))
        order[-1] += 10 + j
        rows[name] = prediction(rec, name, order)
        rows[name]["r"] = 0.5
    gates = {}
    for b, high in zip(m.sw.GATES, (p, True, False, s)):
        branch = "H" if high else "L"
        signal = {"PKB0131": m.sw.old.RISK_THRESHOLD if high else 0.}
        name = f"b6_{b}_bin"
        gates[b] = dict(rows[m.bi.HIGH if high else m.bi.LOW], arm=name,
                        branch=branch, signals=signal)
        if b in ("p", "m"):
            ref = m.sw.P61 if b == "p" else m.sw.MERGER
            rows[ref].update(branch="B" if high else "L", signals=signal)
    g11 = {r["arm"]: r for r in m.g11.derive(rec, rows, gates)}
    binary = {g["arm"]: g for g in gates.values()}
    return [deepcopy(x) for x in (rec, rows, binary, r12, g11)]


def state_and_registry():
    roles = dict(A="eval", calibration="cal")
    state = dict(config=dict(name="G15", kind="replay", program="dual_memory.py",
                             parents=m.PARENTS, pred=m.PARENTS, arms=list(m.ARMS),
                             outputs=m.OUTPUTS, samples=list(roles)),
                 samples=roles, receipts={k:k+"-sha" for k in m.PARENTS},
                 parents=[k+"-root" for k in m.PARENTS])
    original = list(fixture()[1])
    cfg = dict(model=m.jd.m.MODEL, size=672, k=192, backend="sdpa", dtype="BF16", tf32=False,
               audit=False, readout="all; FP32 log_softmax Yes 9454 - No 2753")
    runs = {}
    for tag in m.PARENTS:
        if tag == "R01":
            src = dict(cfg, name=tag, arms=original, write_cache=True, cache_run=None)
            frozen = dict(config=src, samples=roles)
        elif tag == "R12":
            src = dict(cfg, name=tag, arms=list(m.jd.ARMS), extension="joint_router", check_arms=True,
                       cache_run="R01-root", reuse_index=dict(source="R01-root"))
            frozen = dict(config=src, samples=roles)
        else:
            parents = ["R01"] if tag == "G06" else ["R01", "G06", "G07"]
            src = dict(name=tag, kind="replay", parents=parents, pred=parents, arms=list(m.g11.ARMS),
                       program="binary_gate.py" if tag == "G06" else "low_action.py")
            frozen = dict(config=src, samples=roles, parents=[k+"-root" for k in parents],
                          receipts={k:k+"-sha" for k in parents})
        runs[tag] = (Path(tag+"-root"), frozen, dict(receipt=tag+"-sha"), ["predictions.jsonl"])
    return state, runs


class TestDualMemory(unittest.TestCase):
    def test_dispatch_and_controls(self):
        labels = ("d_j", "j_d", "d_a", "d_ub", "lf_j")
        self.assertEqual(list(m.ARMS), [f"m15_{b}_{k}" for b in "ps" for k in labels])
        d, j, a = m.jd.DIVERSE, m.jd.JOINT, m.jd.BASE
        for i, p, s in product((0, 2, 3), (True, False), (True, False)):
            data = fixture(i, p, s)
            rec, orig, binary, traj, controls = data
            out = {x["arm"]:x for x in m.derive(*data)}
            self.assertEqual(list(out), list(m.ARMS))
            for b, high in (("p", p), ("s", s)):
                acts = [j,d,a,m.bi.HIGH,j] if high else [d,j,d,d,m.bi.LOW]
                for k, act in zip(labels, acts, strict=True):
                    row = out[f"m15_{b}_{k}"]
                    self.assertEqual(row["action"], act)
                    self.assertEqual(row["branch"], "H" if high else "L")
                    self.assertEqual(row["role"], rec["role"])
                    self.assertEqual(row["gate_arm"], f"b6_{b}_bin")
                    self.assertEqual(row["signals"], binary[row["gate_arm"]]["signals"])
                    source = traj[act] if act in traj else orig[act]
                    self.assertTrue(all(row[field] == source[field] for field in m.bi.SOURCE))
                    self.assertEqual(row["action_source"], "R12" if act in traj else "R01")
                    self.assertEqual(row["readout_source"], "R12" if act == j else "R01")
                    if act in (a, m.bi.LOW):
                        self.assertTrue(m.sw.source_equal(row, controls[f"l11_{b}_lf_a"]))
        with self.assertRaises(ValueError):
            list(m.dispatch({"p":1, "s":False}))

    def test_local_and_cross_run_owner(self):
        data = fixture(p=False)
        out = next(m.derive(*data))
        self.assertEqual(out["readout_arm"], "@R01/A192")
        self.assertNotEqual(out["order"], data[1]["A192"]["order"])
        d, j = m.jd.DIVERSE, m.jd.JOINT
        data[3][d] = dict(data[3][j], arm=d, action=d, readout_arm=j)
        out = next(m.derive(*data))
        self.assertEqual((out["action"], out["readout_source"], out["readout_arm"]), (d,"R12",j))
        data[3][d]["readout_arm"] = d
        with self.assertRaises(ValueError):
            list(m.derive(*data))

    def test_damage(self):
        for block, name, edit in (
            (1, "A192", dict(readout_arm=m.bi.LOW)), (1, m.bi.LOW, dict(action="wrong")),
            (2, "b6_s_bin", dict(signals={"PKB0131":2.})), (2, "b6_p_bin", dict(id="other")),
            (2, "b6_s_bin", dict(steps=1)), (2, "b6_p_bin", dict(branch="L")),
            (3, m.jd.DIVERSE, dict(readout_arm="@R01/ff")),
            (3, m.jd.DIVERSE, dict(yes=123., score=123.)),
            (3, m.jd.JOINT, dict(readout_arm="unknown")),
            (3, m.jd.JOINT, dict(visual_hash="a"*64)), (3, m.jd.JOINT, dict(role="calibration")),
            (3, m.jd.JOINT, dict(gram_sha="b"*64)), (3, m.jd.JOINT, dict(maps_sha="b"*64)),
            (3, m.jd.DIVERSE, dict(hit=1)), (3, m.jd.JOINT, dict(steps=2)),
            (4, "l11_p_lf_a", dict(branch="L")), (4, "l11_s_lf_a", dict(order=list(range(192)))),
        ):
            data = fixture()
            data[block][name].update(edit)
            with self.subTest(arm=name, change=edit), self.assertRaises(ValueError):
                list(m.derive(*data))

    def test_alignment(self):
        a = [("x", 1), ("y", 2)]
        b = [("y", 4), ("x", 3)]
        self.assertEqual(list(m.align(a, a, iter(b), a)), [("x",1,1,3,1), ("y",2,2,4,2)])
        for third in (b[:1], b+b[:1], b[:1]*2, [("z", 99)] + b):
            with self.assertRaises(ValueError):
                list(m.align(a, a, iter(third), a))
        with self.assertRaises(ValueError):
            list(m.align(a, b, iter(b), a))

    def test_lineage(self):
        state, runs = state_and_registry()
        def read_registry(data, parents):
            with patch.multiple(m.st, info=parents.__getitem__, check_stop=lambda:None,
                                manifest=Path, sha=lambda p:state["samples"][p.stem],
                                path_for=lambda tag, file:tag,
                                get=lambda tag:dict(arms=list(m.bg.ARMS if tag=="G06" else m.g11.ARMS))), \
                 patch.object(m.paired, "manifests", return_value={}):
                return m.registry(data)
        self.assertEqual(list(read_registry(state, runs)[1]), m.PARENTS)
        for tag, key, value in (("R12","cache_run","other"), ("R12","k",72),
                                ("G11","program","unknown"), ("R01","tf32",True)):
            wrong = deepcopy(runs)
            wrong[tag][1]["config"][key] = value
            with self.assertRaises(ValueError):
                read_registry(state, wrong)
        runs["G11"][1]["receipts"]["G06"] = "other"
        with self.assertRaises(ValueError):
            read_registry(state, runs)

    def test_entry_point_in_memory(self):
        state, _ = state_and_registry()
        data = [fixture(0), fixture(3, False, True)]
        ids = {rec["id"]: rec for rec, *_ in data}
        specs = {tag: ([], []) for tag in m.PARENTS}
        def stream(paths, records, arms, audit, tag, stop):
            col = 1 + m.PARENTS.index(tag)
            for values in (reversed(data) if tag=="R12" else data):
                yield values[0]["id"], values[col]
        summary, rows = {}, []
        class Capture(m.bi.Replay):
            def __init__(self, folder, arms):
                self.arms = arms
                self.seen = set()
                self.counts = m.Counter()
                self.dispatch = m.Counter()
                self.handle = io.StringIO()
            def __exit__(self, *args):
                rows.extend(map(json.loads, self.handle.getvalue().splitlines()))
                super().__exit__(*args)
            def finish(self, state, **meta):
                summary.update(meta)
        with patch.object(m.st, "get", return_value=state), \
             patch.object(m, "registry", return_value=(ids,specs)), \
             patch.object(m.jd, "blocks", stream), patch.object(m.bi, "Replay", Capture):
            m.main(Path("synthetic/study.json"))
        self.assertEqual(len(rows), 20)
        self.assertEqual(summary["new_forwards"], 0)
        self.assertEqual(sum(r["predictions"] for r in summary["origins"]), 20)
        self.assertEqual([r["role"] for r in rows], ["A"]*10+["calibration"]*10)
        self.assertEqual([r["arm"] for r in rows], list(m.ARMS)*2)
        for row in rows:
            m.jd.m.Value.parse(row)


if __name__ == "__main__":
    unittest.main()
