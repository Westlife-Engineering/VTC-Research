"""Synthetic G21 checks. All samples and action evidence are built in memory."""
import copy
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import mixed_actions as mix


def sample(p, s8, s16, role="A"):
    item = dict(id="test", role=role, sha256="a"*64)

    def source(name, high, gate, compact=None):
        action = mix.bi.HIGH if high else mix.bi.LOW
        side = "h" if high else "l"
        origin = f"a14_r{compact}_{side}" if compact else action
        i = int(high) + {None: 0, 8: 2, 16: 4}[compact]
        selected = list(range(i, i+192))
        row = dict(**item, arm=name, action=action, branch=side.upper(), x=None, steps=192,
                   n=576, k=192, grid=[24,24], text_rows=37, visual_hash="vis", mask_hash="mask",
                   ids_hash="ids", position_hash_full="full", position_hash=str(i), hit=None,
                   defect=None, coverage=None, selected=selected, order=selected[::-1],
                   yes=i, no=-1, score=i+1, signals=dict(PKB0131=mix.sw.old.RISK_THRESHOLD-int(not high)),
                   maps_sha=gate, readout_arm=origin)
        if name != mix.ORIGINAL:
            row["source_arm"] = origin
        return row

    binary = {mix.ORIGINAL: source(mix.ORIGINAL, p, "original")}
    rows = {}
    for cap, small in ((8,s8), (16,s16)):
        for code in ("fff","sfs","ssf","ofs","sss"):
            key = f"r14_r{cap}_{code}"
            gate = "original" if code == "ofs" else code[:2]+str(cap)
            rows[key] = source(key, p if code == "ofs" else small, gate, cap if code.endswith("s") else None)
    return item, binary, rows


class TestMix(unittest.TestCase):
    def test_all_dispatches_and_roles(self):
        for bits in product((False,True), repeat=3):
            for role in ("A", "calibration"):
                item, binary, compact = sample(*bits, role=role)
                originals = copy.deepcopy((binary, compact))
                rows = list(mix.derive(item, binary, compact))
                self.assertEqual([r["arm"] for r in rows], mix.ARMS)
                self.assertEqual(len(set(mix.ARMS)), 8)
                self.assertEqual(originals, (binary, compact))
                for row in rows:
                    _, cap, gate, side = row["arm"].split("_")
                    high = bits[0] if gate == "orig" else bits[1 if cap == "r8" else 2]
                    take = (side == "h") == high
                    name = f"r14_{cap}_"
                    full = binary[mix.ORIGINAL] if gate == "orig" else compact[name+"ssf"]
                    small = compact[name+("ofs" if gate == "orig" else "sss")]
                    chosen = small if take else full
                    self.assertEqual(row["parent_arm"], chosen["arm"])
                    self.assertEqual(row["gate_arm"], full["arm"])
                    self.assertEqual(row["action_source"], "R14" if take else "R01")
                    self.assertEqual(row["source_arm"], chosen.get("source_arm", chosen["action"]))
                    for k in mix.bi.SOURCE:
                        self.assertEqual(row[k], chosen[k])
                    for k in mix.GATE:
                        self.assertEqual(row[k], full[k])

    def test_shared_readout_and_distinct_orders(self):
        rec, g, rows = sample(False, False, False)
        full = g[mix.ORIGINAL]
        for k in ("ofs", "sss", "sfs"):
            row = rows["r14_r8_"+k]
            row.update({key: full[key] for key in mix.sw.READOUT})
            row.update(order=full["selected"], readout_arm="@R01/other")
        out = list(mix.derive(rec, g, rows))[0]
        self.assertEqual(out["action_source"], "R14")
        self.assertEqual(out["readout_source"], "R01")
        self.assertEqual(out["readout_arm"], "@R01/other")
        self.assertNotEqual(out["order"], full["order"])
        for k in ("ofs", "sss", "sfs"):
            rows["r14_r8_"+k].update(yes=5, score=6)
        with self.assertRaisesRegex(ValueError, "same input set"):
            list(mix.derive(rec, g, rows))

    def test_reject_drift_before_emitting(self):
        for field, bad in dict(id="another", role="calibration", arm="another", sha256="other",
                              maps_sha="other", signals={"PKB0131": 1000.}, action=mix.bi.LOW,
                              branch="L", steps=370, x=1, source_arm="a14_r8_h", order=[0]*192,
                              position_hash_full="other", visual_hash="other", score=99).items():
            rec, g, rows = sample(False, False, True)
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows["r14_r16_sss"][field] = bad
                next(mix.derive(rec, g, rows))
        rec, g, rows = sample(True, True, True)
        rows["r14_r8_ssf"]["order"].reverse()
        with self.assertRaisesRegex(ValueError, "same physical action"):
            next(mix.derive(rec, g, rows))

    def test_full_action_owner_mismatch(self):
        rec, g, rows = sample(True, True, True)
        g[mix.ORIGINAL]["readout_arm"] = "other"
        with self.assertRaisesRegex(ValueError, "same physical action"):
            next(mix.derive(rec, g, rows))

    def test_lineage(self):
        cfg = dict(name="G21", program="mixed_actions.py", kind="replay", pred=mix.PARENTS,
                   parents=mix.PARENTS, arms=mix.ARMS, outputs=mix.OUTPUTS, samples=["A","calibration"])
        samples = {"A":"a", "calibration":"b"}
        state = dict(config=cfg, parents=["r6","r14"], receipts=dict(G06="6",G14="14"), samples=samples)
        c6 = dict(name="G06", kind="replay", program="binary_gate.py", pred=["R01"], parents=["R01"])
        c14 = dict(name="G14", kind="replay", program="compact_cross.py", pred=["R01","G06"],
                   parents=["R01","G06","D01","D09","Q09","G09","R14"], arms=mix.G14_ARMS)
        f6 = dict(config=c6, samples=samples, parents=["r1"], receipts=dict(R01="1"))
        f14 = dict(config=c14, samples=dict(samples,support="s"), parents=["r1","r6"],
                   receipts=dict(R01="1",G06="6"))
        def info(tag):
            root = Path("r6" if tag == "G06" else "r14")
            return root, (f6 if tag == "G06" else f14), dict(receipt=state["receipts"][tag]), [
                str(root/"out/predictions.jsonl")]
        def summary(tag):
            return dict(images=1, arms=list(mix.bg.ARMS) if tag == "G06" else mix.G14_ARMS)
        with patch.multiple(mix.st, info=info, check_stop=lambda: None, manifest=lambda k: Path(k+".jsonl"),
                            sha=lambda p: samples[p.stem], path_for=lambda t, m: t, get=summary), \
             patch.object(mix.paired,"manifests",return_value={"test":{}}):
            self.assertEqual(len(mix.registry(state)[1]), 2)
            f14["receipts"]["G06"]="wrong"
            with self.assertRaisesRegex(ValueError, "different R01 or G06"):
                mix.registry(state)


if __name__ == "__main__":
    unittest.main()
