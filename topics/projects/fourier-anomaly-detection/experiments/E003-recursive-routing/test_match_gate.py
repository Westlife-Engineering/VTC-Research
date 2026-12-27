"""Synthetic only. Closed-form expectations checked by enumeration of labeled group swaps."""
from __future__ import annotations

import copy
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import match_gate as m


SPEC = dict(gate="binary", high="A192", low="fg", ref="fg", branch_high=["B","U"])


def item(sid, group, cls, role="A", product="p"):
    return dict(id=str(sid), group_id=str(group), label=int(cls != "normal"), tiny=cls == "tiny",
                dataset="VisA", product=product, role=role, sha256="0"*64, image=f"/{sid}")


def synthetic():
    rows = [item(i, i//2, c) for i,c in enumerate(
        ["tiny","normal","tiny","normal","tiny","tiny","other","other"])]
    rows += [item(k, k, "normal", "calibration") for k in range(10,30)]
    arms = {"R01":[], "gate":[]}
    for j, r in enumerate(rows):
        high = j % 3 == 1
        pair = []
        for a, shift, score in (("A192", 1, j%5-1), ("fg", 0, j%4-2)):
            order = list(range(shift, shift+192))
            row = dict(id=r["id"], role=r["role"], sha256=r["sha256"], arm=a, branch="single",
                       action=a, order=order, selected=order, n=576, grid=[24,24], text_rows=37, k=192,
                       hit=shift if r["label"] else None, defect=1 if r["label"] else None,
                       score=score, yes=score-10, no=-10, **{k:"a"*64 for k in m.HASHES})
            row["position_hash"] = str(shift)*64
            pair.append(row)
        arms["R01"].extend(pair)
        gate = dict(pair[0 if high else 1], arm="binary")
        del gate["branch"]
        gate["meta"] = dict(branch="U" if high else "L")
        arms["gate"].append(gate)
    return {r["id"]: r for r in rows}, arms


def load(ids, arms, folder):
    paths = {}
    for name, rows in arms.items():
        path = folder/f"{name}.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        paths[name] = [path]
    return m.load_values(ids, paths, [SPEC])


def exact_swaps(rows, profile=False):
    """Cartesian enumeration on a tiny fixture, independent of the vectorized donor code."""
    groups = sorted({r["group_id"] for r in rows})
    blocks = [[j for j,r in enumerate(rows) if r["group_id"] == g] for g in groups]
    for which in itertools.permutations(blocks):
        for order in itertools.product(*(itertools.permutations(g) for g in which)):
            pairs = [(a,b) for x,y in zip(blocks, order) for a,b in zip(x,y)]
            if profile and any(m.p.label(rows[i]) != m.p.label(rows[j]) for i,j in pairs):
                continue
            yield [j for i,j in sorted(pairs)]


class MatchTests(unittest.TestCase):
    def test_group_assignment_and_label_blindness(self):
        rows = [item(k, k//2, "tiny") for k in range(6)] + [item(6,6,"normal")]
        get = lambda r: m.donors(m.pools(r), np.random.default_rng(42), 2000)
        a = get(rows)
        b = get([{"group_id":r["group_id"]} for r in rows])
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(set(map(tuple,a))), 6*2**3)
        for row in a:
            self.assertEqual(sorted(row), list(range(7)))
            self.assertEqual(row[-1], 6)
            for j in range(0,6,2):
                self.assertEqual(row[j]//2, row[j+1]//2)

    def test_expected_swaps_and_mixed_profiles(self):
        rows = list(synthetic()[0].values())[:8]
        mask = m.indicators(rows)
        h = np.array([1,0,0,1,1,1,0,0], bool)
        hi = np.array([6,2,0,0,3,0,1,1])
        lo = np.array([1,3,1,3,0,1,0,0])
        ref = np.arange(8)
        w = np.array([[1]*8, [2,2,1,1,0,0,1,1]], float)
        cuts = np.array([0,1])
        fixed = m.fixed(w, mask, m.cells(rows, m.pools(rows)), h, hi, lo, ref, cuts)
        for b, draw in enumerate(w):
            ix = np.repeat(np.arange(len(rows)).reshape(-1,2), draw[::2].astype(int), axis=0).ravel()
            expanded = [dict(rows[j],group_id=str(i//2)) for i,j in enumerate(ix)]
            for key in ("blind", "profile"):
                expected = []
                for donor in exact_swaps(expanded, key=="profile"):
                    calls = np.where(h[ix][donor], hi[ix], lo[ix]) > cuts[b]
                    expected.append(calls @ mask[ix])
                np.testing.assert_allclose(fixed[key][b], np.mean(expected, axis=0))
            # Label-only marginal averages allow matching members across different profiles.
            label_expected = []
            for j in ix:
                peers = [i for i in ix if m.p.label(rows[i]) == m.p.label(rows[j])]
                label_expected.append(np.mean([hi[j] > cuts[b] if h[i] else lo[j] > cuts[b] for i in peers]))
            np.testing.assert_allclose(fixed["label"][b], label_expected @ mask[ix])
        self.assertFalse(np.array_equal(fixed["label"], fixed["profile"]))
        m.diff_table(fixed)

    def test_permutation_recalibration_and_ties(self):
        rows = list(synthetic()[0].values())[:8]
        mask = m.indicators(rows)
        high = np.arange(8)
        low = high[::-1]
        h = high%2 == 0
        high_c = np.r_[np.zeros(17), 5, 7, 8]
        low_c = np.r_[np.ones(18), 2, 2]
        hc = np.arange(20)%2 == 1
        pa = np.array([np.arange(8),np.arange(8)[::-1],np.arange(8)])
        pc = np.array([np.arange(20),np.arange(20)[::-1],np.arange(20)[::-1]])
        got, detail = m.permuted(mask,h,high,low,pa,hc,high_c,low_c,pc)
        self.assertGreater(detail["permutation_cut_distinct"],1)
        for i in range(3):
            threshold = sorted(high_c[j] if hc[u] else low_c[j] for j,u in enumerate(pc[i]))[18]
            calls = [int((high[j] if h[u] else low[j]) > threshold) for j,u in enumerate(pa[i])]
            np.testing.assert_array_equal(got["shuffled"][i], calls @ mask)
        np.testing.assert_array_equal(got["observed"],got["shuffled"][0])

    def test_full_study_and_naive_bootstrap(self):
        ids, arms = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data, audit = load(ids, arms, folder)
            self.assertEqual(audit["checks"], len(ids))
            output = m.analyze(ids, data, [SPEC])
            summary, strata, draws = output
            self.assertEqual(len(draws),2000)
            self.assertTrue(any(x["single_group"] and not x["constant"] for x in strata))
            m.save(folder/"out", *output, audit)
            self.assertEqual(json.loads((folder/"out"/"summary.json").read_text()),summary)
            self.assertEqual(m.analyze(ids, data, [SPEC]),output)
            # Explicit replicate lists, recalculated thresholds and literal strict comparisons.
            e, c = map(np.random.default_rng,np.random.SeedSequence(42).spawn(2))
            rows = sorted([r for r in ids.values() if r["role"] == "A"], key=lambda r:r["id"])
            cal = sorted([r for r in ids.values() if r["role"] == "calibration"], key=lambda r:r["id"])
            w = m.p.weights(rows,e)[0][:2001]
            wc = m.p.weights(cal,c)[0][:2001]
            scores = [data["fg"][r["id"]].score for r in cal]
            observed = []
            for a,b in zip(w,wc):
                cs = sorted(np.repeat(scores,b))
                t = cs[len(cs)-len(cs)//20-1]
                tiny = [rows[j]["id"] for j in np.repeat(range(len(rows)),a) if rows[j]["tiny"]]
                count = lambda k: sum(data[k][i].score > t for i in tiny)
                observed.append(100*(count("binary")-count("fg"))/len(tiny))
            self.assertEqual(summary["rows"][0]["fixed"]["actual_minus_ref"], m.p.interval(np.array(observed)))
            self.assertAlmostEqual(summary["rows"][0]["permuted_minus_actual"]["mean"],
                                   np.mean([x["tiny_recall"] for x in draws]))

    def test_missing_endpoint_and_no_assignment_variation(self):
        ids, arms = synthetic()
        for r in ids.values():
            r["tiny"] = False
        arms["gate"] = [dict(r,arm="binary",branch="L") for r in arms["R01"] if r["arm"]=="fg"]
        with tempfile.TemporaryDirectory() as tmp:
            data, _ = load(ids,arms,Path(tmp))
            summary, strata, draws = m.analyze(ids,data,[SPEC])
            self.assertTrue(all(s["constant"] for s in strata))
            self.assertEqual(summary["rows"][0]["permuted_minus_actual"]["valid"], 0)
            self.assertIsNone(summary["rows"][0]["fixed"]["matching"]["point"])
            self.assertTrue(all(d["tiny_recall"] is None and d["recall"] == d["fpr"] == 0 for d in draws))
            self.assertEqual(summary["rows"][1]["fixed"]["within_profile"]["hi"],0)

    def test_sources_and_readout_checks(self):
        ids, arms = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            for change in (dict(branch="B"), dict(order=list(range(192))[::-1]), dict(id="unknown"),
                           dict(position_hash="1"*64), dict(visual_hash="1"*64),dict(yes=-11,no=-9),
                           dict(hit=1), dict(role="calibration"),dict(meta={"branch":"B"})):
                case = copy.deepcopy(arms)
                case["gate"][0].update(change)
                with self.assertRaises(ValueError):
                    load(ids, case, Path(tmp))
            for bad in (dict(arms,gate=arms["gate"][:-1]),dict(arms,gate=arms["gate"]*2),
                        dict(arms,foreign=arms["R01"],R01=[])):
                with self.assertRaises(ValueError):
                    load(ids,bad,Path(tmp))

    @unittest.skipUnless(os.environ.get("MATCH_STRESS") == "1", "optional full synthetic benchmark")
    def test_synthetic_scale(self):
        rng = np.random.default_rng(13)
        comparisons = [dict(SPEC,gate=f"h{k}",ref="fg" if k%2 else "A192") for k in range(8)]
        data = {a:{} for a in m.design(comparisons)}
        ids = {}
        for role,n in (("A",2381),("calibration",9840)):
            for j in range(n):
                g, prod = divmod(j,27)
                cls = "normal" if role!="A" else ("normal","tiny","other")[g%3]
                if prod == 0 and cls == "tiny":
                    cls = "other"
                # Preserve one repeated group per section.
                gid = 0 if g == 1 and prod == 1 else g
                sid = role+str(j)
                row = item(sid, f"{role}-{prod}-{gid}",cls,role,str(prod))
                row["dataset"] = "VisA" if prod < 12 else "MVTec"
                ids[sid] = row
                for arm in ("A192","fg"):
                    data[arm][sid] = m.Value(float(rng.integers(40)), "single", arm, (), ())
                for c in comparisons:
                    high = rng.random() < 0.5
                    src = "A192" if high else "fg"
                    data[c["gate"]][sid] = m.Value(data[src][sid].score, "U" if high else "L",src,(),())
        summary, strata, perms = m.analyze(ids,data,comparisons)
        self.assertEqual(len(summary["rows"]), 48)
        self.assertEqual(len(summary["products"]), 27*8*3)
        self.assertEqual(len(perms), 32000)
        self.assertTrue(all(x["permuted_minus_actual"]["valid"] == 2000 for x in summary["rows"]))
        for x in summary["rows"]:
            pieces = [s for s in summary["products"] if all(
                s[k] == x[k] for k in ("dataset","gate","endpoint"))]
            self.assertEqual(sum(s["actual_alarms"] for s in pieces),x["actual_alarms"])
            self.assertEqual(sum(s["images"] for s in pieces),x["images"])
            mean = sum(s["images"]*(s["permuted_minus_actual"]["mean"] or 0) for s in pieces)/x["images"]
            self.assertAlmostEqual(mean,x["permuted_minus_actual"]["mean"])


if __name__ == "__main__":
    unittest.main()
