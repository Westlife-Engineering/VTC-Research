"""O5 CPU tests with a complete synthetic X-shaped cohort. No model or run data."""
import csv
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_history_stats as st


def fixture(root):
    pairs, items, refs, cases = [], [], [], []
    for j in range(18):
        name = f"p{j:02d}"
        for c, s in product(range(5), st.SUPPORTS):
            refs.append(dict(view_id=f"{name}/{s}/{c}", object_id=f"{name}/{s}", label=s,
                             product=name, camera=f"C{c+1}", visibility="normal"))
        for b, c, i in product((1, 2), range(5), range(2)):
            pid = f"{name}-{b}-{c}-{i}"
            common = dict(pair_id=pid, product=name, camera=f"C{c+1}", batch=f"expand_{b}")
            pair = dict(common, support={s: f"{name}/{s}/{c}" for s in st.SUPPORTS})
            for role in st.ROLES:
                view = f"{pid}/{role}"
                pair[role] = dict(view_id=view, group_id=view, area_bin="tiny" if role == "visible" else "normal")
                items.append(dict(common, view_id=view, group_id=view, role=role, defect_code="QS"))
                for model, s, mode, a in product(st.MODELS, st.SUPPORTS, st.MODES, st.ARMS):
                    camera = c if mode == "same" else (c+(1 if b == 1 else -1)) % 5
                    # AD passes both removal tests but reversing order leaves A intact.
                    # Qwen keeps A after self-fill on R2 and loses A under reversal.
                    factor = dict(a=1, b=0, s=1 if (model, s) == ("qwen", "R2") else .5,
                                  r=int(model == "ad"))[a]
                    gain = (1+j % 3)*factor*int(mode == "same")
                    base = 100*(b-1)+j-8+(2*c+i)/8
                    margin = base+(.25 if role == "visible" else -.75)*gain
                    special = mode == "same" and b == 1 and c == 0
                    invalid = int(special and ((role == "visible" and j == 17 and a == "ab"[i]) or
                                               (role == "normal" and j == 0 and a == "b" and not i)))
                    tie = int(special and j == 16 and role == "visible" and i == 0 and a == "a")
                    pred = "" if invalid else ("Yes" if margin > 0 else "No")
                    truth = "Yes" if role == "visible" else "No"
                    library = "No" if tie else pred
                    tokens = {"": 42, "Yes": st.YES, "No": st.NO}
                    cases.append(dict(common, bin="tiny", code="QS", model=model, support=s, camera_mode=mode,
                        arm=a, role=role, view_id=view, question_id=view+"::binary", ref_id=f"{name}/{s}/{camera}",
                        pred=pred, truth=truth, correct=int(pred == truth), strict="" if tie else pred, period=pred,
                        library=library, first_token=tokens[pred], library_token=tokens[library],
                        m=margin, yes=int(margin > 0 and not invalid), invalid=invalid, tie=tie, changed_tie=tie))
            pairs.append(pair)
    folder, src = root/"dataset/data", root/"summary/history"
    folder.mkdir(parents=True)
    src.mkdir(parents=True)
    lock = ""
    for name, rows in (("pairs", pairs), ("items", items), ("supports", refs)):
        path = folder/(name+".jsonl")
        path.write_text("".join(json.dumps(z)+"\n" for z in rows))
        lock += f"{st.digest(path)}  {path.name}\n"
    path = folder/"MANIFEST.sha256"
    path.write_text(lock)
    target = src/"cases.csv"
    st.table(target, cases[::-1])
    audit = dict(stage="history01b", root=str(root), manifest=st.digest(path), n=360,
                 sha={"cases.csv": st.digest(target)})
    (src/"audit.json").write_text(json.dumps(audit))
    return audit, cases[0], pairs[0]


def lookup(rows, **fields):
    row, = [z for z in rows if all(z[k] == v for k, v in fields.items())]
    return row


class HistoryStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.out = cls.root/"summary/history-stats"
        cls.audit, cls.first, cls.pair = fixture(cls.root)
        cls.draws = st.DRAWS
        with patch.object(st, "X_MANIFEST", cls.audit["manifest"]):
            st.run(cls.root, cls.out)
        cls.meta = json.loads((cls.out/"audit.json").read_bytes())
        cls.tabs = {}
        for name in cls.meta["sha"]:
            with (cls.out/name).open(newline="") as f:
                cls.tabs[Path(name).stem] = list(csv.DictReader(f))

    def cell(self, c="a", k="D", term="A", m="ad", s="R1"):
        return lookup(self.tabs["main"], model=m, support=s, contrast=c, term=term, metric=k)

    def test_provenance_and_decisions(self):
        self.assertEqual((self.meta["n"], self.meta["answers"], self.meta["seed"]), (360, 23040, 42))
        self.assertEqual(len(self.tabs["pairs"]), 11520)
        for path, h in self.meta["inputs"].items():
            self.assertEqual(st.digest(path), h)
        for name, h in self.meta["sha"].items():
            self.assertEqual(st.digest(self.out/name), h)
        self.assertEqual(self.meta["modules"]["inc_history_stats"], st.digest(st.__file__))
        self.assertEqual([(z["history"], z["reverse"]) for z in self.meta["decision"]], [(1, 0), (0, 1)])
        self.assertEqual(float(self.cell("a-s", m="qwen", s="R2")["value"]), 0)
        with self.assertRaisesRegex(ValueError, "fresh"):
            st.run(self.root, self.out)

    def test_paired_contrasts_and_intervals(self):
        for c, k, expected in (("a", "D", 2), ("b", "D", 0), ("a-b", "mV", .5), ("a-b", "mN", -1.5),
                               ("a-s", "C", -.25), ("a-r", "D", 0), ("a", "rank", 1),
                               ("a-b", "rank_half", .5), ("a-s", "N_contrib_minus_V", .5)):
            self.assertEqual(float(self.cell(c, k)["value"]), expected)
        weights = st.bootstrap(18, self.draws, 42)[1:]
        estimate = weights @ (1+np.arange(18) % 3)/18
        z = self.cell("a-b")
        np.testing.assert_allclose([float(z[k]) for k in ("lo", "hi")], np.quantile(estimate, [.025, .975]))
        cross = [r for r in self.tabs["main"] if r["model"] == "ad-qwen"]
        self.assertFalse(set(st.MARGINS) & {r["metric"] for r in cross})
        self.assertEqual(float(self.cell("a-r", "rank", m="ad-qwen")["value"]), -1)
        # The two batches differ by 100, so half-tie pooled within-product AUROC is .5 on b.
        self.assertEqual(float(self.cell("b", "within_auc", "same")["value"]), .5)
        z = lookup(self.tabs["products"], product="p02", model="ad", support="R1", term="A", contrast="a-b")
        self.assertEqual((z["n"], float(z["D"])), ("20", 3))
        z = lookup(self.tabs["direction"], model="ad", support="R1", term="A", contrast="a-b")
        self.assertEqual((float(z["N_contribution"]), z["mN_down"], z["mV_up"]), (1.5, "360", "360"))
        for extreme, value in (("max", 3), ("min", 1)):
            ex = lookup(self.tabs["examples"], model="ad", support="R1", term="A", contrast="a-b", extreme=extreme)
            self.assertEqual(float(ex["D"]), value)

    def test_answers_and_transitions(self):
        z = lookup(self.tabs["answers"], model="ad", support="R1", camera_mode="same", arm="a", batch="all")
        self.assertEqual([int(z[k]) for k in ("V_invalid", "V_tie", "V_changed_tie", "rank", "n")], [1, 1, 1, 360, 360])
        self.assertEqual((z["V_strict_invalid"], z["V_period_invalid"], z["V_library_invalid"]), ("2", "1", "1"))
        self.assertEqual(int(z["V_library_yes"]), int(z["V_yes"])-1)
        key = dict(model="ad", support="R1", product="all", before="b.same", after="a.same")
        v = lookup(self.tabs["changes"], metric="V", **key)
        n = lookup(self.tabs["changes"], metric="N", **key)
        self.assertEqual((v["n12"], v["n21"], v["lost"], n["n20"]), ("1", "1", "1", "1"))
        self.assertEqual((int(v["net"]), int(n["net"])), (5, 11))
        for r in (v, n):
            self.assertEqual(sum(int(r[f"n{i}{j}"]) for i, j in product(range(3), repeat=2)), 360)
        self.assertEqual(int(lookup(self.tabs["changes"], metric="rank", **key)["n21"]), 360)
        self.assertEqual(int(lookup(self.tabs["changes"], metric="V_strict", **key)["n12"]), 2)

    def test_refitted_thresholds_by_explicit_replication(self):
        # Recreate the bootstrap from replicated pairs, without the weighted cutoff implementation.
        def rows(arm, mode):
            return [r for r in self.tabs["pairs"] if (r["model"], r["support"], r["arm"], r["camera_mode"]) ==
                    ("ad", "R1", arm, mode)]

        target, control = rows("b", "shift"), rows("a", "same")
        groups = np.array([int(r["product"][1:]) for r in target])
        batches = np.array([r["batch"] for r in target])
        for policy, donor in (("batch", target), ("control", control)):
            scores = np.array([float(z["mN"]) for z in donor])
            query = np.array([float(z["mV"]) for z in target])
            draws = []
            for d, w in enumerate(st.bootstrap(18, self.draws, st.SEED)):
                idx = np.repeat(np.arange(360), w[groups])
                t = {}
                for b, j in set(zip(batches[idx], groups[idx])):
                    train = idx[(batches[idx] == b) & (groups[idx] != j)]
                    t[b, j] = np.sort(scores[train])[::-1][len(train)//10]
                cuts = np.array([t[batches[i], groups[i]] for i in idx])
                if d == 0:
                    np.testing.assert_equal(cuts, [float(z[policy+"_t10"]) for z in target])
                    np.testing.assert_equal(query > cuts, [int(z[policy+"_hit10"]) for z in target])
                draws.append((query[idx] > cuts).mean())
            cell = self.cell("b", policy+"_hit10", "shift")
            np.testing.assert_allclose([float(cell[k]) for k in ("value", "lo", "hi")],
                                       [draws[0], *np.quantile(draws[1:], [.025, .975])])
        self.assertNotEqual(self.cell("b", "batch_hit10", "shift")["value"],
                            self.cell("b", "control_hit10", "shift")["value"])

    def test_same_camera_and_interval_requirements(self):
        cells = [dict(z, value=1., lo=.1) for z in self.tabs["main"] if z["metric"] == "D"]
        for c, term, field, expected in (("a", "A", "lo", (0, 1)), ("a-b", "A", "lo", (0, 1)),
                                         ("a-s", "same", "value", (0, 1)), ("a-r", "same", "value", (1, 0)),
                                         ("a-r", "A", "lo", (1, 0))):
            row = lookup(cells, model="ad", support="R2", contrast=c, term=term)
            with patch.dict(row, {field: 0}):
                a, q = st.decisions(cells)
                self.assertEqual((a["history"], a["reverse"]), expected)
                self.assertEqual((q["history"], q["reverse"]), (1, 1))

    def test_reject_wrong_inputs(self):
        src = self.root/"summary/history"
        path = src/"audit.json"
        for edit in (dict(root="/other"), dict(stage="history02"), dict(n=359), dict(manifest="unknown"),
                     dict(sha={"cases.csv": "stale"})):
            with self.subTest(edit=edit), patch.object(st, "X_MANIFEST", self.audit["manifest"]):
                try:
                    path.write_text(json.dumps(dict(self.audit, **edit)))
                    with self.assertRaisesRegex(ValueError, "source audit"):
                        st.load(self.root, {})
                finally:
                    path.write_text(json.dumps(self.audit))

    def test_reject_bad_cases(self):
        z = self.first
        pid = z["pair_id"]
        pairs = {pid: dict(self.pair, bin="tiny", code="QS")}
        donors = {pid: {"a": z["ref_id"]}}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            st.index([z], pairs, donors)
        with self.assertRaisesRegex(ValueError, "case key"):
            st.index([z, z], pairs, donors)
        for edit in (dict(model="other"), dict(arm="x"), dict(role="N"), dict(pair_id="unknown"),
                     dict(batch="expand_2"), dict(question_id="wrong"), dict(view_id="wrong"),
                     dict(ref_id="wrong"), dict(m=np.inf), dict(m=np.nan), dict(yes=1, invalid=1),
                     dict(invalid=1, tie=1), dict(changed_tie=1), dict(tie=3)):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "case key|identity|answer|flag"):
                st.index([dict(z, **edit)], pairs, donors)

    def test_optional_fields_and_bad_parsing(self):
        self.assertEqual(st.readings({"role": "normal"}, 0, 1, 0), ())
        for edit in (dict(pred="Yes"), dict(correct=1), dict(truth="No"), dict(strict="Yes"),
                     dict(library="Yes"), dict(period="other"), dict(first_token=999), dict(library_token=999)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                st.readings(dict(self.first, **edit), 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
