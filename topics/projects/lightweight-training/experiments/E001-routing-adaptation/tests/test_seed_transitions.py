"""Synthetic checks for A9d. Do not access a run, a real manifest, or a checkpoint."""
import contextlib
import gzip
import hashlib
import io
from itertools import permutations, product
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import seed_transitions as st
from lt.seed_transitions import fc, fr, sc, su


def synthetic():
    rows = [dict(group_id=i, view_id=f"v{i}", category=f"p{i//24}",
                 visibility=("visible","normal","visible","invisible")[i%4]) for i in range(576)]
    decisions = []
    for a,m,s in product(sc.NETS, sc.MODES, sc.SEEDS):
        if s == 42:
            step = 384 if m == "original" else sc.OLD[a]
        elif s == 17:
            step = 96
        else:
            step = 288 if m == "original" else 192
        decisions.append(dict(arch=a, mode=m, seed=s, step=step, selected=1))
    rng = np.random.default_rng(12)
    cells = sc.endpoints(decisions)
    data = {k:{f:rng.integers(0,2,size=len(rows)).astype(float) for f in ("singles","vis_alarm")}
            for k in sorted(set(cells.values()))}
    return rows, decisions, data


class NativeTests(unittest.TestCase):
    def test_audited_replay_preserves_native_error(self):
        # All menus have the correct argmax. An invalid type symbol still loses singles.
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            d = root/"synthetic"
            d.mkdir()
            choice = root/"choice.json"
            choice.write_text("{}")
            cfg = dict(label="test", fit_choice=str(choice), fit_choice_sha256=st.digest(choice),
                       panels=[su.PANEL], init_sha256="init", init="/fake/parent/weights",
                       source_hash="source", adapter="adapter")
            (d/"config.json").write_text(json.dumps(cfg))
            (d/"result.json").write_text(json.dumps(dict(weights="weights",checkpoint=384)))
            (root/"synthetic.json").write_text("{}")
            identity = dict(view_id="v",object_id="o",group_id="g",support_view_ids=["support"])
            row = dict(identity, questions={}, visibility="visible")
            with (d/"pred.jsonl").open("x") as out:
                for f in fr.SINGLES:
                    ids = ["No","Yes"] if f == "vis" else [fr.NONE,"target","other"]
                    letters = list("ABC"[:len(ids)])
                    logits = np.array([0.,2.,1.][:len(ids)])
                    row["questions"][f] = dict(question_id=f, prompt=f, target=1, answer="B",
                        letters=letters, option_ids=dict(zip(letters,ids,strict=True)))
                    symbol = "?" if f == "type" else "B"
                    pred = dict(identity, field=f, question_id=f, run_id=d.name, first_id=ord(symbol),
                        pred=symbol, option_order=ids, target=1, logits=logits.tolist(),
                        ce=np.logaddexp.reduce(logits-2), layout_id=0, length=88, index=0, adapter="adapter",
                        route="global", kq=64, kr=[16], kextra=0, panel=su.PANEL,
                        prompt_sha256=hashlib.sha256(f.encode()).hexdigest())
                    out.write(json.dumps(pred)+"\n")
            slots = [dict(idx=list(range(n)), meta=dict(name=f,k=n), feature_sha256="ab"*32)
                     for n,f in ((16,"pool"),(64,"global"))]
            layout = dict(panel=su.PANEL,index=0,id=0,view_id="v",route="global",slots=slots,
                          positions=["pos"]*3)
            with gzip.open(d/"layouts.jsonl.gz","wt") as out:
                out.write(json.dumps(layout)+"\n")
            evidence = {f:dict(sha256=st.digest(d/f)) for f in ("layouts.jsonl.gz","pred.jsonl")}
            (d/"evidence.json").write_text(json.dumps(evidence))
            src = dict(label="test",run=d.name,evidence=st.digest(d/"evidence.json"),step="384",
                       config=st.digest(d/"config.json"),weights="weights",source_hash="source",
                       checkpoint_sha256="init",parent="parent")
            with patch.object(st,"RUNS",root), patch.object(su,"RUNS",root), \
                 patch.object(st,"REGISTER",root), patch.object(fr,"receipt",return_value=(cfg,evidence)), \
                 patch.object(fr,"positions",return_value=("pos",88)), patch.object(fr,"tokenizer") as tok:
                tok.return_value.decode.side_effect = lambda ids,**kw: chr(ids[0])
                data,audit = st.load_run(src, [row], {}, choice)
                self.assertEqual(data["singles"].item(), 0)
                self.assertEqual(data["vis_alarm"].item(), 1)
                self.assertEqual(audit["layout_sha256"], st.digest(d/"layouts.jsonl.gz"))
                with self.assertRaisesRegex(ValueError, "source or parent"):
                    st.load_run(dict(src,parent="changed"), [row], {}, choice)

    def test_outside_menu_and_order(self):
        q = {f:dict(question_id=f, answer="A", letters=["B","A"],
                    option_ids={"A":"Yes","B":"No"}) for f in fr.SINGLES}
        rows = [dict(questions=q, group_id=i, view_id=i) for i in range(4)]
        answers = [dict(field=f, question_id=f, group_id=i, view_id=i, pred=letter)
                   for i,letters in enumerate(("AAA","ABA","BAA","?AA"))
                   for f,letter in zip(fr.SINGLES,letters,strict=True)]
        got = st.native(rows, answers)
        np.testing.assert_equal(got["singles"], [1,0,0,0])
        np.testing.assert_equal(got["vis_alarm"], [1,1,0,0])
        with self.assertRaisesRegex(ValueError, "alignment"):
            st.native(rows, answers[3:]+answers[:3])
        with self.assertRaisesRegex(ValueError, "alignment"):
            st.native(rows, [answers[1],answers[0],*answers[2:]])
        with self.assertRaisesRegex(ValueError, "coverage"):
            st.native(rows, answers[:-1])

    def test_second_pass_digest(self):
        def changed(path, files):
            files.append({"sha256":"different"})
            return []
        with patch.object(su, "load_run", return_value=(None,{"prediction_sha256":"abc"})), \
             patch.object(st, "read_jsonl", side_effect=changed), \
             self.assertRaisesRegex(ValueError, "prediction digest"):
            st.load_run({"run":"synthetic"}, [], {}, None)


class OverlapTests(unittest.TestCase):
    def test_exact_against_exhaustive_pair_permutations(self):
        # All four cells are present, including both ways of not changing.
        cells = [[(0,1),(1,0),(0,0)], [(1,1),(0,1),(1,0)], [(1,0),(1,1),(1,0)]]
        delta = np.array([[b-a for a,b in row] for row in cells])
        freq = np.zeros((4,4))
        for permuted in product(*(permutations(row) for row in cells)):
            for item in zip(*permuted, strict=True):
                freq[item.count((0,1)),item.count((1,0))] += 1
        np.testing.assert_allclose(st.shuffled(delta), freq/freq.sum(), atol=1e-14)
        with self.assertRaisesRegex(ValueError, "binary"):
            st.shuffled(delta[:2])

    def test_conflicts_and_margin_counts(self):
        d = np.array([[1,-1,0,0,1,-1],[1,-1,0,0,-1,1],[1,-1,0,0,0,0]])
        got,stats = st.recurrence(d, np.array(["a"]*6), np.ones((1,6))/6)
        self.assertEqual(got, dict(up0=3,up1=2,up2=0,up3=1,down0=3,down1=2,down2=0,down3=1,
                                   changed=4,conflict=2,repeat_up=1,repeat_down=1))
        self.assertEqual(sum(d.sum(axis=1)), 0)
        self.assertAlmostEqual(next(r for r in stats if r["event"] == "up3")["expected"], 1/9)
        mixed = np.array([[1,-1],[1,-1],[-1,1]])
        got,_ = st.recurrence(mixed, np.array(["a","a"]), np.ones((1,2))/2)
        self.assertEqual((got["up2"],got["down2"],got["conflict"]), (1,1,2))
        self.assertEqual((got["repeat_up"],got["repeat_down"]), (0,0))

    def test_keep_product_effect_and_resample_same_objects(self):
        # Within product "a" every object changes, "b" has one shared change.
        d = np.array([[1,1,1,0]]*3)
        w = np.array([[.5,.5,0,0], [0,0,.5,.5]])
        _,stats = st.recurrence(d, np.array(["a","a","b","b"]), w)
        triple = next(r for r in stats if r["event"] == "up3")
        self.assertEqual(triple["observed"], 3)
        self.assertAlmostEqual(triple["expected"], 2+2*(.5**3))
        self.assertAlmostEqual(triple["excess_rate"], .75/4)
        np.testing.assert_allclose([triple["lo"],triple["hi"]], fc.ci([0,.75/2]))
        self.assertNotAlmostEqual(triple["expected"], 4*(.75**3))


class AuditTests(unittest.TestCase):
    def test_duplicate_or_changed_comparisons(self):
        rows,decisions,data = synthetic()
        weights = fc.product_matrix([r["category"] for r in rows], draws=31)
        pairs,_,_ = st.analyze(rows, sc.endpoints(decisions), data, weights)
        _,ref = sc.paired(data, rows, decisions, weights, st.METRICS)
        self.assertEqual(st.reconcile(pairs, ref)["checked"], 64)
        with self.assertRaisesRegex(ValueError, "coverage"):
            st.reconcile(pairs, ref+[pairs[0]])
        for col,msg in (("up","count drift"), ("lo","rate drift"), ("delta","rate drift")):
            broken = [dict(r) for r in pairs]
            broken[0][col] += 1
            with self.assertRaisesRegex(ValueError, msg):
                st.reconcile(broken, ref)

    def test_synthetic_cli_and_frozen_choice(self):
        rows,decisions,data = synthetic()
        cells = sc.endpoints(decisions)
        weights = fc.product_matrix([r["category"] for r in rows])
        _,ref = sc.paired(data, rows, decisions, weights, st.METRICS)
        wanted = {k for (a,m,z,s),k in cells.items() if a in su.MAIN and z in st.POLICIES}
        receipt = dict(decisions=decisions, training_hash="synthetic")
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            scores = root/"scores"
            (scores/"select").mkdir(parents=True)
            (scores/"select"/sc.RECEIPT).write_text("synthetic")
            (scores/"recheck").mkdir()
            fc.save(scores/"recheck", "comparisons", ref)
            out = scores/"synthetic"
            argv = ["lt.seed_transitions","--a6",str(scores/"a6"),"--a6-recheck",str(scores/"a6r"),
                    "--select",str(scores/"select"),"--recheck",str(scores/"recheck"),
                    "--select-sha","s","--recheck-sha","r","--out",str(out)]
            stream = io.StringIO()
            def fake_load(key, panel, locks, choice):
                self.assertIs(panel, rows)
                self.assertEqual(choice.name, "choices.json" if key[-1] == 42 else sc.RECEIPT)
                return data[key], dict(label=str(key), run=str(key), max_error=0.)

            with patch.object(sc,"ROOT",root), patch.object(sys,"argv",argv), \
                 patch.object(su,"locked",return_value=(receipt,{})) as locked, \
                 patch.object(su,"sources",return_value={k:k for k in data}), \
                 patch.object(fr,"manifest",return_value=(rows,sc.fp.LOCK[su.PANEL])) as panel, \
                 patch.object(st,"load_run",side_effect=fake_load) as loaded, \
                 patch.object(sc,"choose",side_effect=AssertionError("reselection")), \
                 contextlib.redirect_stdout(stream):
                st.main()
                self.assertEqual(loaded.call_count, len(wanted))
                self.assertEqual({call.args[0] for call in loaded.call_args_list}, wanted)
                summary = json.loads((out/"summary.json").read_bytes())
                self.assertEqual(summary["matched"]["checked"], 64)
                self.assertLessEqual(summary["matched"]["max_error"], su.TOL)
                self.assertIn(st.digest(out/"summary.json"), stream.getvalue())
                for file,h in summary["outputs"].items():
                    self.assertEqual(st.digest(out/file), h)
                self.assertEqual(len(sc.table(out/"transitions.csv")), 16)
                self.assertEqual(len(sc.table(out/"overlap.csv")), 192)
                pairs = sc.table(out/"pairs.csv")
                self.assertEqual(len(pairs), 64)
                shared = [r for r in pairs if r["policy"] == "chosen" and r["seed"] == "17"]
                self.assertEqual(len(shared), 8)
                self.assertTrue(all(r["original_step"] == r["repeat_step"] == "96"
                                    and int(r["switches"]) == 0 for r in shared))
                with self.assertRaisesRegex(ValueError,"fresh CPU"):
                    st.main()
                locked.assert_called_once()
                locked.side_effect = ValueError("invalid receipt")
                argv[-1] = str(scores/"blocked")
                with self.assertRaisesRegex(ValueError,"invalid receipt"):
                    st.main()
                self.assertEqual(list((scores/"blocked").iterdir()), [])
                panel.assert_called_once_with(su.PANEL)


if __name__ == "__main__":
    unittest.main()
