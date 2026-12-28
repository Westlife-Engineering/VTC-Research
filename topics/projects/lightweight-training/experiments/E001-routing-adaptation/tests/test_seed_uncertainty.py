"""A9b. Synthetic menus and blocks only, with no real predictions or checkpoints."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import seed_uncertainty as su

sc = su.sc


def panel():
    rows = []
    for j in range(12):
        state = ("normal", "visible", "visible", "invisible")[j%4]
        questions = {}
        for f,ids in (("vis", ["Yes","No"]), ("type", ["AK",su.NONE,"BX","CH"]),
                      ("loc", [su.NONE,"upper-left","upper-right","lower-right"])):
            t = (0 if f != "loc" else 1) if state == "visible" else ids.index(
                "No" if f == "vis" else su.NONE)
            letters = list("ABCD"[:len(ids)])
            questions[f] = dict(question_id=f+str(j), target=t, letters=letters,
                                option_ids=dict(zip(letters,ids)))
        rows.append(dict(category=j//4, visibility=state, questions=questions))
    return rows


def raw(rows, gate=.7, cond=.4, split=.3):
    answers, losses = [], []
    for i,r in enumerate(rows):
        g = float(np.broadcast_to(gate, len(rows))[i])
        c = float(np.broadcast_to(cond, len(rows))[i])
        l,h = g*(1-c)*split, g*(1-c)*(1-split)
        row = []
        for f,p in (("vis",[g,1-g]), ("type",[g*c,1-g,l,h]), ("loc",[1-g,g*c,l,h])):
            q = r["questions"][f]
            y = q["target"]
            answers.append(dict(field=f, question_id=q["question_id"], target=y,
                                option_order=list(q["option_ids"].values()),
                                logits=(np.log(p)+17*(i%12)).tolist()))
            row.append(-np.log(p[y]))
        losses.append(row)
    x = np.array(losses)
    return answers,dict(vis_ce=x[:,0],type_ce=x[:,1],loc_ce=x[:,2],ce=x.mean(axis=1))


def dist(rows, *args):
    return su.distribution(rows, *raw(rows,*args))[0]


def grid(rows):
    choices = []
    for s in sc.SEEDS:
        for a in sc.NETS:
            for m in sc.MODES:
                win = 384 if m == "original" else sc.OLD[a]
                choices.append(dict(arch=a, mode=m, seed=s, step=win if s==42 else (96 if s==17
                                    else (192 if m=="original" else 384)), selected=1))
    rng = np.random.default_rng(573)
    data = {}
    for key in sorted(set(sc.endpoints(choices).values())):
        g,c = rng.uniform(.05,.95,(2,len(rows)))
        data[key] = dist(rows,g,c)
    return choices,data


class SeedUncertainty(unittest.TestCase):
    def test_run_and_layout_alignment(self):
        rows = panel()
        preds,ce = raw(rows)
        for i,row in enumerate(rows):
            row["view_id"] = "v"+str(i)
        with tempfile.TemporaryDirectory() as tmp, patch.object(su, "RUNS", Path(tmp)):
            d = Path(tmp)/"fake"
            d.mkdir()
            choice = d/"choice.json"
            su.new(choice,{})
            config = dict(fit_choice=str(choice), fit_choice_sha256=su.digest(choice), label="fake",
                          panels=[su.PANEL], init_sha256="init")
            su.new(d/"config.json",config)
            su.new(d/"result.json",dict(checkpoint=384,weights="weights"))
            (d/"pred.jsonl").write_text("".join(json.dumps(p)+"\n" for p in preds))
            evidence = {"pred.jsonl":dict(sha256=su.digest(d/"pred.jsonl"))}
            su.new(d/"evidence.json",evidence)
            src = dict(label="fake",run=d.name,evidence=su.digest(d/"evidence.json"),
                       config=su.digest(d/"config.json"),checkpoint_sha256="init",step="384",
                       weights="weights")
            layouts = [{"slot":i} for i in range(len(rows))]
            with gzip.open(d/"layouts.jsonl.gz","wt") as stream:
                for layout in layouts:
                    print(json.dumps(layout),file=stream)
            def triple(d,c,row,panel,i,j,layout,answers):
                return {k:x[i] for k,x in ce.items()}
            with patch.object(su.fr,"receipt",return_value=(config,evidence)), \
                 patch.object(su.fr,"triplet",side_effect=triple):
                locks = {}
                _,audit = su.load_run(src,rows,locks,choice)
                self.assertEqual(audit["predictions"],36)
                locks["v0"] = "wrong layout"
                with self.assertRaisesRegex(ValueError,"drift"):
                    su.load_run(src,rows,locks,choice)
                (d/"pred.jsonl").write_text(json.dumps(preds[0])+"\n")
                with self.assertRaisesRegex(ValueError,"prediction evidence"):
                    su.load_run(src,rows,{},choice)

    def test_menu_alignment_and_ce_guard(self):
        rows = panel()
        answers,ce = raw(rows)
        _,err = su.distribution(rows, answers, ce)
        self.assertLess(err, 1e-12)
        for key,value in (("question_id","other"),("field","type"),("target",1),
                          ("option_order",["No","Yes"])):
            wrong = deepcopy(answers)
            wrong[3][key] = value
            with self.assertRaisesRegex(ValueError, "misaligned"):
                su.distribution(rows,wrong,ce)
        ce["loc_ce"][5] += .01
        with self.assertRaisesRegex(ValueError, "identity"):
            su.distribution(rows,answers,ce)

    def test_negative_specific_remainder_and_conditional_jensen(self):
        rows = panel()
        g,c = np.array([.9,.05,.05]),np.array([.1,.95,.95])
        result = su.mixture(rows, [dist(rows,a,b) for a,b in zip(g,c)])
        states = np.array([r["visibility"] for r in rows])
        w = su.fc.product_matrix([r["category"] for r in rows],draws=25)
        v = {(r["subset"],r["metric"]):r for r in su.summarize(result,states,w)}
        ce = v["visible","ce"]
        self.assertAlmostEqual(ce["mean"], -np.mean(np.log(g)+2*np.log(c)/3))
        self.assertAlmostEqual(ce["mixture"], -(np.log(g.mean())+2*np.log((g*c).mean()))/3)
        self.assertAlmostEqual(ce["gap"], v["visible","binary"]["gap"]+v["visible","specific"]["gap"])
        self.assertGreater(ce["gap"], 0)
        self.assertGreater(ce["js"], 0)
        full = v["visible","conditional_per_question"]
        equal = v["visible","conditional_equal"]
        self.assertAlmostEqual(full["mixture"], -np.log((g*c).sum()/g.sum()))
        self.assertAlmostEqual(equal["mixture"], -np.log(c.mean()))
        self.assertIsNone(full["gap_minus_mixture"])
        self.assertLess(full["gap"], 0)
        self.assertGreater(equal["gap"], 0)
        for state in ("normal","invisible"):
            self.assertEqual(v[state,"specific"]["mean"], 0)
            self.assertAlmostEqual(v[state,"ce"]["mixture"], -np.log(1-g.mean()))
            self.assertNotIn((state,"conditional_equal"),v)

    def test_disagreement_off_truth_and_identical_seeds(self):
        rows = panel()
        x = dist(rows)
        for seeds,changed in (([x,x,x], False),([x,x,dist(rows,.7,.4,.9)], True)):
            values = su.mixture(rows, seeds)
            np.testing.assert_allclose(values[:,:-1].reshape(12,-1,6)[:,:,-1],0,atol=1e-12)
            if changed:
                self.assertTrue(np.all(values[:,-1] > 0))
            else:
                np.testing.assert_allclose(values[:,-1],0,atol=1e-12)
        with self.assertRaisesRegex(ValueError, "count"):
            su.mixture(rows,[x,x])

    def test_interaction_and_paired_draws_match_a9(self):
        rows = panel()
        decisions,data = grid(rows)
        w = su.fc.product_matrix([r["category"] for r in rows],draws=125)
        points,effects = su.analyze(rows,w,decisions,data)
        self.assertEqual(len(points),15*34)
        self.assertEqual(len(effects),19*34)
        _,refs = sc.paired({k:dict(ce=x[:,7]) for k,(x,_) in data.items()},
                           rows,decisions,w,metrics=[("ce","all")])
        self.assertEqual(su.reconcile(effects,refs)["checked"],68)
        block = {(r["contrast"],r["policy"]):r for r in effects if r["arch"]=="interaction"
                 and r["metric"]=="conditional_per_question"}
        for col in su.COLUMNS:
            fixed = block["original_minus_repeat","384"][col]
            old = block["original_minus_repeat","old"][col]
            self.assertAlmostEqual(block["384_minus_old","original_minus_repeat"][col], fixed-old)
        chosen = block["original_minus_repeat","chosen"]
        # Direct calculation on visible items. A new seed selects shared step 96 on both paths.
        self.assertEqual(chosen["seed17"], 0.)
        mask = np.asarray([r["visibility"]=="visible" for r in rows])
        cells = sc.endpoints(decisions)
        def delta(a,s):
            orig,rep = [data[cells[a,m,"chosen",s]][0][mask,6] for m in sc.MODES]
            return 1.5*(orig-rep)
        diff = np.mean([delta("t320",s)-delta("m512",s) for s in sc.SEEDS],axis=0)
        draws = w[:,mask]@diff/w[:,mask].sum(axis=1)
        np.testing.assert_allclose([chosen["mean_lo"],chosen["mean_hi"]],su.fc.ci(draws))
        self.assertEqual(chosen["n"],6)
        # The uncertainty of a difference uses matched draws, not differences of quantiles.
        r, = [r for r in effects if r["arch"]=="m512" and r["policy"]=="384"
              and r["subset"]=="all" and r["metric"]=="ce"]
        def balance(m):
            p = np.stack([data["m512",m,384,s][0] for s in sc.SEEDS])
            truth = 3*np.stack([p[:,:,0], p[:,:,1]+p[:,:,3], p[:,:,2]+p[:,:,4]],axis=2)
            mixed = -np.log(np.exp(-truth).mean(axis=0)).mean(axis=1)
            return p[:,:,7].mean(axis=0)-2*mixed
        q = balance("original")-balance("repeat")
        self.assertAlmostEqual(r["gap_minus_mixture"],q.mean())
        np.testing.assert_allclose([r["gap_minus_mixture_lo"],r["gap_minus_mixture_hi"]],
                                   su.fc.ci(w@q))
        effects[su.METRICS.index("ce")]["mean"] += .01
        with self.assertRaisesRegex(ValueError,"A9 CE drift"):
            su.reconcile(effects,refs)

    def test_summary_and_table_locks(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sc,"ROOT",Path(tmp)):
            dirs = {k:Path(tmp)/"scores"/k for k in ("a6","a6_recheck","select","recheck")}
            for d in dirs.values():
                d.mkdir(parents=True)
            a6,old,select,result = dirs.values()
            for d in (a6,old,select):
                su.new(d/"summary.json",{"tag":d.name})
            choice = select/sc.RECEIPT
            chosen = dict(a6=str(a6),a6_choices=su.fn.CHOICE,training_hash="test")
            su.new(choice,chosen)
            outputs = {}
            for k in ("sources","metrics","comparisons","transfer","endpoints","strata"):
                p = result/(k+".csv")
                p.write_text(k)
                outputs[p.name] = su.digest(p)
            old_hash = su.digest(old/"summary.json")
            report = dict(a6=su.fn.CHOICE,a6_recheck=old_hash,choice=su.digest(choice),
                          training="test",modules=sc.modules(),version=sc.sp.VERSION,stage="recheck",
                          seed=su.fc.SEED,draws=su.fc.DRAWS,outputs=outputs)
            su.new(result/"summary.json",report)
            args = SimpleNamespace(**dirs,select_sha=su.digest(select/"summary.json"),
                                   recheck_sha=su.digest(result/"summary.json"))
            with patch.object(sc,"A6_SHA",su.digest(a6/"summary.json")), \
                 patch.object(su.fn,"RECHECK",old_hash), \
                 patch.object(sc,"audit_receipt",return_value=chosen), \
                 patch.object(sc.rg,"frozen",return_value=dict(choice=su.fn.CHOICE)):
                self.assertEqual(su.locked(args)[0],chosen)
                (result/"sources.csv").write_text("tamper")
                with self.assertRaisesRegex(ValueError,"recheck evidence"):
                    su.locked(args)
                args.select_sha = args.recheck_sha
                with self.assertRaisesRegex(ValueError,"summary digest select"):
                    su.locked(args)


if __name__ == "__main__":
    unittest.main()
