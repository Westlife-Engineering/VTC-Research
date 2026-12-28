"""Synthetic menu mixture, repeated product weights and an isolated full-grid replay."""
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import late_predictions as p
from lt.score_io import NAMES


def row(i):
    state = ("normal", "visible", "invisible", "visible")[i%4]
    qs = {}
    for field in p.SINGLES:
        ids = list(NAMES[field])
        j = i % len(ids)
        order = ids[j:]+ids[:j]
        target = order.index(ids[0] if state == "visible" else ids[-1])
        letters = list("ABCDEFGHI"[:len(ids)])
        qs[field] = dict(prompt=field, question_id=f"{i}/{field}", target=target,
                         letters=letters, option_ids=dict(zip(letters, order)))
    return dict(category=f"{i//24:02}", group_id=str(i), object_id=str(i), view_id=str(i),
                visibility=state, questions=qs, support_view_ids=["ref"])


def prediction_file(path, rows, adapter, boost):
    with path.open("x") as f:
        for i,r in enumerate(rows):
            for name,q in r["questions"].items():
                order = list(q["option_ids"].values())
                logits = [0.]*len(order)
                logits[q["target"]] = boost
                rec = dict(run_id=path.parent.name, panel=p.PANEL, index=i, layout_id=i, route=p.ROUTES[i%3],
                           field=name, object_id=str(i), group_id=str(i), view_id=str(i), kq=64, kr=[16],
                           kextra=0, support_view_ids=["ref"], question_id=q["question_id"], adapter=adapter,
                           prompt_sha256=p.sha256(name.encode()).hexdigest(), option_order=order,
                           target=q["target"], logits=logits)
                f.write(json.dumps(rec)+"\n")
    return sum(math.log(1+(len(NAMES[name])-1)*math.exp(-boost)) for name in p.SINGLES)/3


def fixture(root, rows):
    large, horizon, average = paths = [root/"scores"/name for name in ("large", "horizon", "average")]
    for path in (*paths, root/"configs", root/"tmp",root/"records",root/"tests"):
        path.mkdir(parents=True)
    (root/"records/LATE-PREDICTIONS.md").write_bytes((p.EXP/"records/LATE-PREDICTIONS.md").read_bytes())
    (root/"tests/test_late_predictions.py").write_text("synthetic")
    raw, jobs = {}, []
    for i,(a,m) in enumerate(p.CELLS):
        refs = []
        for j,t in enumerate(p.KEYS):
            k = a,m,t
            step = 1152 if t == p.AVERAGE else t
            probe = p.ap if j==3 else p.hp if k in p.hp.CELLS else p.lc.lp
            plan = probe.plan("recheck", a, m, step)
            d = root/"runs"/f"20000202T102030Z-gpu41-{4*i+j:032x}"
            d.mkdir(parents=True)
            ce = prediction_file(d/"pred.jsonl", rows, plan["adapter"], [-1., 1., .5, .25][j])
            model = "model"+d.name
            if j < 3:
                refs.append(dict(step=step, model=model, sha256="file"+model))
            raw[k] = dict(run=d.name, parent=str(i), label=plan["label"], train_label=plan["fit_owner"],
                          artifact=str(d), config=d.name, evidence=d.name, weights=model, arch=a, mode=m,
                          phase=m, stage="recheck", step=step, method=p.AVERAGE if j==3 else "single",
                          checkpoint_sha256=refs[-1]["sha256"], predictions_sha256=p.digest(d/"pred.jsonl"),
                          layouts_sha256="layouts", ce=ce)
        jobs.append(dict(arch=a, large_arm=m, parents=[str(i)], fit_owner=plan["fit_owner"],
                         average_sources=refs, average_weights=model))
        if m=="replay":
            raw[a,"new",672] = dict(raw[k], mode="new", phase="new", step=672, method="single")
    common = dict(large_choice_sha256="fixed", scale_choice_sha256="base",
                  large_selection_sha256=p.hp.SELECT_SHA, scale_selection_sha256=p.hp.SCALE_SHA)
    p.new(root/p.ap.SPEC, dict(common=common, jobs=jobs))
    p.new(root/p.hp.SPEC, {})
    hashes = []
    for path, probe, extra in zip(paths, (p.lc.lp,p.hp,p.ap), (("branches.json","cost.csv"),
                                  ("curve.csv",),("geometry.csv",)), strict=True):
        records, metrics = [], []
        for k,r in raw.items():
            t = k[2]
            if path == large and (k in p.hp.CELLS or t == p.AVERAGE):
                continue
            if path == horizon and t != 960:
                continue
            if path == average and (k in p.hp.CELLS or t == 672):
                continue
            source = dict(r)
            if path == average:
                source["last_source_sha256"] = source.pop("checkpoint_sha256")
            else:
                source.pop("method")
            metrics.append({k:v for k,v in source.items() if k in ("arch","mode","step","method","ce")})
            records.append(source)
        p.fc.save(path,"sources",records)
        p.fc.save(path,"metrics",metrics)
        for f in ("comparisons.csv",*extra):
            (path/f).write_text("fixture")
        r = dict(stage="recheck", version=probe.VERSION, draws=2000, seed=20261228,
                 outputs={f.name:p.digest(f) for f in path.iterdir()})
        if path == large:
            r.update(choice="fixed", scale="base")
        else:
            r.update(run=path.name, kind="score-only", model=p.REVISION, dataset=p.REAL, env=p.ap.ts.ft.ENV,
                     panel=p.LOCK[p.PANEL], products=24, objects=576, query_tokens=64, reference_tokens=16,
                     recheck=str(large), recheck_sha256=hashes[0], input_trace="same", release=common,
                     config=p.digest(root/probe.SPEC), **(dict(step=960) if path==horizon else
                                                         dict(average_steps=list(p.STEPS))))
        p.new(path/"summary.json", r)
        hashes.append(p.digest(path/"summary.json"))
    return list(zip(paths,hashes))


class TestLatePredictions(unittest.TestCase):
    def test_mix_then_condition(self):
        # The three models differ in both alarm and conditional correctness.
        prob = np.array([[.09,.01,.90], [.08,.72,.20], [.02,.18,.80], [.11,.69,.20]])
        z = np.log(prob[:,None,:]) + np.arange(4)[:,None,None]*500
        ce, gate, tv = p.menu(z, np.array([0]), np.array([2]))
        conditional = ce[-1,0] - gate[-1,0]
        self.assertAlmostEqual(conditional, -math.log(.19/1.10))
        self.assertNotAlmostEqual(conditional, -math.log((.9+.1+.1)/3))
        self.assertAlmostEqual(ce[-1,0], -math.log(.19/3))
        self.assertLess((ce-gate)[:3].mean(), conditional)
        self.assertGreater(ce[:3].mean(), ce[-1,0])
        np.testing.assert_allclose(tv[:,0], np.abs(prob[[3,2]]-prob[:3].mean(0)).sum(1)/2)

    def test_extreme_negative_and_permuted_null(self):
        z = np.tile([[-2200., 800., 700.], [2500.,0.,-1000.]], (4,1,1))
        ce, gate, tv = p.menu(z, np.array([0,1]), np.array([0,0]))
        np.testing.assert_allclose(ce[:,0], gate[:,0])
        np.testing.assert_allclose(ce[4], [3000.,2500.])
        np.testing.assert_allclose(ce[:,1],gate[:,1])
        np.testing.assert_allclose(tv,0,atol=1e-12)
        z[2,1,0] = np.nan
        with self.assertRaisesRegex(ValueError,"logits"):
            p.menu(z, np.array([0,1]), np.array([0,0]))

    def test_arithmetic_mean_matches_direct_reference(self):
        rng = np.random.default_rng(20261228)
        for k in (2,5,9):
            z = rng.normal(size=(4,576,k))
            y, null = rng.integers(k, size=(2,576))
            ce, gate, tv = p.menu(z,y,null)
            raw = np.exp(z)
            prob = raw/raw.sum(axis=-1,keepdims=True)
            mix = prob[:3].mean(axis=0)
            idx = np.arange(len(y))
            np.testing.assert_allclose(ce[-1],-np.log(mix[idx,y]))
            empty = mix[idx,null]
            np.testing.assert_allclose(gate[-1],-np.log(np.where(y==null,empty,1-empty)))
            np.testing.assert_allclose(tv,np.abs(prob[[3,2]]-mix).sum(axis=-1)/2)
            self.assertTrue(np.all(ce[:3].mean(0)>=ce[-1]-1e-12))

    def test_product_intervals(self):
        weights = p.fc.product_matrix(["x","x","y","y"])
        ce = np.array([[5.,4.,2.,2.]]*3 + [[3.,3.,1.,1.],[2.,2.,1.,1.]])
        tv = np.array([[.1,.3,.2,.4],[.3,.2,.1,.2]])
        metrics, comparisons, distance = p.paired("a","m",dict(ce=ce, type_conditional=ce),
                                                tv, np.array([True,True,True,False]), weights)
        self.assertEqual([v["n"] for v in metrics],[4,3])
        half, = (v for v in comparisons if v["contrast"]=="half_margin")
        delta = np.array([.5,0.,.5,.5])
        self.assertAlmostEqual(half["delta"], delta.mean())
        np.testing.assert_allclose([half["lo"],half["hi"]],p.fc.ci(weights@delta))
        change, = (v for v in comparisons if v["metric"]=="type_conditional"
                   and v["contrast"]=="weight_minus_end")
        expected = weights[:,:3] @ [-2.,-1.,-1.] / weights[:,:3].sum(1)
        np.testing.assert_allclose([change["lo"],change["hi"]], p.fc.ci(expected))
        self.assertAlmostEqual(distance["delta"],.05)
        np.testing.assert_allclose(weights.sum(1), 1.)

    def test_prediction_alignment(self):
        with TemporaryDirectory() as tmp, patch.object(p.ap.ts,"RUNS",Path(tmp)):
            d = Path(tmp)/("20000202T102030Z-gpu41-"+"1"*32)
            d.mkdir()
            path = d/"pred.jsonl"
            rows = [row(0),row(1)]
            prediction_file(path,rows,"fake",1.)
            src = dict(run=d.name,artifact=str(d),adapter="fake",predictions_sha256=p.digest(path))
            p.logits(rows,src)
            raw = [json.loads(line) for line in path.read_text().splitlines()]
            for data in (raw[::-1],raw[:-1],raw+[raw[0]], [dict(raw[0], option_order=["No","Yes"]),*raw[1:]],
                         [dict(raw[0], panel="a6_select"),*raw[1:]]):
                path.write_text("".join(json.dumps(r)+"\n" for r in data))
                with self.assertRaises(ValueError):
                    p.logits(rows,dict(src,predictions_sha256=p.digest(path)))
            with self.assertRaisesRegex(ValueError,"digest"):
                p.logits(rows,src)

    def test_synthetic_cli(self):
        with ExitStack() as stack:
            use = stack.enter_context
            root = Path(use(TemporaryDirectory()))
            rows = [row(i) for i in range(576)]
            parents = fixture(root,rows)
            use(patch.multiple(p,ROOT=root,EXP=root))
            use(patch.object(p.tp,"ROOT",root))
            use(patch.object(p.ap.ts,"RUNS",root/"runs"))
            use(patch.object(p,"disk"))
            cohort = use(patch.object(p.lc.sc,"cohort",return_value=(rows,p.fc.product_matrix(
                         [r["category"] for r in rows]))))
            out = root/"scores"/"new"
            args = ["late_predictions","--out",str(out)]
            for name,(d,h) in zip(("large","horizon","average"),parents,strict=True):
                args.extend(["--"+name,str(d),h])
            with patch.object(sys,"argv",args[:-1]+["0"*64]), self.assertRaisesRegex(ValueError,"SHA"):
                p.main()
            cohort.assert_not_called()
            jobs,_ = p.admit(*parents)
            jobs[0]["average_sources"][1]["model"] = "other"
            with self.assertRaisesRegex(ValueError,"weights"):
                p.sources(*(d for d,_ in parents),jobs)
            use(patch.object(sys,"argv",args))
            p.main()
            cohort.assert_called_once_with("recheck")
            with self.assertRaisesRegex(ValueError,"fresh"):
                p.main()
            result = p.read(out/"summary.json")
            for name,n in (("metrics",30),("comparisons",156),("distances",6),("sources",24)):
                file = out/(name+".csv")
                self.assertEqual(result["outputs"][file.name],p.digest(file))
                with file.open() as f:
                    records = list(csv.DictReader(f))
                self.assertEqual(len(records),n)
                if name=="metrics":
                    for key in "MPWE":
                        self.assertAlmostEqual(float(records[0][key]),
                                               float(records[1][key])+float(records[2][key]))
            (parents[1][0]/"metrics.csv").write_text("drift")
            with self.assertRaisesRegex(ValueError,"outputs"):
                p.admit(*parents)


if __name__ == "__main__":
    unittest.main()
