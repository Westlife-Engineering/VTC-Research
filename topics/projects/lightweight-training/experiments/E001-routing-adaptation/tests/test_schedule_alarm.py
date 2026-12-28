"""Synthetic A8b panels and receipts. No model, select data or real predictions."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import schedule_alarm as sa


def example():
    y = np.array(["normal"]*10+["visible"]*4+["invisible"]*2)
    z = np.array([4,4,3,0,-1,-2,-3,-4,-5,-6,5,4,4,0,4,3.])
    return y,dict(vis_score=z,vis_alarm=z>=0,vis_invalid=np.zeros(len(z)),
                  singles=np.zeros(len(z)),joint_strict=np.zeros(len(z)))


class Alarm(unittest.TestCase):
    def test_rank_ties_and_fixed(self):
        y,x = example()
        w = sa.recall.product_counts(np.arange(len(y))%4,80)
        points,stats = sa.estimate(y,x,w)
        raw,fixed,whole,mix = points[:4]
        self.assertEqual((raw["recall_count"],fixed["recall_count"]), (4,3))
        self.assertEqual((whole["recall"],mix["recall"],mix["invisible_fpr"]), (.25,.5,.25))
        self.assertEqual((mix["tie_fraction"],mix["normal_fpr"]), (.5,.1))
        self.assertEqual({r["target_pct"] for r in points if r["mode"]=="interpolated"}, {5,10,20})
        for i,copies in enumerate(w):
            neg = np.repeat(x["vis_score"][y=="invisible"], copies[y=="invisible"])
            pos = np.repeat(x["vis_score"][y=="visible"], copies[y=="visible"])
            auc = stats["rank",None,"invisible_auroc"][0][i]
            if len(neg):
                self.assertAlmostEqual(auc,np.mean([(a>b)+.5*(a==b) for a in pos for b in neg]))
            else:
                self.assertTrue(np.isnan(auc))

    def test_paired_and_score_shift(self):
        y,x = example()
        w = sa.recall.product_counts(np.arange(len(y))%4,80)
        _,base = sa.estimate(y,x,w)
        _,shifted = sa.estimate(y,dict(x,vis_score=x["vis_score"]-4),w)
        rows = list(sa.contrasts({k:shifted if k[1]=="tail_cosine" else base for k in sa.END}))
        self.assertEqual(sum(r["primary"] for r in rows),4)
        for r in rows:
            if r["primary"]:
                self.assertEqual((r["delta"],r["lo"],r["hi"],r["up"]), (0,0,0,None))
            if r["contrast"]=="tail_cosine_minus_constant" and r["metric"]=="recall" and r["mode"]=="margin0":
                self.assertEqual((r["delta"],r["up"],r["down"]), (-.5,0,2))

    def test_panel_guard(self):
        rows = [dict(category=i//24,group_id=i,visibility=("normal","visible","visible","invisible")[i%4])
                for i in range(576)]
        with patch.object(sa.fr,"manifest",return_value=(rows,sa.fp.LOCK[sa.PANEL])) as load:
            y,w = sa.panel()
            load.assert_called_once_with("a6_recheck")
            self.assertEqual(w.shape,(2001,len(y)))
            self.assertTrue(np.array_equal(w[:,0],w[:,23]))
            rows[1]["group_id"] = 0
            with self.assertRaises(ValueError):
                sa.panel()

    def test_synthetic_run_and_tamper(self):
        with TemporaryDirectory(dir=sa.ROOT/"tmp") as tmp, patch.object(sa,"ROOT",Path(tmp)):
            a6,choices,rev,out = (sa.ROOT/"scores"/p for p in ("a6","choices","review","report"))
            for d in (a6,choices,rev):
                d.mkdir(parents=True)
            y,x = example()
            products = np.arange(len(y))%4
            w = sa.recall.product_counts(products,80)
            rows = [dict(visibility=v) for v in y]
            decisions = [dict(arch=a,method=m,schedule="constant" if m=="winner" else m,
                              step=384,selected=1) for a in sa.sc.NETS for m in sa.sc.METHODS]
            keys = sorted(set(sa.sc.endpoints(decisions).values()))
            sources,old,fresh,data = [],{},{},{}
            for i,k in enumerate(keys):
                a,m,t = k
                reused = m=="historic"
                name = (sa.fp.plan("recheck",a,"original",384) if reused else sa.rp.plan("recheck",*k))["label"]
                d = sa.ROOT/"runs"/str(i)
                d.mkdir(parents=True)
                sa.new(d/"config.json",dict(fit_stage="recheck",panels=[sa.PANEL],label=name,
                                            manifests=sa.rp.expected("recheck")))
                sources.append(dict(label=name,run=d.name,parent="train"+str(i),arch=a,mode=m,step=t,
                                    stage="recheck",reused=int(reused),checkpoint_sha256=str(i),
                                    config=sa.digest(d/"config.json")))
                (old if reused else fresh)[name] = str(i)
                data[k] = dict(x,vis_alarm=(x["vis_score"]>i).astype(float),**{f:np.zeros(len(y)) for f in
                               ("ce","vis_ce","type_ce","loc_ce","hit","brier","type_hit","loc_hit")})
            sa.new(a6/"choices.json",dict(version=sa.fp.VERSION,select=sa.fp.LOCK["a6_select"],
                   recheck=sa.fp.LOCK[sa.PANEL],needed=[(a,"original",384) for a in sa.sc.NETS],evaluations=old))
            h = sa.digest(a6/"choices.json")
            sa.new(a6/"summary.json",dict(version=sa.fp.VERSION,stage="select",outputs={"choices.json":h}))
            choice = choices/"schedule_choices.json"
            sa.new(choice,dict(a6_choices=h,version=sa.rp.VERSION,decisions=decisions,required=keys,
                   evaluations=fresh,selected_weights=[[*k,str(i)] for i,k in enumerate(keys)],
                   panels=sa.fp.LOCK,preregistration=sa.rp.SCHEDULE_SHA))
            sa.new(choices/"summary.json",dict(stage="select",version=sa.rp.VERSION,a6=h,
                                              outputs={choice.name:sa.digest(choice)}))
            sa.fc.save(rev,"sources",sources)
            sa.fc.save(rev,"metrics",[dict(stub=1)])
            sa.fc.save(rev,"comparisons",sa.sc.paired(data,rows,decisions,w[1:]/len(y)))
            summary = rev/"summary.json"
            sa.new(summary,dict(stage="recheck",version=sa.rp.VERSION,a6=h,choice=sa.digest(choice),
                   seed=sa.fc.SEED,draws=sa.fc.DRAWS,outputs={p.name:sa.digest(p) for p in rev.glob("*.csv")}))

            def parse(d,stage,a,m,t,locks,path):
                self.assertEqual((stage,t),("recheck",384))
                self.assertEqual(path,a6/"choices.json" if m=="original" else choice)
                if m=="original":
                    locks["ready"] = True
                self.assertTrue(locks["ready"])
                key = keys[int(d.name)]
                return {sa.PANEL:data[key]},sources[int(d.name)]

            args = ["test","--a6",str(a6),"--choice",str(choice),"--recheck",str(summary),"--out",str(out)]
            with patch.object(sys,"argv",args), patch.object(sa,"panel",return_value=(y,w)), \
                    patch.object(sa.fr,"parse",side_effect=parse) as historic, \
                    patch.object(sa.rg,"new_run",side_effect=parse) as new_run, \
                    patch.object(sa,"costs",return_value=[dict(stub=1)]), patch("builtins.print"):
                sa.main()
                self.assertEqual((historic.call_count,new_run.call_count),(2,6))
                with self.assertRaisesRegex(ValueError,"fresh"):
                    sa.main()
            self.assertEqual(len(sa.read(out/"summary.json")["primary"]),4)
            with (out/"points.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),64)
            (rev/"sources.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed sources"):
                sa.accepted(a6,choice,summary)
