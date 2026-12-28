"""A13b CPU tests. Only synthetic receipts, scores and layouts supplied by mocks."""
from contextlib import ExitStack, redirect_stdout
import csv
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import specialist_alarm as alarm

sc = alarm.sc


def fixture():
    y = np.tile(["normal"]*10+["visible"]*4+["invisible"]*2,4)
    w = alarm.sa.recall.product_counts(np.arange(4).repeat(16),32)
    decisions = [dict(arch=a,route=r,mode=m,step=t,selected=1)
                 for (a,r),(m,t) in zip(sc.GROUPS,(("slow",48),("base",96),("base",192),("slow",192)))]
    keys = sorted(set(sc.endpoints(decisions).values()))
    data = {}
    for k in keys:
        a,r,_,t = k
        visible = [5,4,4,0]
        if (a,r) == ("m512","wide") and t:
            visible = [4,5,5,5]
        if (a,r) == ("m512","div"):
            visible = [5,5,4,4] if not t else [5,4,4,4]
        if (a,r) == ("t320","wide") and t:
            visible = [0,2,4,4]
        z = np.tile([4,4,3,0,-1,-2,-3,-4,-5,-6]+visible+[4,3],4).astype(float)
        data[k] = dict(vis_score=z,vis_alarm=(z>=0).astype(float),vis_invalid=np.zeros(len(y)),
                       joint_strict=np.zeros(len(y)),singles=np.zeros(len(y)))
    return y,w,decisions,data


def native(y,w,decisions,data):
    stats = {}
    for k,d in data.items():
        stats[k] = {}
        for subset in ("visible","normal","invisible"):
            mask = y == subset
            bits = d["vis_alarm"][mask]
            stats[k][subset,"vis_alarm"] = w[:,mask]@bits/w[:,mask].sum(1),bits
    return list(sc.comparisons(stats,y,decisions))


class SpecialistAlarm(unittest.TestCase):
    def test_tie_block_and_zero_threshold(self):
        y,w,_,data = fixture()
        d = data["m512","wide","start",0]
        raw,zero,whole,mix = alarm.sa.estimate(y,d,w)[0][:4]
        self.assertEqual((raw["recall_count"],zero["recall_count"]),(16,12))
        self.assertEqual((whole["recall"],mix["recall"],mix["invisible_fpr"]),(.25,.5,.25))
        self.assertEqual((mix["boundary"],mix["tie_fraction"],mix["normal_fpr"]),(4,.5,.1))
        d["vis_score"][:] = 0
        _,zero,whole,mix = alarm.sa.estimate(y,d,w)[0][:4]
        self.assertEqual((zero["recall"],whole["recall"],mix["normal_auroc"]),(0,0,.5))
        for metric in alarm.SUBSET:
            self.assertAlmostEqual(mix[metric],.1)

    def test_unbalanced_product_draws(self):
        # Product blocks have different negative mixtures. Recompute each draw by expansion.
        y = np.array([s for n in (1,3,4,6) for s in ["visible"]*6+["normal"]*n+["invisible"]*(6-n)])
        w = alarm.sa.recall.product_counts(np.arange(4).repeat(12),96)
        score = np.random.default_rng(42).integers(-3,4,len(y)).astype(float)
        zeros = np.zeros(len(y))
        d = dict(vis_score=score,vis_alarm=score>0,vis_invalid=zeros,joint_strict=zeros,singles=zeros)
        _,stats = alarm.sa.estimate(y,d,w)
        for i,copies in enumerate(w):
            z,labels = np.repeat(score,copies),np.repeat(y,copies)
            normal = sorted(z[labels=="normal"],reverse=True)
            cut = normal[len(normal)//10]
            p = (len(normal)/10-sum(v>cut for v in normal))/normal.count(cut)
            for metric,subset in alarm.SUBSET.items():
                x = z[labels==subset]
                actual = stats["interpolated",10,metric][0][i]
                if len(x):
                    self.assertAlmostEqual(actual,((x>cut).sum()+p*(x==cut).sum())/len(x))
                else:
                    self.assertTrue(np.isnan(actual))

    def test_two_networks_selection_aliases_and_receipts(self):
        y,w,decisions,data = fixture()
        self.assertEqual(len(data),14)  # Two chosen endpoints coincide with equal-step controls.
        with TemporaryDirectory(dir=alarm.ROOT/"tmp") as tmp, ExitStack() as stack:
            root = Path(tmp)
            sel,rev,out = [root/"scores"/p for p in ("selection","recheck","alarm")]
            for d in (sel,rev):
                d.mkdir(parents=True)
            choice,summary = sel/sc.RECEIPT,rev/"summary.json"
            parents,sources = {},[]
            for i,k in enumerate(data):
                d = root/"runs"/str(i)
                d.mkdir(parents=True)
                sc.new(d/"config.json",{})
                (d/"pred.jsonl").write_text(str(i))
                parents[k] = dict(sha256=str(i))
                sources.append(dict(arch=k[0],route=k[1],mode=k[2],step=k[3],stage="recheck",
                                    label=sc.sp.plan("recheck",*k)["label"],run=str(i),checkpoint_sha256=str(i),
                                    config=sc.digest(d/"config.json"),prediction_sha256=sc.digest(d/"pred.jsonl"),
                                    predictions=3*len(y)))
            shared = dict(version=sc.sp.VERSION,training="trained",preregistration=sc.sp.PLAN_SHA,
                          training_grid=sc.sp.TRAIN_SHA)
            sc.new(choice,dict(shared,panels=sc.sp.LOCK,required=list(data),decisions=decisions,
                               evaluations={s["label"]:s["checkpoint_sha256"] for s in sources}))
            sc.new(sel/"summary.json",{})
            for name in ("points","metrics"):
                sc.fc.save(rev,name,[dict(test=1)])
            sc.fc.save(rev,"sources",sources)
            reference = native(y,w,decisions,data)
            sc.fc.save(rev,"comparisons",reference)
            sc.new(summary,dict(shared,stage="recheck",choice=sc.digest(choice),modules=sc.modules(),
                                panel=sc.sp.LOCK[alarm.sa.PANEL],seed=sc.fc.SEED,draws=sc.fc.DRAWS,
                                outputs={p.name:sc.digest(p) for p in rev.glob("*.csv")}))
            seen = []
            def replay(d,k,locks,anchors,parent,path):
                self.assertEqual((anchors,parent,path),({},parents[k],choice))
                if not seen:
                    locks["seen"] = seen
                self.assertIs(locks["seen"],seen)
                seen.append(k)
                return {alarm.sa.PANEL:data[k]},sources[int(d.name)]
            stack.enter_context(patch.multiple(alarm,ROOT=root))
            stack.enter_context(patch.object(sc,"audit_receipt",side_effect=sc.read))
            stack.enter_context(patch.object(sc.st,"accepted",return_value=parents))
            stack.enter_context(patch.object(sc,"run",side_effect=replay))
            stack.enter_context(patch.object(alarm.sa,"panel",return_value=(y,w)))
            stack.enter_context(patch.object(sys,"argv",["test","--choice",str(choice),
                                                         "--recheck",str(summary),"--out",str(out)]))
            stack.enter_context(redirect_stdout(StringIO()))
            alarm.main()
            self.assertEqual(seen,list(data))
            report = sc.read(out/"summary.json")
            self.assertEqual(report["protocol"],sc.digest(alarm.PROTOCOL))
            primary = {r["arch"]:r for r in report["primary"]}
            for a,expected in (("m512",.5),("t320",-.25)):
                row = primary[a]
                self.assertEqual((row["delta"],row["lo"],row["hi"]),(expected,)*3)
                self.assertEqual((row["operation"],row["target_pct"],row["up"]),("interpolated",10,None))
            self.assertEqual((primary["m512"]["before"],primary["m512"]["after"]),(-.25,.25))
            with (out/"points.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),8*len(data))
            with (out/"effects.csv").open() as f:
                effects = list(csv.DictReader(f))
            interaction, = [r for r in effects if r["arch"]=="t320-m512" and r["policy"]=="chosen"
                            and r["contrast"]=="change_in_wide_minus_div" and r["target_pct"]=="10"
                            and r["operation"]=="interpolated" and r["metric"]=="recall"]
            self.assertEqual(float(interaction["delta"]),-.75)
            with self.assertRaisesRegex(ValueError,"fresh"):
                alarm.main()
            seen.clear()
            with (root/"runs/0/pred.jsonl").open("a") as f:
                f.write("changed")
            with self.assertRaisesRegex(ValueError,"evidence"):
                alarm.evaluate(choice,alarm.accepted(choice,summary)[1],y,w)
            (rev/"sources.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"changed sources"):
                alarm.accepted(choice,summary)
            choice.write_text(choice.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"receipt"):
                alarm.accepted(choice,summary)

    def test_block_native_mismatch(self):
        y,w,decisions,data = fixture()
        rows = native(y,w,decisions,data)
        effects = [dict(r,operation="raw") for r in rows]
        with TemporaryDirectory(dir=alarm.ROOT/"tmp") as tmp:
            d = Path(tmp)
            rows[0]["delta"] += .1
            sc.fc.save(d,"wrong",rows)
            sc.fc.save(d,"missing",rows[1:])
            with self.assertRaisesRegex(ValueError,"mismatch"):
                alarm.check_raw(d/"wrong.csv",effects)
            with self.assertRaisesRegex(ValueError,"missing"):
                alarm.check_raw(d/"missing.csv",effects)


if __name__ == "__main__":
    unittest.main()
