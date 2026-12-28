"""Independent A5 schedule, paired estimates and optional A2 training replay."""
from copy import deepcopy
import os
import unittest

import numpy as np

from lt import crossover_audit as a
from lt.learn import stream


def rows():
    return [dict(role="train",view_id=f"v{i}",group_id=f"g{i}",support_view_ids=["s"],
                 visibility=("normal","visible","invisible","visible")[i%4],
                 questions={f:dict(question_id=f+str(i)) for f in a.FIELDS[:3]}) for i in range(1536)]


def compare(actual):
    f=a.EXP/"configs/a5.json"
    assert a.digest(f)==a.PLAN and a.digest(a.EXP/"lt/budget_crossover.py")==a.OPERATOR
    config=a.read(f)
    ks=a.allocation(actual)
    assert tuple(j["crossover"]["policy"] for j in config["jobs"])==a.POLICIES
    for job in config["jobs"]:
        c=dict(**config["common"],**job,manifests={a.PANEL:a.LOCK},side=448,slots=[0],taps=[16],ref_k=[16],
               seed=42,start=0,stop=None,stride=1)
        order=stream(actual,c)
        p=job["crossover"]["policy"]
        np.testing.assert_array_equal(ks[p],[x["k"] for x in order])
        assert all(x["epoch"]==i//1536 and x["i"]==i%1536 for i,x in enumerate(order))
    return ks


def fixtures():
    panels={name:[] for name in a.DEVS}
    data={(r,k,p):[] for r in a.ROUTES for k in a.K for p in a.NAMES}
    for name in a.DEVS:
        for j in range(4):
            for vis in ("visible","normal","invisible"):
                row=dict(category=j,group_id=name+str(j)+vis,visibility=vis)
                panels[name].append(row)
                for (r,k,p),v in data.items():
                    good=(k==64 and p in ("ab","ba") and j>0)
                    entry=dict(singles=good,vis_alarm=good,type_alarm=good,loc_alarm=good,
                               type_score=0.,loc_score=0.,vis_score=int(good and vis=="visible"),
                               complete=good,joint_actual=good,loc_invalid=False,type_invalid=False,
                               type_strict=good,loc_strict=good,joint_strict=good,joint_fractional=good,
                               joint_concrete=good,loc_hit=good,type_hit=good,type_margin=0.,loc_margin=0.,
                               binding_hit=good,type_loc_ce=0.)
                    v.append(entry)
    return panels,data


class TestCrossover(unittest.TestCase):
    def test_schedule(self):
        cohort=rows()
        ks=compare(cohort)
        np.testing.assert_array_equal(ks["aa"]+ks["bb"],np.full(3072,80))
        for p in a.POLICIES:
            y=ks[p].reshape(2,-1)
            self.assertTrue(np.all((y[0]==y[1])==(p[0]==p[1])))
            if p[0] in "ab":
                self.assertTrue(np.all((y.reshape(-1,8)==16).sum(1)==4))
        cohort[1]["visibility"]="normal"
        with self.assertRaises(ValueError):
            a.allocation(cohort)

    def test_strict_outcomes(self):
        q,pred={},{}
        for name in a.FIELDS:
            opts=["Yes","No"] if name=="vis" else ["x","y",a.ca.NONE]
            letters=list("ABC"[:len(opts)])
            q[name]=dict(question_id=name,target=0,letters=letters,answer="A",option_ids=dict(zip(letters,opts)))
            scores=[3.,1.] if name=="vis" else [3.,2.,4.]
            pred[name]=dict(logits=scores,option_order=opts,pred="A" if name=="vis" else "C")
        v=a.ca.outcome(dict(questions=q,visibility="visible"),pred)
        self.assertTrue(v["joint_strict"])
        self.assertFalse(v["singles"] or v["loc_hit"])
        pred["loc"]["logits"][1]=3.
        v=a.ca.outcome(dict(questions=q,visibility="visible"),pred)
        self.assertTrue(v["joint_concrete"])
        self.assertFalse(v["joint_strict"])

    def test_exposure(self):
        ks=a.allocation(rows())
        ks.update({p:np.full(3072,k) for p,k in a.BASE.items()})
        trials={p:dict(ks=k,packed=123+3*k,signatures=k.astype(str),record={},
                       ce=np.ones((3072,3)),updates=np.ones((384,5))) for p,k in ks.items()}
        trials["ba"]["signatures"][9]="*"
        z=a.training_tables(trials)
        self.assertEqual(len(z),40)
        self.assertEqual(trials["ba"]["record"]["a2_first_difference"],9)
        self.assertEqual(trials["ab"]["record"]["a2_input_mismatch"],0)
        trials["aa"]["ks"][0]=80-trials["aa"]["ks"][0]
        with self.assertRaises(ValueError):
            a.training_tables(trials)

    def test_prefix(self):
        trial=dict(record=dict(states={j:dict(weights="w",moments="m") for j in a.STEPS}),
                   signatures=np.full(3072,"a"),ce=np.zeros((3072,3)),updates=np.ones((384,5)))
        t={p:deepcopy(trial) for p in a.NAMES}
        t["ll"]["updates"][192]=0
        t["ll"]["ce"][1536]=1
        self.assertTrue(all(x["exact"] for x in a.prefix_check(t)))
        t["ll"]["signatures"][5]="b"
        t["lh"]["record"]["states"][192]["moments"]="other"
        t["lh"]["updates"][191,-1]=2
        t["ll"]["ce"][1535,0]=9
        row=a.prefix_check(t)[0]
        self.assertEqual((row["first_input_index"],row["first_update"],row["first_ce_index"]),(5,192,1535))
        self.assertFalse(row["exact"] or row["moments_192"])
        self.assertTrue(row["weights_192"])

    def test_interaction(self):
        x=np.zeros((2,len(a.NAMES)))
        x[0,:8]=[0,1,3,1,0,2,5,3]
        x[1]=x[0]*2
        q=dict(a.contrast(x))
        self.assertEqual(q["16","paired"],(1,4))
        self.assertEqual(q["16","blocked"],(.5,2))
        self.assertEqual(q["64-16","order"],(2,4))
        self.assertEqual(q["64-16","paired_minus_blocked"],(1.5,3))

    def test_paired_grid(self):
        panels,data=fixtures()
        t=a.summarize(panels,data,50,7)
        self.assertEqual(len(t["primary"]),12)
        entry,=[x for x in t["primary"] if x["metric"]=="joint_strict" and x["k"]=="64"]
        self.assertEqual((entry["delta"],entry["up"],entry["down"]),(.75,6,0))
        auc,=[x for x in t["primary"] if x["metric"]=="AUROC" and x["k"]=="64"]
        self.assertEqual(auc["delta"],.375)
        self.assertIsNone(auc["up"])
        interaction,=[x for x in t["brief"] if x["k"]=="64-16" and x["metric"]=="loc_hit"
                      and x["effect"]=="paired"]
        self.assertEqual(interaction["delta"],entry["delta"])
        data.pop(("wide",16,"ab"))
        with self.assertRaises(ValueError):
            a.summarize(panels,data,20,7)

    def test_missing(self):
        with self.assertRaises(ValueError):
            a.grid([])

    @unittest.skipUnless(os.getenv("A5_TRAIN")=="1","Only replay the registered A2 training trajectories")
    def test_a2(self):
        cohort,s,tok=a.manifest([])
        compare(cohort[:1536])
        t=a.bases(cohort,tok,{})
        self.assertEqual(t["new16"]["record"]["states"][192]["weights"],
            "1fce2b5d99a9d2ce61fbe27fdc99f699a959d874af034c53ee63ad27c4069ee5")
        self.assertEqual(t["new64"]["record"]["states"][192]["weights"],
            "9540350ac1e2cfd40cedcc13dd6c52cb8649d4372f14928208b0c2da585c24ef")
        self.assertEqual(t["new64"]["packed"].sum()-t["new16"]["packed"].sum(),3072*3*48)


if __name__=="__main__":
    unittest.main()

