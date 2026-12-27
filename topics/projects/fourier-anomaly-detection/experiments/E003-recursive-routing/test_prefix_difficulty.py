import itertools
import json
import unittest

import numpy as np

import prefix_difficulty as d


def example():
    out=[]
    for name in ("p","q"):
        for role in ("A","calibration"):
            for i in range(20):
                key=role+name
                label=int(role=="A" and i%3!=0)
                out.append(dict(id=key+str(i),role=role,dataset="VisA",product=name,group_id=key+str(i//2),
                    label=label,tiny=bool(label and i%2),branch="H" if i%2 else "L",
                    long=float(i%10+label*5),short=float(i%10+label*5+(-1)**i*2),
                    radius=float(i+1)/20,mean=1./(i+1),risk=float(i),shift=(i%7)/4))
    return out


class Difficulty(unittest.TestCase):
    def test_label_blind_budget_and_reverse(self):
        a=example()[:19]
        m=d.short_slots(a,d.MAIN)
        r=d.short_slots(a,"reverse")
        self.assertFalse((m&r).any())
        self.assertEqual((m.sum(),r.sum()),(9,9))
        for x in a:
            x.update(label=0,tiny=False,long=0.,short=0.)
        np.testing.assert_array_equal(m,d.short_slots(a,d.MAIN))
        np.testing.assert_array_equal(m,d.short_slots(a[::-1],d.MAIN)[::-1])

    def test_medians_recomputed_and_empty_branch(self):
        a=example()[:20]
        c=example()[20:40]
        w=np.array([[1]*20,[1,0]*10,[0]*16+[3,1,2,0]])
        for v in (c,a):
            v[9]["radius"]=v[11]["radius"]
        u,v,boundary=d.median_policy(c,a,w)
        self.assertEqual(boundary["H"],c[9]["radius"])
        for i,wt in enumerate(w):
            for j,r in enumerate(a):
                ordered=sorted(x["radius"] for k,x in enumerate(c)
                               for _ in range(wt[k]) if x["branch"]==r["branch"])
                expected=bool(ordered and r["radius"]<=ordered[(len(ordered)-1)//2])
                self.assertEqual(v[i,j],expected)
                self.assertEqual(u[i,j],expected)
            wc=np.hstack([wt*u[i],wt*~u[i]])[None,:]
            s=np.r_[d.column(c,"short"),d.column(c,"long")]
            vals=sorted(x["short"] if u[i,k] else x["long"] for k,x in enumerate(c) for _ in range(wt[k]))
            self.assertEqual(d.p.thresholds(s,wc)[0],vals[len(vals)-1-len(vals)//20])

    def test_whole_group_swaps(self):
        a=example()[:19]
        gate=d.short_slots(a,d.MAIN)
        out=d.shuffle(a,gate,np.random.default_rng(42),50)
        signatures=lambda g:sorted(zip(g[:18:2].tolist(),g[1:18:2].tolist()))
        for mask in out:
            self.assertEqual(signatures(mask),signatures(gate))
            self.assertEqual(mask[-1],gate[-1])
        self.assertGreater(np.sum(out!=gate),0)

    def test_complete_toy_against_direct(self):
        anchors=[dict(dataset="VisA",arm=arm,numerator=dict(tiny_recall=4,recall=12,fpr=4),
                      denominator=dict(tiny_recall=14,recall=26,fpr=14))
                 for arm in ("P61-160510",d.BASE["long"])]
        data=example()
        out=d.evaluate(data,anchors)
        json.dumps(out,allow_nan=False)
        by_id={x["id"]:x for x in data}
        for row in out["products"]:
            if row["arm"]!="radius":
                continue
            a,c=([x for x in data if x["product"]==row["product"] and x["role"]==role]
                 for role in ("A","calibration"))
            def scores(items):
                values={}
                for branch in ("H","L"):
                    group=sorted([x for x in items if x["branch"]==branch],key=lambda x:x["radius"])
                    for i,x in enumerate(group):
                        values[x["id"]]=x["short" if i<len(group)//2 else "long"]
                return values
            cut=sorted(scores(c).values())[18]
            self.assertEqual(cut,float.fromhex(row["cut_hex"]))
            values=scores(a)
            for k,truth in (("tiny_recall",lambda r:r["tiny"]),("recall",lambda r:r["label"]),
                            ("fpr",lambda r:not r["label"])):
                self.assertEqual(sum(int(v>cut and truth(by_id[i])) for i,v in values.items()),row[k+"_hit"])
        actual=out["oracle"][0]
        self.assertEqual(actual["q"],20)
        self.assertEqual(actual["n"],40)
        active=set(itertools.chain.from_iterable(z["assigned_short"] for z in out["witnesses"]))
        self.assertEqual(len(active),20)
        with self.assertRaises(ValueError):
            d.evaluate([*data,data[0]],anchors)
