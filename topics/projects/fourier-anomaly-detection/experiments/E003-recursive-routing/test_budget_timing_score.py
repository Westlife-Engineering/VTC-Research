"""CPU fixtures for the variable-length bridge. No study, file or worker imports."""
from copy import deepcopy
from io import StringIO
import unittest

import budget_timing_score as b


DYN = "b109_H_short"
OTHER = "b109_L_short"
BASE = b.ANCHOR


def sample(sid="i",dataset="MVTec",product="p",role="A",kind="tiny"):
    return dict(id=sid,dataset=dataset,product=product,group_id=sid,role=role,sha256="f"*64,
                label=int(kind!="normal"),tiny=kind=="tiny",target=([0,575],[1,3]))


def reading(s,arm=DYN,branch="H"):
    grid = {"resize532":19,"resize616":22}.get(arm,24)
    if arm in b.SIZES:
        k,sel = grid*grid,[]
        branch,action = "single",arm
    else:
        k = {DYN:72 if branch=="H" else 192,OTHER:72 if branch=="L" else 192,
             "b109_short":72,"b109_Hnormal":180,"b109_Lnormal":84}.get(arm,192)
        sel = list(range(k))
        action = "X_RO_2_FO" if branch=="L" else "X_OO_8_FO"
    h,t,c = None,None,None
    if s["label"] and arm not in b.RESIZE:
        h,t,c = (2,2,1.) if not sel else (1,2,.25)
    return dict(id=s["id"],sha256=s["sha256"],role=s["role"],arm=arm,k=k,grid=[grid,grid],
                n=grid*grid,selected=sel,order=sel[::-1],text_rows=37,visual_hash="a"*64,
                position_hash_full="b"*64,position_hash=("b" if not sel else "c")*64,
                active_sha="d"*64,ids_hash="f"*64,mask_hash="9"*64,score=1.,yes=-1.,no=-2.,
                signals=dict(pool=4. if branch=="H" else 3.,cut=4.),branch=branch,action=action,
                steps=k,tracks={action:k},readout_arm=arm,hit=h,defect=t,coverage=c,x=None)


def batch(arms):
    ids,pred = {},{a:{} for a in arms}
    for d in b.SETS:
        for j in range(20):
            i = d+"c"+str(j)
            ids[i] = sample(i,d,role="calibration",kind="normal")
            for a in arms:
                pred[a][i] = float(j)+(1. if a==DYN else 0.)
        for j,kind in enumerate(("normal","normal","tiny","tiny","other","other")):
            i = d+str(j)
            ids[i] = sample(i,d,kind=kind)
            for a in arms:
                score = ([19.,20.,19.,20.,19.,20.] if a==DYN else [19.,18.,19.,18.,18.,18.])[j]
                h,t = (None,None) if kind=="normal" else (1,2)
                pred[a][i] = score,"H",h,t,1
    return ids,pred


def capture(ids,pred,pairs):
    d = dict(arms=list(pred),pairs=[list(x) for x in pairs])
    summary,details = b.p.quality(ids,pred,d,StringIO())
    summary.update(split="A",seed=42,resamples=2000,design=d)
    return summary,details


class Score(unittest.TestCase):
    def test_configuration(self):
        q = dict(b.SOURCES,resize532="V02a1")
        arms = list(q)
        pairs = [(DYN,BASE),(DYN,b.P),(BASE,DYN)]
        cfg = b.config("STA07","TA07",q,arms,pairs)
        d = b.design(arms,pairs)
        self.assertEqual(d["pairs"],[list(x) for x in pairs])
        self.assertEqual(d["timed_arms"],arms)
        self.assertEqual([d["budgets"][a] for a in b.ARMS],[180,72,[72,192],[72,192],84])
        self.assertEqual([d["budgets"][a] for a in b.SIZES],[0,0,0])
        self.assertEqual(cfg["timing"],["TA07"])
        self.assertEqual(cfg["design"],"configs/STA07_design.json")
        self.assertEqual(cfg["reserve_bytes"],3_000_000_000)
        self.assertEqual(set(cfg["checks"]),set(b.CHECKS))
        self.assertIn("V02a1",cfg["pred"])
        del q["resize532"]
        short = b.config("STA07","TA07",q,list(q),pairs)
        self.assertFalse({"V02","V02a1","SV02"}&set(short["parents"]))
        with self.assertRaises(AssertionError):
            b.config("STA07","TA07",dict(q,b109_short="R109"),list(q),pairs)
        with self.assertRaises(ValueError):
            b.design(arms,pairs+pairs)

    def test_dynamic_and_resize(self):
        s = sample()
        for arm in b.ARMS:
            for side in "LH":
                r = reading(s,arm,side)
                v = b.verify(s,r)
                self.assertEqual(v[:4],(1.,side,1,2))
                self.assertEqual(v[4].bit_count(),r["k"])
        self.assertEqual(b.verify(s,reading(s,b.FULL))[2:],(2,2,None))
        for a in b.RESIZE:
            row = reading(s,a)
            self.assertEqual(b.verify(s,row)[2:],(None,None,None))
            with self.assertRaises(AssertionError):
                b.verify(s,dict(row,hit=0,defect=2,coverage=0.))
        n = sample(role="calibration",kind="normal")
        self.assertEqual(b.verify(n,reading(n)),1.)
        r = reading(s)
        for bad in (dict(k=192),dict(order=[1]*72),dict(selected=list(range(1,73))),
                    dict(branch="L"),dict(steps=192),dict(readout_arm=BASE),dict(coverage=.5),
                    dict(hit=2),dict(active_sha=""),dict(position_hash="b"*64),dict(score=.99),
                    dict(label=0),dict(sha256="d"*64),dict(signals=dict(pool=3.,cut=4.))):
            with self.subTest(bad=bad),self.assertRaises(AssertionError):
                b.verify(s,dict(r,**bad))

    def test_clock_and_reduced_control(self):
        for product,n in (("toothbrush",12),("other",16)):
            s = sample(product=product)
            h2d = n*576*3584*2
            r = dict(reading(s,b.RANDOM),action="ag",branch="single",risk_n=n,search_n=n,
                     risk_reduced=n==16,search_reduced=n==16,bank_bytes=0,bank_signature="5"*64,
                     reduced=True,search_reused=True,resident_bytes=h2d+4*n,original_r=0.1,r=0.1)
            b.verify(s,r)
            data = {(j,b.RANDOM):dict(r,pass_id=j,search_reused=False,bank_bytes=h2d) for j in (0,1)}
            b.match_clock(s,r,data)
            for bad in (dict(search_reused=True),dict(bank_bytes=0),dict(bank_signature="0"*64),
                        dict(risk_reduced=n!=16),dict(yes=-3.),dict(selected=[])):
                other = deepcopy(data)
                other[1,b.RANDOM].update(bad)
                with self.subTest(bad=bad),self.assertRaises(AssertionError):
                    b.match_clock(s,r,other)

    def test_quality_alias_intervals_and_fixed_threshold(self):
        ids,pred = batch([DYN,b.PARENT,BASE])
        old = {a:p for a,p in pred.items() if a!=BASE}
        prior,details0 = capture(ids,old,[(DYN,b.PARENT)])
        summary,details = capture(ids,pred,[(DYN,BASE),(BASE,DYN),(DYN,b.PARENT)])
        check = b.compare("S109",summary,details,prior,details0)
        self.assertEqual(check["aliases"][BASE],b.PARENT)
        self.assertEqual(len(check["pairs"]),2)
        b.point_check(ids,pred,summary,details)
        first = summary["pairs"][0]
        self.assertEqual(first["tiny_recall"]["point"],0.)
        self.assertEqual(first["fixed_threshold"]["tiny_recall"]["point"],50.)
        self.assertEqual(first["transitions"]["tiny_recall"],dict(n=2,rescued=1,lost=1))
        damaged = deepcopy(summary)
        damaged["pairs"][0]["fixed_threshold"]["fpr"]["lo"] = -999.
        with self.assertRaises(AssertionError):
            b.compare("S109",damaged,details,prior,details0)
        damaged = deepcopy(summary)
        damaged["pairs"][1]["transitions"]["fpr"]["lost"] += 1
        with self.assertRaises(AssertionError):
            b.point_check(ids,pred,damaged,details)

    def test_cost_and_paired_clock(self):
        ids,pred = batch([DYN,BASE])
        gates = {i:("H" if i.startswith("VisA") else "L") for i in ids}
        sizes = {a:{i:72 if a==DYN and g=="H" else 192 for i,g in gates.items()} for a in pred}
        data = {}
        timing = []
        for d in b.SETS:
            i = d+"0"
            data[i] = {(j,a):dict(ms=(2. if a==DYN else 5.)+j*10,bank_bytes=11,
                                 peak_bytes=12,all_products_bytes=33) for a in pred for j in (0,1)}
        clock = dict(paired=4,quality_matches=4,peak={},resident={},timings={})
        ratios = []
        for d,n in zip(b.POOLS,(1,1,2),strict=True):
            for a,lo in ((DYN,2.),(BASE,5.)):
                high = lo+(10. if n==2 else 9.5)
                timing.append(dict(dataset=d,arm=a,images=n,groups=n,observations=2*n,
                                   p50=dict(point=lo+5),p95=dict(point=high),peak_bytes=12,
                                   transfer_mean_bytes=11.,transfer_peak_bytes=11,resident_bytes=33))
                clock["peak"][a],clock["resident"][a] = 12,33
                clock["timings"][a] = dict(p50=lo+5,observed=4,transfer_min=11,transfer_max=11,
                                           transfer_mean=11.,ms_min=lo,ms_max=lo+10)
            ratios.append(dict(dataset=d,candidate=DYN,reference=BASE,p50=dict(point=.7,valid=2000),
                               p95=dict(point=(high-3)/high,valid=2000)))
        summary = dict(timing=timing,ratios=ratios,design=dict(arms=list(pred),pairs=[[DYN,BASE]]))
        b.clock_check(summary,clock,data)
        cost = b.costs(ids,sizes,gates,data,timing)
        self.assertEqual(len(cost),54)
        rows = {(r["dataset"],r["pool"],r["gate"]):r for r in cost if r["arm"]==DYN}
        pooled = rows["mixed","latency_A","all"]
        self.assertEqual(pooled["k_avg"],132.)
        self.assertEqual(pooled["lm_rows_avg"],169.)
        self.assertEqual(pooled["observations"],4)
        self.assertEqual(pooled["paired_faster"],4)
        self.assertEqual(pooled["paired_median_ms"],-3.)
        self.assertIsNone(rows["MVTec","latency_A","H"]["p50_ms"])
        self.assertIsNone(rows["mixed","calibration","all"]["p50_ms"])
        historical = [dict(r,arm=b.PARENT if r["arm"]==BASE else r["arm"],
                           dataset="combined" if r["dataset"]=="mixed" else r["dataset"],
                           projected_avg=str(r["lm_rows_avg"])) for r in cost if r["gate"]=="all"]
        self.assertEqual(b.cost_control(cost,historical),18)
        historical[0]["distribution"] = "2x72"
        with self.assertRaises(AssertionError):
            b.cost_control(cost,historical)
        clock["timings"][DYN]["p50"]+=.01
        with self.assertRaises(AssertionError):
            b.clock_check(summary,clock,data)


if __name__=="__main__":
    unittest.main()
