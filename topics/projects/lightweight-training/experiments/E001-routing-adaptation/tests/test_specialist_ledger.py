"""Cost and alignment invariants for exported A13 checkpoint trajectories."""
from itertools import product
import unittest
from lt.specialist_ledger import PHASES, export


def arms():
    reports={}
    for a,r,m in product(("m512","t320"),("div","wide"),("base","slow")):
        label=f"A13-{a}-{r}-{m}"
        lr=1e-4 if m=="base" else 5e-5
        steps=[dict(step=i,lr=lr,grad=1,down=1,ce=.7,seconds=.5) for i in range(1,193)]
        saved={str(t):dict(model=f"model-{t}") for t in (0,*PHASES)}
        windows=[dict(start=i+1,end=j,ce=.7) for i,j in zip((0,*PHASES[:-1]),PHASES,strict=True)]
        prefixes={}
        for i in PHASES:
            prefixes[str(i)]=dict(events=i*8,objects=i*8,images=i*8,route_views=i*8,routed_inputs=i*8,
                                  questions=i*24,qids=i*24,semantic=i*24,query_tokens=i*384,
                                  ref_tokens=i*384,nonzero_lr=i,step_s=i/2,input_trace=f"{r}-{i}")
        reports[label]=dict(label=label,arch=a,route=r,lr=lr,saved=saved,steps=steps,windows=windows,
                            prefixes=prefixes,summary=dict(objects=1536),
                            runs=[dict(gpu_s=60,peak_bytes=3),dict(gpu_s=50,peak_bytes=5)])
    return reports


class Export(unittest.TestCase):
    def test_once_per_physical_arm(self):
        rows=list(export(arms()))
        self.assertEqual(len(rows),40)
        self.assertEqual(sum(x["gpu_s"] or 0 for x in rows),8*110)
        self.assertEqual([x["peak_bytes"] for x in rows[:5]],[None]*4+[5])
        self.assertEqual([x["nonzero_grad"] for x in rows[:5]],list(PHASES))

    def test_mismatch(self):
        for key,value in (("input_trace","wrong"),("step_s",1),("ref_tokens",16),
                          ("nonzero_lr",95),("semantic",3)):
            data=arms()
            data["A13-t320-wide-slow"]["prefixes"]["96"][key]=value
            with self.subTest(key=key), self.assertRaises((RuntimeError,ValueError,AssertionError)):
                list(export(data))

    def test_bad_lr(self):
        data=arms()
        data["A13-t320-wide-slow"]["steps"][7]["lr"]=1e-4
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            list(export(data))
