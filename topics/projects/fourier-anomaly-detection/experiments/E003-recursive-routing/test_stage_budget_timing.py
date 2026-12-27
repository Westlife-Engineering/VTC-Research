import unittest
from unittest.mock import patch,Mock

import budget_clock as server
import budget_qualification as qualify
import budget_timing_score as score
import stage_budget_timing as stage


class Premises(unittest.TestCase):
    def test_normal_scope(self):
        with patch.object(stage,"clock") as func:
            stage.scale()
            args,kwargs=func.call_args
            name,arms,quality,extensions,prev=args
            self.assertEqual((name,prev),("TA06","TA05"))
            self.assertTrue(kwargs["scale"])
            self.assertEqual(len(arms),10)
            self.assertEqual(set(arms),set([*stage.ARMS,"Full","resize532","resize616",stage.ANCHOR,stage.PARENT]))
            self.assertEqual(set(quality),set(arms)-set(stage.SIZE))
            self.assertEqual(extensions[stage.ANCHOR],"overlap_path")

    def test_complete_rosters(self):
        for sizes in [("Full",),("resize616",),("resize616","Full","resize532"),("resize532",)]:
            pick={a:dict(chosen=sizes[i%len(sizes)],matched=True) for i,a in enumerate(stage.ARMS)}
            arms,pairs=stage.structure(pick)
            self.assertEqual(len(arms),16+len(set(sizes)-{"Full"}))
            q,ext=stage.paths(arms)
            from stage_ta07 import budget_scales
            refs=budget_scales("TA06",q,pick)
            self.assertTrue(all(v["source"]=="TA06" for v in refs.values()))
            for k in [stage.ARMS[0],sizes[0]]:
                with self.assertRaises(AssertionError):
                    budget_scales("TA06",{a:b for a,b in q.items() if a!=k},pick)
            c=score.config("STA07","TA07",q,arms,pairs)
            self.assertEqual(c["quality"],q)
            self.assertEqual(q[stage.SMALL],"R03")
            self.assertEqual(q[stage.COMPETITOR],"R40")
            self.assertEqual(ext[stage.SMALL],"reduced")
            d=score.design(arms,pairs)
            self.assertEqual(d["timed_arms"],arms)
            self.assertEqual(len(set(pairs)),len(pairs))
            self.assertIn((stage.SMALL,"ag"),pairs)
            for a in stage.ARMS:
                self.assertEqual(q[a],"R123")
                self.assertEqual(ext[a],"budget_online")
                self.assertTrue(all((a,b) in pairs for b in arms if a!=b))
            z=qualify.spec(dict(timing=[dict(dataset="mixed",resident_bytes=4,arm=a) for a in arms]),pick[stage.ARMS[0]])
            self.assertEqual(z["parent"],"r94_11")
            self.assertEqual(z["parent_progress"],"p50")
            self.assertEqual(z["candidate"],"b109_Hnormal")
            self.assertTrue(set(z["static"])<set(z["anchors"])<=set(arms))
            self.assertEqual(z["structure"]["candidate"],z["structure"]["parent"])

    def test_dynamic_request(self):
        a=stage.ARMS[2]
        source=Mock(policy=a)
        image,host,p,ids,index,answer=[object() for _ in range(6)]
        m=server.BudgetOnline.__new__(server.BudgetOnline)
        m.k=192
        m.source={("p",a):source}
        m.meta={}
        for b,k in [("L",192),("H",72)]:
            trace=dict(steps=k,branch=b,action="a",tracks={"a":k})
            source.route.return_value=(p,ids,trace)
            with patch.object(server,"canonical",return_value=index) as canonical, \
                 patch.object(server,"score",return_value=answer) as score1, \
                 patch.object(server.Online,"describe") as describe:
                out=m.request(host,image,"p",a)
                self.assertEqual(out,(p,index,trace,answer))
                canonical.assert_called_once_with(ids,p,k)
                score1.assert_called_once_with(host,p,index)
                m.describe(out,"p",a)
                self.assertEqual(describe.call_args.args[0].k,k)
                self.assertEqual(m.k,192)
                trace["steps"]=180
                with self.assertRaises(AssertionError):
                    m.describe(out,"p",a)


if __name__=="__main__":
    unittest.main()
