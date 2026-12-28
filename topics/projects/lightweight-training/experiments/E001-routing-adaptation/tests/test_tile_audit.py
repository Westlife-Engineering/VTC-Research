"""Z2 audit on fixtures only. No GPU, checkpoints or new evaluation evidence."""
from collections import defaultdict
from pathlib import Path
import os
import tempfile
import unittest

import torch

from lt import tile_audit as ta


class TileAudit(unittest.TestCase):
    def test_pool_geometry(self):
        groups=ta.pool_groups(448,64)
        idx=[g[0] for g in groups]
        layout=dict(idx=idx,sources=groups,meta=dict(grid=[8,8],hw=[16,16],name="pool",k=64))
        ta.geometry(layout,"m512","pool")
        layout.update(adapted_sha256="a"*64,extra_sha256="b"*64)
        layout["meta"].update(selected_wide=[.1]*64,aggregation="wide_mean")
        ta.geometry(layout,"e1_map","pool")
        for field,value in (("idx",list(range(64))),("sources",[[i] for i in idx])):
            with self.assertRaises(ValueError):
                ta.geometry(dict(layout,**{field:value}),"e1_map","pool")
        layout["meta"]["aggregation"]="wide_max"
        with self.assertRaises(ValueError):
            ta.geometry(layout,"e1_map","pool")

    def test_selection_and_cache_shift(self):
        rng=torch.Generator().manual_seed(42)
        q,r=[dict(h16=torch.randn(256,4,32,generator=rng)) for _ in range(2)]
        z=torch.eye(256)
        sims=ta.alignment(z,z[torch.arange(256)^128])
        self.assertEqual(sims,[0,0,1,0])
        route=ta.tv.Routes(dict(**q,z=z,hw=(16,16)),[dict(**r,z=z,hw=(16,16))])
        idx=route.route("wide",64)["idx"].tolist()
        vals=[route.wide[i] for i in idx]
        means=[sum(route.wide[j] for j in g)/4 for g in ta.pool_groups(448,64)]
        stats=ta.match(q,r,idx,vals,means)
        self.assertEqual(stats["top64_overlap"],64)
        self.assertLess(stats["wide_error"],1e-6)
        with self.assertRaises(ValueError):
            ta.match(q,r,idx,vals[::-1],means)
        with self.assertRaises(ValueError):
            ta.match(q,r,idx,vals,means[::-1])

    def test_factorial(self):
        rows=[[dict(hits=x) for x in unit] for unit in ((1,0,0,1),(1,1,0,1))]
        stats={x["effect"]:x for x in ta.effects(rows,["a","b"],200,42,{})}
        self.assertEqual(stats["matched_minus_mixed"]["delta"],.75)
        self.assertEqual(stats["matched_minus_mixed"]["up"],2)
        self.assertEqual(stats["ref_given_W"]["delta"],-.5)
        self.assertEqual(stats["query_given_T"]["delta"],.5)
        self.assertEqual(stats["both"]["delta"],0.)
        self.assertEqual(stats["both"]["lo"],0.)
        self.assertEqual(stats["both"]["hi"],0.)

    def test_summary_and_serialization(self):
        rows=[]
        locks=defaultdict(dict)
        values=defaultdict(dict)
        for i,v in enumerate(("visible","visible","normal","invisible")):
            key=str(i)
            positive=v=="visible"
            row=dict(view_id=key,group_id=key,mask_pixels=10 if positive else 0,visibility=v,
                     loc="upper-left" if positive else ta.NONE)
            rows.append(row)
            for plan in ta.PLANS:
                locks["match"][key,plan]=dict(peak=.3,mean_deviation=.2,same_quadrant=.4)
                for route in ta.ROUTES:
                    locks["raw"][key,plan,route]=(list(range(64)),"dummy")
                    for ad in ta.WEIGHTS:
                        answer={}
                        for f in ta.FIELDS:
                            yes,no=("Yes","No") if f=="vis" else ("one",ta.NONE)
                            scores={yes:3.,no:2.}
                            if f!="vis":
                                scores["two"]=1.
                            a=yes if positive else no
                            correct=route=="pool" or plan in ("WW","TT")
                            answer[f]=dict(truth=a,raw=a if correct else "invalid",forced=yes,
                                           scores=scores,tied=False)
                        values[ad,plan,route][key]=answer
        tables=ta.summarize({"fixture":rows},values,locks,100,42)
        hit=[r for r in tables["effects"] if r["subset"]=="visible" and r["adapter"]=="m512"
             and r["route"]=="wide_minus_pool" and r["effect"]=="matched_minus_mixed"
             and r["metric"]=="singles"]
        self.assertEqual([x["delta"] for x in hit],[1.])
        self.assertTrue(all(r["mean_retained"]==64 for r in tables["selection"]))
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            path=Path(directory)
            ta.px.save(path,tables,{"groups":4})
            for name,h in ta.read(path/"summary.json")["outputs"].items():
                self.assertEqual(ta.digest(path/name),h)


if __name__=="__main__":
    unittest.main()
