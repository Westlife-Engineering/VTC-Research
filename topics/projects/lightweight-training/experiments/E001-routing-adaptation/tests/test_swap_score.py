"""O5 paired direction, menu reversal and clustered inference tests."""
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import unittest
import numpy as np

from lt import swap_score as s


def fake(p=0,vis=True,loc="upper-left",code="HS"):
    return dict(category=p,camera="C1",support_view_ids=["ref"+str(p)],source_panel="dev1",
                visibility="visible" if vis else "normal",mask_pixels=100 if vis else 0,
                questions={k:dict(semantic_answer=v) for k,v in dict(
                    vis="Yes" if vis else "No",type=code if vis else s.NONE,loc=loc if vis else s.NONE).items()})


def generate(rows,truthful=True):
    out = {}
    for i,r in enumerate(rows):
        r["view_id"]=r["group_id"]="g"+str(i)
        for f,menu in s.MENUS.items():
            for order in ("forward","reverse"):
                ans=s.truth(r,f)
                out[r["view_id"],f,order]=(ans if truthful else "invalid",
                                             [float(truthful and v==ans) for v in menu])
    return out


class TestSwap(unittest.TestCase):
    def test_pair_population(self):
        sample=[fake(),fake(loc="upper-right"),fake(vis=False),fake(1),fake(1,code="AK")]
        sample[2]["source_panel"]="dev2"
        sample[1]["mask_pixels"]=200
        pairs,tags=s.edges(sample,"vis")
        self.assertEqual(len(pairs),2)
        self.assertEqual(tags["normal"],tags["cross"])
        pairs,tags=s.edges(sample,"loc")
        self.assertEqual(pairs.tolist(),[[0,1]])
        self.assertEqual(tags["same_type"],[0])
        self.assertNotIn("same_type_area2",tags)
        self.assertEqual(s.edges(sample,"type")[0].tolist(),[[3,4]])

    def test_bias_and_order(self):
        rows=[fake(),fake(loc="upper-right")]
        p=np.array([[0,1]])
        answers=generate(rows)
        # Relative evidence changes, yet both images prefer upper-left.
        for order in ("forward","reverse"):
            answers["g0","loc",order]=("upper-left",[7,2,4,0,0])
            answers["g1","loc",order]=("upper-left",[6,3,4,0,0])
        m,_=s.metrics(rows,p,"loc",answers)
        self.assertEqual(m["gap"][0],2)
        self.assertEqual(m["direction"][0],1)
        self.assertFalse(m["both_over_foil"][0])
        self.assertFalse(m["both_first_both_orders"][0])
        answers["g1","loc","reverse"]=("upper-left",[10,3,4,0,0])
        m,_=s.metrics(rows,p,"loc",answers)
        self.assertEqual(m["direction"][0],.5)
        self.assertTrue(m["opposite_orders"][0])
        self.assertFalse(m["win_both_orders"][0])

    def test_ties(self):
        rows=[fake(),fake(loc="lower-right")]
        m,_=s.metrics(rows,np.array([[0,1]]),"loc",generate(rows,False))
        self.assertEqual(m["direction"][0],.5)
        self.assertAlmostEqual(m["both_mean"][0],1/25)
        self.assertEqual(m["both_specific"][0],1/16)
        self.assertFalse(m["both_first_forward"][0])

    def test_cluster_and_sign(self):
        sample=[fake(),fake(loc="upper-right"),fake(vis=False),fake(1),fake(1,code="AK")]
        answers={"a":generate(sample,False),"b":generate(sample),"c":generate(sample)}
        report=s.tables(sample,answers,[("plus","a","b"),("rep","b","c")],64,1)
        for row in report["paired"]:
            if row["pair"]=="rep":
                self.assertEqual(row["delta"],0)
                self.assertEqual(row["obj_hi"],0)
            if row["metric"]=="direction" and row["pair"]=="plus":
                self.assertEqual(row["delta"],.5)
                self.assertEqual(row["up"],row["n"])
                self.assertEqual(row["lo"],None)
        with self.assertRaises(ValueError):
            s.validate_pairs([("miss","a","z")],answers)
        data=np.array([[1.],[1.],[0.]])
        macro,prod,obj=s.resample(sample,np.array([[0,2],[1,2],[3,4]]),data,128,43)
        self.assertEqual(macro[0],.5)
        self.assertEqual(len(np.unique(prod)),3)
        self.assertGreater(len(np.unique(obj)),32)

    def test_raw_selection_agreement(self):
        c=dict(adapter="o5e_wide_16",k=16)
        locks=defaultdict(dict)
        ref=dict(meta=dict(name="pool",grid=[4,4]))
        def layout(name,offset):
            idx=list(range(offset,offset+16))
            query=dict(idx=idx,sources=[[j] for j in idx],feature_sha256="12"*32,
                       meta=dict(name=name,hw=[16,16],k=16))
            return dict(view_id="v",route=name,positions=["a"],slots=[ref,query])
        s.audit_layout(layout("div",2),c,locks)
        s.audit_layout(layout("wide",1),c,locks)
        with self.assertRaises(ValueError):
            s.audit_layout(layout("div",1),c,locks)
        wrong=layout("wide",2)
        wrong["route"]="div"
        with self.assertRaises(ValueError):
            s.audit_layout(wrong,c,locks)
        with self.assertRaises(ValueError):
            s.audit_layout(layout("div",256),c,locks)

    def test_misplaced_prior(self):
        values=defaultdict(dict)
        values["bias"]={(4,"v","focus1"):[.6,.8,1.1,1.5],(4,"v","roll1"):[1.1,1.5,.6,.8],
                        (4,"v","reverse1"):[1.5,1.1,.8,.6]}
        values["selected"][4,"v"]=[0,1,2,3]
        s.permutations(values)
        values["bias"][4,"v","roll1"]=[1.5,1.1,.8,.6]
        with self.assertRaises(ValueError):
            s.permutations(values)

    def test_real_panels(self):
        root=Path(os.environ["LT_ROOT"])
        old=s.cs.load_panels(root/"manifests",s.DEVS,1,[])
        folder=root/"manifests"
        if not (folder/"o5_dev1.jsonl").exists():
            folder=root/"scores/swap-panel-v1/draft"
        with s.patch.dict(s.cs.LOCK,s.LOCK):
            parts=s.cs.load_panels(folder,s.PANELS,1,[])
        for n in s.PANELS:
            for r,a in zip(parts[n],old[n.removeprefix("o5_").removesuffix("_rev")],strict=True):
                s.validate_panel(r,a,n)
        copy=deepcopy(r)
        copy["questions"]["loc"]["parent_question_id"]="bad"
        with self.assertRaises(ValueError):
            s.validate_panel(copy,a,n)
        rows=[r for name in s.DEVS for r in parts["o5_"+name]]
        self.assertEqual([len(s.edges(rows,f)[0]) for f in s.FIELDS],[775,278,255])
        self.assertEqual(len(s.edges(rows,"loc")[1]["same_type"]),72)
        self.assertEqual(len(s.edges(rows,"type")[1]["same_loc"]),95)


if __name__=="__main__":
    unittest.main()
