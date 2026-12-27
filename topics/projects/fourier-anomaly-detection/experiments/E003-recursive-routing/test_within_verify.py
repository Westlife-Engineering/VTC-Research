from copy import deepcopy
import unittest
from arm_checks import VISUAL,EVIDENCE
from within_verify import ONE,GATE,check
from within_residual import N,ARMS,ALL,CHECK,LOW,PARENT,SPECS
from stage_within import design


def make(low=True):
    common=dict.fromkeys((*VISUAL,*EVIDENCE,*GATE),1)
    common.update(k=192,steps=192,x=None,branch="L" if low else "H",action=LOW if low else "j12_joint",
                  order=list(range(192)),selected=list(range(192)),id="single")
    group={}
    for j,a in enumerate(ALL):
        source,k,shift=SPECS[a]
        x=group[a]=dict(deepcopy(common),arm=a)
        if low:
            idx="b"*64 if source=="normal" else "c"*64
            x.update(source=source,shift=shift,neighbors=k,unique=N,neighbors_sha="d"*64 if shift else idx,
                     base_neighbors_sha=idx,overlap=0 if shift else k*N,fallback=0,
                     boundary_ties=None if source=="normal" else 1,residual_sha=str(j)*64)
            if source!="normal":x.update(mutual=0,manhattan=k*N,self_count=0)
    base=dict(deepcopy(common),arm=PARENT)
    one=dict(deepcopy(common),arm=ONE)
    if low:one.update(fallback=0,residual_sha="1"*64,full_nn="b"*64)
    return group,base,one


class Review(unittest.TestCase):
    def test_both_stages(self):
        for low in [False,True]:
            group,b,o=make(low)
            for arms in [ALL,ARMS]:
                self.assertEqual(sum(v["low"] for v in check({a:group[a] for a in arms},b,o).values()),low*len(arms))

    def test_high_control(self):
        group,b,o=make(False)
        group[ARMS[-1]]["order"].reverse()
        with self.assertRaises(AssertionError):check(group,b,o)
        group,b,o=make(False)
        group[ARMS[0]]["self_count"]=0
        with self.assertRaises(AssertionError):check(group,b,o)

    def test_exact_sources(self):
        for a,k,v in [(ARMS[-1],"base_neighbors_sha","a"*64),(ARMS[0],"self_count",1),
                      (CHECK[0],"order",[]),(CHECK[1],"residual_sha","8"*64),
                      (ARMS[1],"mutual",1),(ARMS[-2],"unique",4),(ARMS[2],"fallback",577),
                      (ARMS[0],"position_hash_full",None),(ARMS[-2],"boundary_ties",0),
                      (ARMS[0],"role",None),(ARMS[-2],"score",0.0)]:
            group,b,o=make()
            group[a][k]=v
            with self.assertRaises(AssertionError):check(group,b,o)

    def test_permutation(self):
        group,b,o=make()
        group[ARMS[-2]]["self_count"]=23
        self.assertEqual(check(group,b,o)[ARMS[-2]]["self_count"],23)
        group[ARMS[-2]]["shift"]=False
        with self.assertRaises(AssertionError):check(group,b,o)

    def test_factorials(self):
        pairs,same,facts=design()
        self.assertEqual(len(set(pairs)),58)
        self.assertEqual(len(set(same)),28)
        for a,b,c,d in facts.values():
            for x,y in [(a,b),(a,c),(b,d),(c,d)]:
                self.assertTrue((x,y) in same or (y,x) in same)
