"""Synthetic witnesses for accidental reuse of the wrong center or high-branch evidence."""
import unittest

import centered_verify as v
from arm_checks import VISUAL,EVIDENCE
from stage_centered import design


def fixture(low):
    row=dict.fromkeys(set((*VISUAL,*EVIDENCE,*v.PATH)),"ok")
    row.update(id="x",arm=v.PARENT,branch="L" if low else "H",action=v.LOW if low else "j12_joint")
    a,b,c=v.ARMS
    desc=dict(n=12,norm=.42,r36_product="a"*64,r36_offset="b"*64)
    data={}
    for i,arm in enumerate([v.CHECK,*v.ARMS]):
        r=dict(row,arm=arm)
        data[arm]=r
        if low:
            r["residual_sha"]=str(i)*64
            if arm!=v.CHECK:
                r.update(source=arm,fallback=0,center_rows=576 if arm==a else 6912,center_norm=.42,
                         center_sha=desc.get(arm,"c"*64))
    return data,row,desc


class CenteredWitness(unittest.TestCase):
    def test_no_high_movement(self):
        data,row,desc=fixture(False)
        self.assertFalse(v.check(data,row,None))
        for key in ["score","signals","order","merger_sha","center_sha","fallback"]:
            edited=dict(data)
            edited[v.ARMS[-1]]=dict(edited[v.ARMS[-1]],**{key:"bad"})
            with self.assertRaises(AssertionError):
                v.check(edited,row,desc)

    def test_low_sources(self):
        data,row,desc=fixture(True)
        self.assertTrue(v.check(data,row,desc))
        for key,x in (("center_sha","a"*64),("fallback",577),("source","other"),
                      ("center_rows",576),("center_norm",.52)):
            edited=dict(data)
            edited[v.ARMS[-1]]=dict(edited[v.ARMS[-1]],**{key:x})
            with self.assertRaises(AssertionError):
                v.check(edited,row,desc)

    def test_only_identical_outputs(self):
        data,row,desc=fixture(True)
        data[v.ARMS[0]]["residual_sha"]=data[v.ARMS[1]]["residual_sha"]
        data[v.ARMS[0]]["order"]="bad"
        with self.assertRaises(AssertionError):
            v.check(data,row,desc)

    def test_all_mechanistic_pairs(self):
        pairs,branch=design()
        self.assertTrue(len(set(branch))==len(branch)==15)
        self.assertTrue(len(set(pairs))==len(pairs)==33)
        self.assertTrue(set(branch)<=set(pairs))
        for a in v.ARMS:
            self.assertIn((a,v.PARENT),branch)
            self.assertIn((a,"r27_zero"),branch)


if __name__=="__main__":unittest.main()
