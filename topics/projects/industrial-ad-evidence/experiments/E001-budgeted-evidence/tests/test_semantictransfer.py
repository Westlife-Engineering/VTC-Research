"""Reconstruct spatial partitions without semanticbudget.spans, then check score semantics."""
import csv
import sys
import unittest

import numpy as np
import torch

from common import OUT,save,parent_file
from handbook.panel import CHAPTERS
from scorecard import parents,read,table
from semanticbudget.joint import pool
from semanticbudget.layout import MASKS
from semantictransfer.design import KEYS,anchors,prompts
from semantictransfer.score import contrast,decode,tables,pairs,spatial,targets


class Transfer(unittest.TestCase):
    def test_partition(self):
        x = torch.arange(576*3).reshape(24,24,3).half()
        for levels in (np.full(36,2),np.ones(36,int),*MASKS[:4]):
            v = pool(x.flatten(0,1),levels)
            ix = anchors(levels)
            expected,rows = [],[]
            for i in range(24):
                for j in range(24):
                    side = 4 >> int(levels[i//4*6+j//4])
                    if i%side or j%side:
                        continue
                    expected.append(24*i+j)
                    rows.append(x[i:i+side,j:j+side].float().mean((0,1)).half())
            self.assertEqual(ix,expected)
            self.assertTrue(torch.equal(v,torch.stack(rows)))
            self.assertEqual(len(ix),576 if min(levels)==2 else 144)

    def test_whole_boxes(self):
        b = dict(width=100,height=200,gt_boxes=[[0,100,50,150],[20,120,45,190]])
        self.assertEqual(targets(b,"whole"),{"x":0,"y":1})
        self.assertEqual(targets(b,"center"),{"x":0,"y":1})
        b["gt_boxes"].append([80,80,90,155])
        self.assertEqual(targets(b,"whole"),{})
        self.assertEqual(targets(b,"center"),{})
        b["gt_boxes"] = [[0,15,80,45]]
        self.assertEqual(targets(b,"whole"),{"y":0})
        self.assertEqual(targets(b,"center"),{"x":0,"y":0})

    def test_prompts(self):
        book = {t:dict(sentence="Description of "+t+".") for q in CHAPTERS.values() for t in q}
        for c in CHAPTERS:
            p = prompts(c,book)
            for k in ("x","y","kind"):
                q,r = (p[k+str(j)].splitlines() for j in (0,1))
                self.assertEqual((q[0],q[-1],q[1][3:],q[2][3:]),(r[0],r[-1],r[2][3:],r[1][3:]))

    def test_offset(self):
        def data(d):
            z = {}
            for key in KEYS:
                j = int(key[-1])
                z[key] = dict(scores=[0,d] if j else [d,0],tokens=[32+j,151645],stop="eos",raw="AB"[j])
            return decode(z)
        v = np.zeros((6,6),int)
        v[0,0] = v[3,1] = 2
        x,y = [dict(c="grid",kind=0,by=dict(test=dict(answers=data(d),fine=0.,layout=v))) for d in (5,2)]
        items = [(x,"x",0),(y,"x",1),(x,"y",0)]
        idx = pairs(items)
        self.assertEqual(idx.tolist(),[[0,1]])
        _,score = contrast(items,"test",idx)
        self.assertEqual((score["direction"],score["matched_dir"],score["four"],score["both"]),(1,1,0,2))
        s = spatial(items,"test")
        self.assertEqual((s["votes"],s["vote_tie"],s["vote_acc"]),(1,1,.5))


def replay(source):
    raw = read(source)
    out,summary = tables(raw["inputs"])
    assert raw==summary
    for name,rows in out.items():
        file = name+".csv"
        table(file,rows)
        assert (OUT/file).read_bytes()==parent_file(source,file).read_bytes()
        with (OUT/file).open() as f:
            assert len(list(csv.DictReader(f)))==len(rows)
    return {name:len(rows) for name,rows in out.items()}


if __name__=="__main__":
    result = unittest.main(argv=sys.argv[:1],exit=False).result
    assert result.wasSuccessful()
    out = replay(parents()[-1]) if sys.argv[1:]==["replay"] else {}
    save("summary.json",dict(tests=result.testsRun,replayed=out))
