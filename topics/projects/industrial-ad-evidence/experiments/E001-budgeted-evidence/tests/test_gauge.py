"""Controlled checks independent of models and of any ground-truth files."""
import unittest
import numpy as np
from PIL import Image

from gauge.panel import answers
from gauge.inner import ALL,targets
from gauge.score import regime,side,numeral
from gauge.remap import addresses,mapping,kernels,rescale,weights
from gauge.remap_score import pairs
from unprompted.fresh_score import change


class Gauge(unittest.TestCase):
    def test_undecidable_is_neither_right_nor_wrong(self):
        r = dict(lo=.30,hi=.40,sides=answers(.30,.40))
        self.assertEqual(targets(r),[1,-1,0,0,0])
        self.assertEqual(answers(.48,.52),[1,-1,0])
        y = np.array([targets(r),targets(r)])
        p = np.array([[1,1,0,0,1],[1,-1,1,0,0]])
        s = regime(p,y)
        self.assertEqual((s["center"],s["stay"],s["switch"]),(1,4,2))
        self.assertEqual((s["switch_hit"],s["switch_both"],s["stay_both"]),(2,1,1))
        self.assertEqual(s["complete"],0)

    def test_conservative(self):
        def row(s):
            return dict(raw=s,stop="eos")
        self.assertEqual(side("tile",row("To the right of the line.")),1)
        self.assertEqual(side("tile",row("40% left of center.")),-6)
        self.assertEqual(side("tile",row("right and left")),-2)
        self.assertEqual(side("capsule",row("upper half")),0)
        self.assertEqual(numeral(row("25."),1),75)
        self.assertIsNone(numeral(row("25%"),1))
        self.assertIsNone(numeral(row("101"),0))

    def test_mapping_and_coverage(self):
        grid = np.linspace(0,1,1000)
        for k in ALL:
            self.assertAlmostEqual(mapping(k/100,k),.5)
            self.assertTrue(np.allclose(mapping(mapping(grid,k),k,True),grid))
            a = weights(k)
            self.assertTrue(np.all(a>=0) and np.all(a.sum(0)>0))
            for axis in ("x","y"):
                W = kernels(axis,k)
                self.assertTrue(np.allclose(W.sum(1),1))
                ix = addresses(axis,k)
                self.assertEqual(ix.shape,(49,))
                self.assertTrue(np.all((0<=ix)&(ix<196)))
                position = ix.reshape(7,7)
                self.assertTrue(np.all(np.diff(position%14,axis=1)>=0))
                self.assertTrue(np.all(np.diff(position//14,axis=0)>=0))
        x = np.arange(196)
        self.assertTrue(np.allclose(kernels("y",50)@x,x.reshape(7,2,7,2).mean((1,3)).ravel()))
        self.assertTrue(np.array_equal(addresses("y",50),x.reshape(14,14)[::2,::2].ravel()))

    def test_pixels(self):
        for k in ALL:
            for a in ("x","y"):
                m = np.indices((392,392))[int(a=="x")] < 392*k/100
                im = Image.fromarray(np.repeat((m*200).astype("uint8")[:,:,None],3,axis=2))
                y = np.asarray(rescale(im,a,k))[:,:,0]
                y = y if a=="x" else y.T
                self.assertEqual(y[:,:193].min(),200)
                self.assertEqual(y[:,199:].max(),0)

    def test_pairs_and_gain(self):
        rows = [(dict(category="tile",kind=k),) for k in (0,0,1)]
        y = np.array([[0,0,1,0,-1],[1,0,0,0,-1],[1,0,0,0,-1]])
        self.assertEqual(pairs(rows,y,y)["both_right"],1)
        self.assertEqual(pairs(rows,1-y,y)["both_wrong"],1)
        stats = change(np.array([1,1,1,-1]),np.array([-1,-1,0,0]),np.array([1,0,1,0]))
        self.assertEqual((stats["new"],stats["wrong_to_right"],stats["extra_wrong"],stats["loss"]),(1,1,1,1))
