import unittest

import torch

from e002 import inc_pad as pad, inc_window_tail as tail
from tests.test_inc_window_tail import dense, fixture, IDS


class Padded(unittest.TestCase):
    def setUp(self):
        self.host, self.px = fixture()
        self.state = tail.begin(self.host, self.px)
        self.full = dense(self.px)
        self.ref = dict(h31=self.full["h31"]*0, h24=self.full["h24"]+1)

    def test_equal_including_mask_and_dummies(self):
        for selected in (IDS[:12], list(range(0,24,4))+list(range(96,120,4)),
                         [i//4*24+i%4 for i in range(12)]):
            cells = torch.tensor(selected)
            stock = tail.candidates(self.host,self.state,cells,self.ref["h31"])
            new = pad.witnessed(self.host,self.state,cells,self.ref,True)
            self.assertEqual(new.info["traces"]["local"],[768]*7)
            self.assertEqual(new.info["traces"]["filler"],[768]*7)
            self.assertEqual(new.info["padded"]+len(new.local.rows),768)
            self.assertTrue(torch.equal(new.support,stock.support))
            self.assertTrue(torch.equal(new.sparse,stock.sparse))
            self.assertTrue(torch.equal(pad.supported(self.host,self.state,cells,self.ref),stock.support))
            control,check=tail.audit(self.host,self.state,new,self.full)
            self.assertEqual(check["h31"]["changed"],0)
            self.assertTrue(torch.equal(control,self.full["z"][cells]))

    def test_only_reuse_matching_rows(self):
        rows={"original":"a","control":"a","sparse":"c","support":"d"}
        hist={"rows":dict(rows,support="e")}
        self.assertEqual(pad.origin(rows,hist),dict(original="original",control="original",
                                                     sparse="prior-sparse",support="support"))
        self.assertEqual(pad.origin(rows,{}),dict(original="original",control="original",
                                                   sparse="sparse",support="support"))

    def test_padding_does_not_hide_real_drift(self):
        self.host.vi.blocks[30].drift=True
        new = pad.witnessed(self.host,self.state,torch.tensor(IDS[:12]),self.ref,True)
        _,check=tail.audit(self.host,self.state,new,self.full)
        self.assertGreater(check["h31"]["changed"],0)
