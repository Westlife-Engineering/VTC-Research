"""Rank only on U, retain physical coordinates, prove aliases are input-specific."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_isolate as gen, inc_isolate_check as check, inc_isolate_vision as vi
from e002.runlog import tensor_digest


def geometry():
    rng=np.random.default_rng(42)
    g=rng.random(576).astype(np.float32)*.3
    d=g+rng.random(576)*.5
    return dict(dev16=d.tolist(),dev24=rng.random(576).tolist(),cos16=(1-g).tolist())


class TestIsolateReadout(unittest.TestCase):
    def test_exclusion_before_ranking(self):
        x=geometry()
        for n in range(1,18):
            _,u=vi._regions(list(range(n)),list(range(18,18+n)))
            a=check.rank(x,u)
            self.assertEqual(a,gen.restricted(x,u))
            y={k:list(v) for k,v in x.items()}
            for i in set(range(576))-set(u):
                y["dev16"][i]=y["dev24"][i]=2.
                y["cos16"][i]=-1.
            self.assertEqual(gen.restricted(y,u),a)
            self.assertEqual(check.rank(y,u),a)
            self.assertFalse(set(a[0])-set(u))

    def test_ties_and_bad_lists(self):
        x={k:[.5]*576 for k in geometry()}
        _,u=vi._regions([4,6],[9,11])
        self.assertEqual(check.rank(x,u),gen.restricted(x,u))
        self.assertEqual(check.rank(x,u),(u[:12],.5))
        for invalid in (u[:8],u+u,u[::-1]):
            with self.assertRaises((AssertionError,ValueError)):
                check.rank(x,invalid)

    def test_rows(self):
        ref={"z":torch.arange(576.).reshape(576,1)}
        arms={k:{"z":ref["z"]+i*1000} for i,k in enumerate(vi.ARMS)}
        _,u=vi._regions([4,6],[9,11])
        geo=geometry()
        cells,g=check.gain.geometry(geo)
        stand={"all28":(None,None,None,torch.tensor(cells["all28"]))}
        with patch.object(gen.gain,"native_layouts",return_value=(stand,g,geo)) as wrapped:
            for ad in (False,True):
                rows=list(gen.layouts(ad,ref,arms,u))
                self.assertEqual(len(rows),6 if ad else 12)
                for arm,route,r,ri,v,qi,score,delta in rows:
                    self.assertTrue(torch.equal(v,arms["a" if arm=="00" else arm]["z"][qi]))
                    if route=="all28":
                        self.assertEqual(geo,delta)
                        self.assertEqual(ri.tolist(),check.gain.POOL)
                        self.assertEqual((qi.tolist(),score),(cells["all28"],g) if arm=="00" else check.rank(geo,u))
                    else:
                        self.assertTrue(torch.equal(r,ref["z"]))
                        self.assertEqual(qi.tolist(),check.gain.ALL if arm=="00" else u)
                        self.assertIsNone(delta)
                        if ad:
                            self.assertIsNone(score)
            self.assertEqual(wrapped.call_count,6)

    def test_text_endpoint_stays_at_full_grid(self):
        text=51
        cells=[j*2 for j in range(150)]
        for ad in (False,True):
            start=17+(676 if ad else 576)
            end=(200 if ad else 48)+text-1
            native=dict(text_tokens=text,query_index="all")
            with patch.object(check.gain,"layout",return_value=(native,"template","hash",end)):
                info,_,pos,m=check.packet(None,ad,{"body":"x"},check.gain.ALL,cells)
                self.assertEqual(info["query_index"],[start+x for x in cells])
                self.assertEqual(info["length"],text+576+len(cells))
                self.assertEqual(m,end)
                full=check.positions(check.gain.ALL,check.gain.ALL,text,ad)
                keep=list(range(593))+[593+i for i in cells]+list(range(1169,full.shape[-1]))
                self.assertEqual(pos,tensor_digest(full[:,:,keep]))
