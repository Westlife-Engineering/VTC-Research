import unittest
from itertools import combinations
import numpy as np

import spread_gate as s


def small(n):
    return np.random.default_rng(66).integers(0,1024,(n,4,576)).astype(np.float32)/2048.


class SpreadGate(unittest.TestCase):
    def test_fit(self):
        for n in (12,32):
            x=small(n)
            fits=s.fit(x)
            for b in s.BACKGROUNDS:
                y=s.ag.pools(x,fits["ratio"])["r60_"+b]
                raw=np.median([abs(u-v) for u,v in combinations(y,2)])/np.sqrt(2.)
                self.assertEqual(raw,fits["rules"][b]["pair"]["spread"])
                self.assertEqual(fits["rules"][b]["mad"]["cut"],s.ag.fit(x)["arms"]["r60_"+b]["cut"])

    def test_distinct_inputs(self):
        raw=small(12)
        normal={k:raw.copy() for k in s.BANKS}
        for j,k in enumerate(s.BANKS):normal[k][:,1:]*=1.+j/4
        fits={k:s.fit(v) for k,v in normal.items()}
        x={k:v[0] for k,v in normal.items()}
        scores=s.scores(x,fits)
        self.assertEqual(len(scores),12)
        for (k,b,m),(h,y,t) in scores.items():
            self.assertEqual(y,s.ag.pools(x[k][None],fits[k]["ratio"])["r60_"+b][0])
            self.assertEqual(h,y>=t)
            self.assertEqual(t,fits[k]["rules"][b][m]["cut"])
            self.assertEqual(y,scores[k,b,"pair"][1])
        self.assertNotEqual(scores["whole","uen","pair"][1],scores["typical","uen","pair"][1])
        self.assertEqual(len(s.ARMS),8)
        self.assertFalse(set(s.ARMS)&set(s.WITNESS.values()))

    def test_degenerate(self):
        with self.assertRaises(AssertionError):s.fit(np.zeros((12,4,576),np.float32))
        x=small(32)
        bad=x.copy();bad[1,1,1]=np.nan
        with self.assertRaises(ValueError):s.fit(bad)

    def test_switch(self):
        x=small(12)
        f={k:s.fit(x) for k in s.BANKS}
        d={k:x[0] for k in s.BANKS}
        t=s.scores(d,f)["typical","uen","mad"][1]
        f["typical"]["rules"]["uen"]["mad"]["cut"]=t
        f["typical"]["rules"]["uen"]["pair"]["cut"]=np.nextafter(t,np.inf)
        y=s.scores(d,f)
        self.assertTrue(y["typical","uen","mad"][0])
        self.assertFalse(y["typical","uen","pair"][0])


if __name__=="__main__":unittest.main()
