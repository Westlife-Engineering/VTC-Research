import itertools
import unittest
import numpy as np
from reexpand.allocation import exact_m,gates,signals
from reexpand.stage import Route
from reexpand.audit import account
from scale.score import alerts


class Assign(unittest.TestCase):
    def test_random_including_normal(self):
        # Two score variants per item, including ties and unchanging items.
        neg=np.array([[0,2],[1,0],[3,2],[1,1]])
        pos=np.array([[2,0],[4,2]])
        n=8
        for size in (1,2,3,4):
            exact=exact_m(n,neg,pos,size)
            for k in range(n+1):
                values=[]
                for group in itertools.combinations(range(n),k):
                    take=np.isin(np.arange(n),group).astype(int)
                    y=neg[np.arange(len(neg)),take[:4]]
                    pick=take[4:6]
                    x=pos[np.arange(2),pick]
                    z=alerts(x[:,None]>y,size)
                    values.append(np.eye(2)[pick]*z[:,None])
                np.testing.assert_allclose(exact[k],np.mean(values,axis=0))

    def test_quota_and_online(self):
        x=np.zeros((45,784))
        x[:,0]=np.arange(45)
        a=signals(x)
        self.assertTrue((a["gap"]==np.arange(45)).all())
        ids=[str(i) for i in range(len(x))]
        sel=slice(16,39)
        rules=gates(a,sel,ids)
        for key,(mask,cut) in rules.items():
            if key.startswith("quota"):
                self.assertEqual(mask.sum(),23*int(key.split(".")[-1])//16)
                self.assertFalse(mask[:16].any() or mask[39:].any())
        self.assertEqual(rules["online.maxHigh.4"][1],12)
        np.testing.assert_array_equal(rules["online.maxHigh.4"][0],np.arange(45)>12)
        self.assertFalse(rules["online.areaHigh.4"][0].any())
        # Altering every other query cannot change the selected example.
        y=x.copy()
        y[17:]+=np.arange(len(y)-17)[:,None]*1.e5
        revised=gates(signals(y),sel,ids)
        for k in rules:
            if k.startswith("online"):
                self.assertEqual(rules[k][0][16],revised[k][0][16])
                self.assertEqual(rules[k][1],revised[k][1])

    def test_work(self):
        r=Route(784,11,3,11,98)
        cost=dict(side=784,queries=3136,called=False,size=8,tile=4,flag=True,
                  rounds=2,work=338,early=3136*32,lookup=8*3136*(338+64),
                  layer_positions=r.depth_cost,attention_pairs=r.attention_cost)
        v=account(cost,r)
        self.assertEqual(v["dots"],cost["lookup"]+cost["early"])
        self.assertFalse(v["fallback_full"])
        with self.assertRaises(AssertionError):
            account(cost|dict(early=0),r)


if __name__=="__main__":
    unittest.main()
