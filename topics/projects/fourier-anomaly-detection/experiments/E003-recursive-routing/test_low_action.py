from unittest import TestCase
from itertools import product
from binary_inputs import copy_action,SOURCE,HIGH,LOW
from low_action import ARMS,which,LOWS,HIGHS,dispatch


class LowActionTest(TestCase):
    def test_complete(self):
        self.assertEqual(len(ARMS),12)
        for b in "ps":
            names=[which(b,l,h) for l,h in product(LOWS,HIGHS)]
            self.assertEqual(len(set(names)),8)
            self.assertEqual(set(names)-set(ARMS),{f"b6_{b}_bin",f"g7_{b}_rank"})

    def test_action(self):
        for p,s in product((True,False),repeat=2):
            flags=dict(p=p,s=s)
            for name,high,action in dispatch(flags):
                _,b,l,h=name.split("_")
                self.assertEqual(high,flags[b])
                self.assertEqual(action,HIGHS[h] if high else LOWS[l])
        for bad in ({"p":True},{"p":1,"s":False},{"p":False,"s":True,"m":False}):
            with self.assertRaises(ValueError):
                dispatch(bad)

    def test_exact(self):
        origin={k:str(j) for j,k in enumerate(SOURCE)}
        anchor=dict(origin,action=HIGH,arm=HIGH,branch="single")
        new=copy_action(anchor,"test",True,HIGH)
        self.assertTrue(all(new[k]==v for k,v in origin.items()))
        self.assertEqual((anchor["arm"],anchor["branch"]),(HIGH,"single"))
        self.assertEqual(new["branch"],"H")
        with self.assertRaises(ValueError):
            copy_action(anchor,"test",False,LOW)
        with self.assertRaises(ValueError):
            copy_action(anchor,"test",True,HIGH,dict(risk=float("nan")))
        with self.assertRaises(ValueError):
            which("m","fg","ub")
