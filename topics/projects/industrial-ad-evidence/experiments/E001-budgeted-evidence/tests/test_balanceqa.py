import unittest
from collections import Counter
import numpy as np
from balanceqa.design import NUTS,PAIRS,NUMBERS,WORDS,parse,job,works
from balanceqa.evaluate import assign,category,contrasts,infer,decode_one
from balanceqa.freeze import change
from balanceqa.actions import actions,null
from balanceqa.score import outcomes,both


class Balancing(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(change(["1_additional_nut","1_missing_washer"]),1)
        self.assertEqual(change(["2_missing_nuts","2_additional_washers"]),-2)
        with self.assertRaises(ValueError):
            change(["1_missing_nut","1_additional_nut"])

    def test_pairing(self):
        self.assertEqual(len(PAIRS),12)
        self.assertEqual(NUMBERS,tuple((NUTS[i],NUTS[j]) for i,j in PAIRS))
        for a in NUTS:
            self.assertEqual(Counter(category(a,b) for b in NUTS if b!=a),
                             Counter(["fits","same","unequal"]))

    def test_executable(self):
        for a,b in NUMBERS:
            self.assertEqual(works(a,b,job(a,b)),a+b==4)
            actions=[f"{d} {n}" for d in ("first","second") for n in range(6)]
            ok=[s for s in actions if works(a,b,s)]
            self.assertEqual(ok,[job(a,b)] if a+b==4 else [])
            if ok:
                self.assertFalse(works(b,a,ok[0]))

    def test_parse(self):
        self.assertEqual(parse(" First  2. ","plan"),"first 2")
        for s in ("first -1","yes","1","First 2 extra","First 2 Second 2"):
            self.assertFalse(parse(s,"plan"))
        self.assertEqual(parse(" No. ","plan"),"no")
        self.assertEqual(parse(" 2.","count"),"2")
        self.assertFalse(parse("First 1","more"))

    def test_assignment(self):
        self.assertEqual(assign(np.eye(4)),NUTS)
        self.assertEqual(assign(np.ones((4,4))),[None]*4)
        for c in NUTS:
            d=decode_one([dict(raw=str(n),scores=[float(w==str(n)) for w in WORDS]) for n in (c,4-c)])
            for key in ("nut","washer","both","score"):
                self.assertEqual(d[key],c)
        self.assertEqual(decode_one([dict(raw="2",scores=[0]*len(WORDS))]*2)["score"],None)

    def test_additive(self):
        z={(i,j):dict(category=category(a,b),gap=3*i-j+4) for (i,j),(a,b) in zip(PAIRS,NUMBERS)}
        self.assertEqual(contrasts(z)["tie"],1)
        for x in z.values():
            x["gap"]+=.01*(x["category"]=="fits")
        self.assertEqual(contrasts(z)["strict"],1)

    def test_assignment_null(self):
        all_rows,conditional=null("test",[(NUTS,NUTS)]*6)
        self.assertEqual((all_rows["assignments"],all_rows["mean"],all_rows["ge"]),(24**6,6.,1))
        self.assertEqual((conditional["assignments"],conditional["mean"],conditional["ge"]),(4**6,12.,1))

    def test_constant_action(self):
        group={k:"first 2" for k in NUMBERS}
        rows=actions("test",[group])
        self.assertEqual([r["executed"] for r in rows],[1,0,1,0])
        self.assertEqual([r["n"] for r in rows],[12,2,2,8])

    def test_gold(self):
        z={(i,j):infer(a,b,a,b) for (i,j),(a,b) in zip(PAIRS,NUMBERS)}
        r=outcomes("truth",[z])[0]
        self.assertEqual((r["complete"],r["affirm"],r["action"]),(12,4,4))
        self.assertEqual(both("truth",[z])["fit_both"],2)
        self.assertEqual(both("truth",[z])["complete_triple"],4)
        bad=infer(0,4,None,4)
        self.assertFalse(bad["can"] or bad["complete"] or bad["valid"])


if __name__=="__main__":
    unittest.main()
