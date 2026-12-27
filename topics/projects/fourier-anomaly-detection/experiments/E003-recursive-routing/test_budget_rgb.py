"""Coverage of the TA07 static comparator and the R123 policy-to-trace mapping."""
from unittest import TestCase,main
from unittest.mock import patch

import timing_budget_evidence as t
import budget_rgb_verify as v
from control import digest


class StaticComparator(TestCase):
    def identity(self,short):
        product="MVTec/toothbrush" if short else "VisA/candle"
        n=12 if short else 16
        ids=list(range(n))
        sig="d"*64
        meta=dict(product=product,base="ag",indices=ids,distribution_indices=ids,
                  selected_ids_sha=sig,distribution_ids_sha=sig,pinned=True,original_n=12 if short else 32,
                  resident_bytes=n*(t.MERGER+4),tensor_bytes=n*t.MERGER,statistic_bytes=n*4,
                  merger_sha="3"*64,loo_sha="a"*64)
        row=dict(arm=t.SMALL,action="ag",branch="single",k=192,steps=192,x=None,reduced=True,search_reused=False,
                 search_n=n,risk_n=n,risk_reduced=not short,search_reduced=not short,bank_signature=digest(meta),
                 resident_bytes=meta["resident_bytes"],bank_bytes=meta["tensor_bytes"],r=.25,original_r=.25)
        with patch.object(t,"orders",return_value={product:(ids,sig)}):
            t.check_request(row,meta,product=product)
            for trial in [dict(r=.30),dict(risk_n=n+1),dict(search_n=8),dict(risk_reduced=short),
                          dict(bank_bytes=0),dict(search_reused=True),dict(bank_signature="e"*64),dict(order=[])]:
                with self.assertRaises(AssertionError):
                    t.check_request(dict(row,**trial),meta,product=product)
            for trial in [dict(original_n=16),dict(distribution_indices=ids[::-1]),dict(pinned=False),
                          dict(indices=ids[:-1]),dict(statistic_bytes=0),dict(distribution_ids_sha="a"*64)]:
                with self.assertRaises(AssertionError):
                    t.check_library(t.SMALL,product,dict(meta,**trial))

    def test_toothbrush(self):
        self.identity(True)

    def test_reduced(self):
        self.identity(False)

    def test_source(self):
        for b,expected in [("H",("b109_Hnormal","b109_H72","b109_H72","r94_11","b109_Lnormal")),
                           ("L",("b109_Hnormal","b109_L72","r94_11","b109_L72","b109_Lnormal"))]:
            self.assertEqual(tuple(v.target(a,b) for a in v.ARMS),expected)
            self.assertEqual(sorted(v.expected_k(a,b) for a in v.ARMS),[72,72,84,180,192])


if __name__=="__main__":
    main()
