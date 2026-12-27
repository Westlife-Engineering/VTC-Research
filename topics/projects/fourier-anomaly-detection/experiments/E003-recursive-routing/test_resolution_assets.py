"""No GPU or query outputs needed. Distinct identities, shape accounting and conditions."""
import unittest
from pathlib import Path
from unittest.mock import patch
import resolution_assets as res


class ResolutionAssets(unittest.TestCase):
    def setUp(self):
        self.pool={res.SHORTLIST[0]:[0]*12,res.SHORTLIST[1]:[0]*32,
                   **{"VisA/example"+str(i):[0]*32 for i in range(25)}}
        self.trial=dict(stage=res.BANK,size=616,round="R122",arms=["bank616"],samples=["support"],
                        k=0,cache_run=None,write_cache=False,audit=True,decision=res.DOC,requires=["V00","R00a1"],
                        level="trial",bank_products=sorted(res.SHORTLIST),code=res.CODES,max_workers=2,
                        reserve_bytes=500_000_000,probe=None,scheme="typical_MAD_22")

    def test_pool(self):
        t=res.sets(self.pool,"trial")
        r=res.sets(self.pool,"rest")
        self.assertEqual((sum(len(self.pool[i]) for i in t),sum(len(self.pool[i]) for i in r)),(44,800))
        self.assertFalse(set(r)&set(t))
        self.assertEqual(set(r+t),set(self.pool))
        self.assertEqual(sum(res.ITEM_BYTES.values()),484*(3584+1280*3)*2)
        self.assertEqual(len({str(f) for i in r+t for f in res.files(Path("/tmp"),i)}),54)
        for i in ("VisA/../escape","VisA/.","/tmp","tmp/x","MVTec/"):
            with self.assertRaises(AssertionError):
                res.files(Path("/tmp"),i)
        self.pool[res.SHORTLIST[0]].append(0)
        with self.assertRaises(AssertionError):
            res.sets(self.pool,"trial")

    @patch.object(res,"rows",return_value=[])
    def test_lock(self,_):
        with patch.object(res,"grouped",return_value=self.pool):
            self.assertEqual(res.validate(self.trial),sorted(res.SHORTLIST))
            for changes in (dict(size=672),dict(cache_run="R01"),dict(write_cache=True),dict(audit=False),
                            dict(max_workers=3),dict(reserve_bytes=100_000_000),dict(probe="B122s"),
                            dict(bank_products=[res.SHORTLIST[0]]),dict(samples=["calibration"]),
                            dict(requires=["V00"]),dict(code=[]),dict(k=192)):
                with self.subTest(changes=changes),self.assertRaises(AssertionError):
                    res.validate(dict(self.trial,**changes))


if __name__=="__main__":
    unittest.main()
