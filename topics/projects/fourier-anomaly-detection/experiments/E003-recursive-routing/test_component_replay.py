from io import BytesIO
from itertools import product
import json
import unittest

import component_replay as cr
from gate_replay import old
from stage_components import comparisons


def stream(samples):
    return BytesIO(b"".join((json.dumps(dict(id=sid,arm=a))+"\n").encode() for sid,a in samples))


class TestReplay(unittest.TestCase):
    def test_low_paths(self):
        for mode in cr.cells("p"):
            self.assertEqual(cr.dispatch("L",old.LOW_FIXED,mode),("lf",old.LOW_FIXED))
            self.assertEqual(cr.dispatch("L",old.LOW_LINEAR,mode)[0],
                             {"00":"original","10":"rc","01":"schedule","11":"lf"}[mode[:2]])

    def test_high_paths(self):
        for mode in cr.cells("p"):
            self.assertEqual(cr.dispatch("B",old.SIDE,mode),("original",old.SIDE))
            for winner in (old.UP_BASE,old.UP_RANK):
                pair=("ub",old.UP_BASE) if mode[-1]=="1" else ("original",winner)
                self.assertEqual(cr.dispatch("U",winner,mode),pair)

    def test_wrong_paths(self):
        for branch,action,mode in (("B",old.UP_RANK,"000"),("U",old.SIDE,"111"),
                                   ("L",old.UP_BASE,"101"),("L",old.LOW_LINEAR,"10")):
            with self.assertRaises((ValueError,AssertionError,RuntimeError)):
                cr.dispatch(branch,action,mode)

    def test_design(self):
        pairs,facts=comparisons()
        self.assertEqual(len(facts),8)
        self.assertEqual(len(set(cr.ARMS)),6)
        for k in cr.g.PARENTS:
            cells=cr.cells(k)
            self.assertEqual(set(cells),{"".join(x) for x in product("01",repeat=3)})
            self.assertEqual(len(set(cells.values())),8)
            self.assertTrue((f"b6_{k}_bin",cells["111"]) in pairs)
            self.assertEqual(facts[k+"_low_cover_schedule_at_1"],[cells[q] for q in ("001","101","011","111")])
            self.assertEqual(facts[k+"_low_high_cover_at_0"],[cells[q] for q in ("000","100","001","101")])

    def test_shard_order(self):
        arms=["p","q"]
        index=cr.indexed([stream(product("ac",arms)),stream(product("db",arms))],arms)
        for sid in "bcad":
            x=cr.consume(index,sid,arms)
            self.assertEqual([r["id"] for r in x.values()],[sid,sid])
        self.assertFalse(index)

    def test_bad_source(self):
        for rows in [[("a","p")],[("a","p"),("b","q")],[("a","p"),("a","q")]*2]:
            with self.assertRaises((ValueError,AssertionError,RuntimeError)):
                arms=["p","q"]
                index=cr.indexed([stream(rows)],arms)
                cr.consume(index,"a",arms)

    def test_collapsed_needs_real_base(self):
        keys=set(cr.sw.INPUT+cr.g.READOUT+("order","signals","maps_sha"))
        x=dict.fromkeys(keys,None)
        x.update(id="1",k=192,order=list(range(192)),selected=list(range(192)),
                 branch="U",action=old.UP_RANK,arm="sp_rc",readout_arm="sp_rc",
                 base=cr.g.P61,intervention="rc",collapsed=True,dual=False,local_used=False,
                 steps=192,x=0,residual_cover=False,residual_distance=False,residual_used=False,
                 weight=8,schedule="fixed",yes=1.,no=2.,score=-1.)
        prior=dict(x,arm=cr.g.P61,x=2)
        args=x,prior,"rc",{old.UP_BASE:dict(x)},{"sp_rc":x}
        cr.verify_cut(*args)
        args[3][old.UP_BASE]["order"]=x["order"][::-1]
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            cr.verify_cut(*args)


if __name__=="__main__":unittest.main()
