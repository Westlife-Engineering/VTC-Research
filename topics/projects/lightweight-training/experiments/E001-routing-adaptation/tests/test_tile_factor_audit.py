from collections import defaultdict
from copy import deepcopy
import unittest
from lt import tile_factor_audit as audit, reference_factor_audit as ref
from lt.score_io import FIELDS
from lt.host import slot_info
from lt.learn import inputs
from test_tile_factor import spec,fixture
from test_reference_factor_audit import answer


class TestTileAudit(unittest.TestCase):
    def test_saved_trace(self):
        import json
        t=dict(roles=audit.z3.ROLES,reference={"side":448},language_grid=[16,16])
        self.assertEqual(audit.saved_trace(t),json.loads(json.dumps(t)))
        with self.assertRaisesRegex(ValueError,"factor order"):
            audit.saved_trace(dict(t,roles=t["roles"][::-1]))

    def test_profiles(self):
        q=fixture()
        locks=defaultdict(dict)
        for ad,m in (("m512",False),("e1_map",True)):
            c=spec(m)
            for name in c["routes"]:
                v=inputs(q,name,64,c)
                if m: v[-1]["adapted"]=v[-1]["z"]
                t=dict(slots=slot_info(v),positions=[name[-3]]*len(FIELDS))
                audit.add_layout(locks,deepcopy(t),"id",ad,name[-3:],False)
                if m:
                    t["slots"][-1]["extra_sha256"]="0"*64
                    with self.assertRaisesRegex(ValueError,"profile"):
                        audit.add_layout(locks,deepcopy(t),"id",ad,name[-3:],False)
        self.assertEqual(len(locks["value"]),4)
        self.assertEqual(len(locks["fields"]),2)

    def test_contrasts(self):
        rows=[dict(visibility="visible",view_id=i,category=str(i%4)) for i in range(12)]
        values={p:{i:answer(i,p,True) for i in range(12)} for p in ref.POLICIES}
        out=audit.summarize({"dev1":rows},{"m512":{p:values[p] for p in ref.POLICIES[::2]},
                              "e1_map":values},20,20261228)
        for ad,width in (("m512",2),("e1_map",3)):
            def keep(r):
                return r["panel"]=="dev1" and r["adapter"]==ad and r["metric"]=="forced_loc"
            effects=[r for r in out["effects"] if keep(r) and r["kind"]=="shapley"]
            self.assertEqual(len(effects),width)
            self.assertEqual({r["factor"] for r in effects},set(audit.z3.ROLES[:width]))
            self.assertAlmostEqual(sum(r["delta"] for r in effects),-1.)
            self.assertAlmostEqual(next(r["delta"] for r in effects if r["factor"]=="merger"),-1.)
            edges=[r for r in out["edges"] if keep(r)]
            self.assertEqual(len(edges),1+width*2**(width-1))
            if ad=="m512":
                self.assertTrue(all(r["a"][-1]==r["b"][-1]=="0" for r in edges))

