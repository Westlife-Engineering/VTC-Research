"""CPU-only mutation tests for the two independent J9 inputs."""
import unittest
from types import SimpleNamespace

from e002 import inc_bank_source as worker, inc_bank_source_check as check
from e002.inc_bank_inputs import ARMS, READERS, SOURCES, allocation, keys, selection


def fixture():
    pairs,rows = [],{}
    for product in map(str,range(18)):
        for i in range(1,6):
            cam = "C"+str(i)
            support = {}
            for label in ("R1","R2"):
                obj = product+label
                rid = obj+cam
                support[label] = rid
                rows[rid] = dict(view_id=rid,product=product,label=label,camera=cam,object_id=obj,group_id=obj,visibility="normal")
            for batch in ("expand_1","expand_2"):
                for j in range(2):
                    pid = batch+product+cam+str(j)
                    pairs.append(dict(product=product,camera=cam,pair_id=pid,batch=batch,support=support,
                                      normal=dict(view_id=pid+"N"),visible=dict(view_id=pid+"V")))
    return SimpleNamespace(pairs=pairs,support_rows=rows)


class BankTest(unittest.TestCase):
    def test_full_grid_and_order(self):
        sample = fixture()
        mapping = allocation(sample)
        self.assertEqual(len(mapping),360)
        self.assertEqual(len(set(keys(sample.pairs))),17280)
        self.assertEqual({arm for arm in ARMS if arm.endswith("0")},{"a0","c0","d0","e0","f0"})
        self.assertEqual(set(ARMS[5:]),{x+y for x in "cdef" for y in "cdef"}|{"ac","ca","aa"})
        first = mapping[sample.pairs[0]["pair_id"]]
        self.assertEqual(first["d"],"0R2C2")
        self.assertEqual(mapping[sample.pairs[2]["pair_id"]]["d"],"0R2C5")
        sample.support_rows[first["d"]]["group_id"] = "wrong"
        with self.assertRaises(ValueError):
            allocation(sample)

    def test_selector_always_c(self):
        donors = {a:a+"id" for a in SOURCES}
        refs = {rid:dict(pool="pool"+rid) for rid in donors.values()}
        hashes = {rid:"z"+rid for rid in donors.values()}
        px = {rid:"px"+rid for rid in donors.values()}
        base = dict(selection=dict(support_view_id="cid",row_hashes=["poolcid","anchors","v","vi"]))
        for arm in ARMS:
            s = selection(base,arm,donors,refs,hashes,px,dict(support="cid",pixels="q"))
            self.assertEqual(s["selector_id"],"cid")
            self.assertEqual(s["row_hashes"],["pool"+donors[arm[0]],"anchors","v","vi"])
            self.assertEqual(s["bank_id"],donors.get(arm[1]))
            self.assertEqual(s["bank_z"],hashes.get(donors.get(arm[1])))
        with self.assertRaises(ValueError):
            selection(base,"aa",donors,refs,hashes,px,dict(support="aid",pixels="q"))

    def test_bank_kv_and_dose(self):
        sig = dict(prefix_sha256=["03"*32,"04"*32],full_hash="05"*32)
        refs = {"rid":dict(bank=sig)}
        trace = dict(sig,rows=list(range(33,45)),offsets=READERS,columns=list(check.few.METRICS),
                     extra_logits_per_head_layer=7452,layers=[[.2,.3,0.,.12,.1,12.]]*28)
        row = dict(arm="cd",support="R2",selection=dict(bank_id="rid",support_view_id="short"),few=trace)
        self.assertEqual(tuple(check.dose(row,refs).shape),(28,6))
        for change in (dict(full_hash="01"*32),dict(prefix_sha256=["02"*32,"04"*32]),dict(rows=[33])):
            with self.assertRaises(ValueError):
                check.dose(dict(row,few=dict(trace,**change)),refs)
        blank = dict(row,arm="c0",replay=False,selection=dict(bank_id=None))
        with self.assertRaises(ValueError):
            check.dose(blank,refs)
        del blank["few"]
        self.assertIsNone(check.dose(blank,refs))

    def test_reuse_policy(self):
        r = dict(arm="aa",question_id="q",replay=False,diagnostic=True,parent=None)
        self.assertEqual(check.verify_parent(r,False,{}),"new")
        with self.assertRaises(ValueError):
            check.verify_parent(dict(r,reused_from=[worker.BANK,"base","q"]),False,{})
        with self.assertRaises(ValueError):
            check.verify_parent(dict(r,arm="cc",diagnostic=False),True,{})
