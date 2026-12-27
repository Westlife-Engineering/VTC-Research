"""Synthetic receipts only. No registry, model, compiler, device or data access."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import overlap_verify as ov
from test_overlap_verify import fixture
import timing_path_budget as guard


EXPECTED = {
    "b109_Hnormal":(180,180),
    "b109_short":(72,72),
    "b109_H_short":(192,72),
    "b109_L_short":(72,192),
    "b109_Lnormal":(84,84),
}


def samples(n=12,low=True):
    key,meta,quality,timed,parent = fixture(n,low)
    full = quality["r94_11"]
    q,t = {},{}
    for name,budgets in EXPECTED.items():
        k = budgets[0 if low else 1]
        order = full["order"][:k]
        common = dict(arm=name,k=k,steps=k,tracks={full["action"]:k},selected=sorted(order))
        if k!=192:
            common.update(position_hash=f"{k:064x}",yes=-1.,no=-float(k+1),score=float(k))
        q[name] = deepcopy(dict(full,**common,order=order,readout_arm=name,active_sha=f"{k*10:064x}"))
        t[name] = deepcopy(dict(timed["r94_11"],**common))
    t["r94_11"] = timed["r94_11"]
    t["r69_mad"] = dict({k:parent[k] for k in ov.COMMON},arm="r69_mad",pass_id=0)
    return key,meta["r94_11"],full,q,t


def previous(product):
    def same(bykey,arms):
        for sid in {i for i,_ in bykey}:
            ov._same(bykey[sid,"r94_11"],bykey[sid,"r69_mad"],ov.COMMON)
    fit = dict(typical=dict(rules=dict(uen=dict(mad=dict(cut=32.)))))
    receipts = None,{product:fit},None
    return SimpleNamespace(check_same=Mock(side_effect=same),check_library=Mock(side_effect=ov.check_library),
                           check_request=Mock(),match_path=Mock(),_receipts=Mock(return_value=receipts))


class Checks(unittest.TestCase):
    def test_arms_and_boundary(self):
        self.assertEqual(guard.ARMS,list(EXPECTED))
        for name,(l,h) in EXPECTED.items():
            self.assertEqual(guard.expected_k(name,"L",17),l)
            self.assertEqual(guard.expected_k(name,"H",17),h)
            with self.assertRaises(AssertionError):
                guard.expected_k(name,"U")
        for arm in ("Full","r94_11","r69_mad","uniform"):
            self.assertEqual(guard.expected_k(arm,"single",91),91)
        for n in (12,32):
            for low in (True,False):
                product,m,base,q,t = samples(n,low)
                old = previous(product)
                with patch.object(guard,"_upstream",return_value=old):
                    for name in EXPECTED:
                        guard.check_library(name,product,m)
                        old.check_library.assert_called_with("r94_11",product,m)
                        guard.check_quality(q[name],m,audit=True)
                        guard.check_quality(q[name],m,audit=False)
                        guard.check_fit(product,q[name],m)
                        guard.check_prefix(q[name],base)
                        guard.check_request(t[name],m,product=product)
                        guard.check_request(dict(t[name],pass_id=-1,role="latency_warm"),m,product=product)
                        guard.check_request(dict(t[name],role="scale"),m,product=product)
                        guard.match_path(t[name],q[name])
                        guard.match_path(dict(t[name],pass_id=1,request=5),t[name],repeat=True)
                    guard.check_same({("one",k):v for k,v in t.items()},list(t))
                    self.assertEqual(old.check_same.call_count,1)

    def test_no_fake_full_or_hidden_instrumentation(self):
        key,m,_,q,t = samples(low=False)
        arm = "b109_H_short"
        full = dict(t["r94_11"],arm=arm)
        with patch.object(guard,"_upstream",return_value=previous(key)):
            with self.assertRaises(AssertionError):
                guard.check_request(full,m,product=key)
            for k in guard.QUALITY_ONLY:
                with self.subTest(k=k),self.assertRaises(AssertionError):
                    guard.check_request(dict(t[arm],**{k:q[arm][k]}),m,product=key)
            for bad in (dict(steps=192),dict(k=72.),dict(tracks={ov.HIGH:192}),
                        dict(action=ov.LOW),dict(residual_used=True),dict(branch="L"),
                        dict(signals=dict(pool=32.,cut=33.)),dict(search_joined=False),
                        dict(merger_queries=2),dict(early_upload=False),dict(upload_order=ov.LATE),
                        dict(cache_run=None),dict(position_hash="x"*64),dict(score=float("nan")),
                        dict(selected=[True,*range(2,73)]),dict(bank_bytes=1),dict(request_reused=True)):
                with self.subTest(bad=bad),self.assertRaises(AssertionError):
                    guard.check_request(dict(t[arm],**bad),m,product=key)
            with self.assertRaises(AssertionError):
                guard.check_fit("MVTec/other",q[arm],m)
            with self.assertRaises(AssertionError):
                guard.check_fit(key,dict(q[arm],signals=dict(pool=32.,cut=31.)),m)

    def test_quality_and_cleanup(self):
        _,m,_,q,_ = samples()
        row = q["b109_short"]
        for audit in (False,True):
            for bad in (dict(active_sha=""),dict(direction_sha=None),dict(fallback=577),
                        dict(fallback=576),dict(gram_sha="BAD"),dict(readout_arm="r94_11"),
                        dict(hit=73,defect=100),dict(defect=506,hit=1),dict(role="calibration"),
                        dict(overlap_audit=dict(row["overlap_audit"],remaining_hooks=1)),
                        dict(overlap_audit=dict(row["overlap_audit"],timeline=[]))):
                with self.subTest(bad=bad,audit=audit),self.assertRaises(AssertionError):
                    guard.check_quality(dict(row,**bad),m,audit=audit)
            with self.assertRaises(AssertionError):
                guard.check_quality({k:v for k,v in row.items() if k!="active_sha"},m,audit=audit)
        for bad in (dict(pinned=False),dict(fit_sha="e"*64),dict(early_search=False),
                    dict(cold=dict(m["cold"],legacy_stats=0)),dict(middle_rows=12*2304)):
            with self.subTest(bad=bad),self.assertRaises(AssertionError):
                guard.check_quality(row,dict(m,**bad))
        _,m,_,q,_ = samples(low=False)
        with self.assertRaises(AssertionError):
            guard.check_quality(dict(q["b109_short"],nn_sha="0"*64),m)

    def test_order_prefix_and_direction(self):
        _,m,base,q,t = samples()
        name = "b109_short"
        row = q[name]
        # Any permutation of the shorter set yields exactly the same timed
        # positions. A separate original priority witness is indispensable.
        wrong = dict(row,order=row["order"][::-1])
        guard.check_quality(wrong,m)
        guard.match_path(t[name],wrong)
        with self.assertRaises(AssertionError):
            guard.check_prefix(wrong,base)
        for bad in (dict(maps_sha="1"*64),dict(residual_sha="2"*64),
                    dict(coverage=.5),dict(position_hash=base["position_hash"]),
                    dict(order=list(range(72)),selected=list(range(72)))):
            with self.subTest(bad=bad),self.assertRaises(AssertionError):
                guard.check_prefix(dict(row,**bad),base)
        with self.assertRaises(AssertionError):
            guard.check_prefix(dict(q["b109_H_short"],yes=-2.,score=0.),base)
        with self.assertRaises(AssertionError):
            guard.match_path(dict(t[name],pass_id=1),row)
        with self.assertRaises(AssertionError):
            guard.match_path(dict(t[name],pass_id=1,position_hash="0"*64),t[name],repeat=True)
        with self.assertRaises(AssertionError):
            guard.match_path(t[name],q["b109_L_short"])

    def test_nested_and_equal_budgets(self):
        key,_,_,_,timed = samples()
        def group(name,bad):
            d = {("one",a):v for a,v in timed.items()}
            d["one",name] = dict(d["one",name],**bad)
            guard.check_same(d,list(timed))
        with patch.object(guard,"_upstream",return_value=previous(key)):
            for arm,bad in (("b109_Lnormal",dict(selected=list(range(84)))),
                    ("b109_Hnormal",dict(position_hash=timed["b109_Lnormal"]["position_hash"])),
                    ("b109_short",dict(yes=-2.,score=71.)),
                    ("b109_H_short",dict(position_hash="0"*64)),
                    ("b109_Hnormal",dict(signals=dict(pool=31.,cut=32.))),
                    ("b109_L_short",dict(visual_hash="8"*64)),
                    ("r69_mad",dict(position_hash="7"*64))):
                with self.subTest(arm=arm,bad=bad),self.assertRaises(AssertionError):
                    group(arm,bad)

    def test_legacy_passthrough(self):
        old = Mock()
        row = {"arm":"r69_mad"}
        with patch.object(guard,"_upstream",return_value=old):
            guard.check_library("r69_mad","p",{})
            old.check_library.assert_called_once_with("r69_mad","p",{})
            guard.check_request(row,{},product="p")
            old.check_request.assert_called_once_with(row,{},product="p",split="A")
            guard.match_path(row,{},repeat=True)
            old.match_path.assert_called_once_with(row,{},repeat=True,split="A")
            guard.check_same({},["r94_11"])
            old.check_same.assert_called_once_with({},["r94_11"])


if __name__=="__main__":
    unittest.main()
