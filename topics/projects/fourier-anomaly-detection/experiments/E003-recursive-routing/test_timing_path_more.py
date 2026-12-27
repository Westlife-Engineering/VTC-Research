"""Synthetic request and library receipts for the additional timing guards."""
from copy import deepcopy
from unittest import TestCase

import timing_path_more as m


M = 576*3584*2
P = 2304*1280*2
HASH = "a"*64


def fixture(a, branch="L", n=12):
    low = branch == "L"
    high = m.JOINT if a in ("r39_typical_j","r35_j_local","r35_j_plain","r30_no16_pkb_j","r50_no16_j") else m.UB
    local = branch == "B" and a != "r35_j_plain"
    action = m.LOW if low else m.LOCAL if local else m.PLAIN if branch == "B" else high
    s = dict(PKB0131=1.0 if low else 1.255)
    if branch in ("B","U"):
        s["CP31"] = .2 if branch == "B" else m.CP
    if a in m.R39[1:]:
        s = dict(gate_value=1.0 if low else 1.255)
    if a in m.R69+m.R88:
        s = dict(pool=2. if low else 3., cut=3.)
    index = list(range(192))
    row = dict(id="x", role="A", arm=a, grid=[24,24], n=576, text_rows=37, selected=index, k=192,
               yes=-1., no=-3., score=2., branch=branch, steps=192, action=action, signals=s,
               x=None, local_used=local, dual=False, residual_used=low, tracks={action:192})
    row.update(dict.fromkeys(("sha256","visual_hash","ids_hash","mask_hash","position_hash_full","position_hash"), HASH))
    library = dict(references=n, pinned=True, source=HASH, normal=HASH)
    tensors = {"merger": n*M}
    if a in m.U31:
        tensors.update({f"pre{t}":8*P for t in (8,16,24)})
        tensors.update({f"post{t}":(n-8)*P for t in (8,16,24)})
        value = dict(tensors=tensors, tensor_bytes=n*(M+3*P), resident_bytes=n*(M+3*P)+80, statistic_bytes=80,
                     mode=a, base="e17_p_no_mean", prefix_indices=list(range(8)), suffix_indices=list(range(8,n)),
                     guard=2.**-11, cpu_threads=0, extra_split_bytes=n*3*P, gate_increment=16, bank_signature=HASH)
        library.update(value)
        row.update(prefix_n=8, suffix_n=n-8, bank_signature=HASH, host_query_bytes=0, host_scan_min=0)
        return row, library
    compact = a in m.R39+m.R69
    taps = (8,24) if a in m.R52 else (8,16,24)
    tensors.update({f"layer{t}": n*P//(4 if compact else 1) for t in taps})
    window = 4608 if a in ("r34_p_111","r35_j_local","r50_no16_ub","r50_no16_j") else 0
    if window:
        tensors["window3"] = window
    size = sum(tensors.values())
    stats = 8 if a in m.R69+m.R88 else 64 if a in m.R52 else 80
    fields = dict(merger_bytes=n*M, middle_bytes=size-window-n*M, references=n,
                  statistic_bytes=stats, resident_bytes=size+stats)
    if a not in m.R52:
        fields.update(gate_arm=m.GATES[a])
    if a not in m.R40:
        fields.update(fit_sha=HASH)
    if a in m.R40+m.R52:
        fields.update(window_resident_bytes=window)
        row.update(window_bytes=window if local else 0)
    else:
        fields.update(bank_signature=HASH)
    if compact:
        fields.update(middle_rows=n*576, pair_count=3*n*576*2304)
    if a in m.R69+m.R88:
        fields.update(fits_sha=HASH)
    row.update(fields)
    row.update(bank_bytes=size-window+row.get("window_bytes",0))
    library.update(fields)
    library.update(tensors=tensors, tensor_bytes=size)
    if a in m.R39+m.R40+m.R69:
        library.update(high_action=high)
    if a in m.R40:
        library.update(diffuse_action=m.LOCAL if window else m.PLAIN)
        row.update(selector_action=m.LOCAL if branch=="B" else action)
    if a in m.R52:
        row.update(active_taps=[8,24])
    if a in m.R69:
        library.update(cold=dict(merger=n*M, mapped_middle=n*3*P, gathered_middle=n*3*P//4,
                                 local_indices=n*9*576, normal=n*4*576*4, dist=n*4, legacy_stats=144, fits_json=782))
    if a in m.R88:
        counts = [8]*3 if a=="r88_a_pin" else [2304]*3 if a=="r88_full" else [2304,8,2304]
        top = [575,0]
        checked = [] if a=="r88_full" else [287,288] if a=="r88_b_shift" else top
        row.update(nominees=top, checked_cells=checked, query_rows=sum(counts), rows_per_tap=counts,
                   pair_count=n*2304*sum(counts), merger_pairs=n*576**2, index_bytes=16 if checked else 0)
    return row, library


def partner(scope, high=False, empty=False):
    r, lib = fixture("u31_device", "H" if high else "L")
    x, y = (1.5,1.7) if high else (0.,1.)
    first, rest, s = [], [], dict(upper=1.)
    if scope != "prefix":
        first = [7,2]
        s.update(upper=3., lower=0., tighter=2.)
        if scope == "pair":
            s.update(lower=x, tighter=y)
        elif not empty:
            rest = [4,8,31]
            s.update(second_lower=x if scope == "partners" else .2,
                     second_upper=y if scope == "partners" else 1.8)
        if scope == "full":
            s["gate_value"] = 1.255 if high else .8
    count = 4*(len(first)+len(rest)) + 2304*int(scope=="full")
    saved = 4*3*P if scope == "prefix" else 0
    r.update(signal_scope=scope, checked_cells=first, partner_cells=rest, signals=s, saved_bytes=saved,
             bank_bytes=12*(M+3*P)-saved, pair_count=3*2304*(8*2304+4*count), fallback=scope=="full",
             suffix_uploaded=scope!="prefix", early_exit=scope!="full")
    return r, lib


class MoreTiming(TestCase):
    def passed(self, row, lib, n=12):
        a = row["arm"]
        m.check_library(a, "MVTec/toothbrush" if n == 12 else "VisA/pcb1", lib)
        m.check_request(row,lib)
        q = dict(deepcopy(row), readout_arm=a, order=list(reversed(row["selected"])), maps_sha=HASH)
        m.match_path(row, q)
        m.match_path(dict(row, pass_id=1), dict(row, pass_id=0), repeat=True)
        with self.assertRaises(AssertionError):
            m.match_path(row, dict(q,score=3.))
        with self.assertRaises(AssertionError):
            m.match_path(dict(row,search_reused=True),q)
        with self.assertRaises(AssertionError):
            m.check_request(dict(row,bank_bytes=row["bank_bytes"]+1),lib)

    def test_deployments(self):
        self.assertEqual(len(m.TARGETS),17)
        for a in m.R39+m.R40+m.R52+m.R69+m.R88:
            for n in (12,32):
                for branch in (("L","B","U") if a in m.R40+m.R52[:2] else ("L","H")):
                    with self.subTest(arm=a,n=n,branch=branch):
                        self.passed(*fixture(a,branch,n),n=n)
        r, lib = fixture("r69_pair")
        q = dict(r, readout_arm="r69_mad", order=r["selected"], cold=lib["cold"])
        m.match_path(r,q)
        with self.assertRaises(AssertionError):
            m.match_path(r,dict(q, readout_arm="@R01/X_RO_2_FO"))
        with self.assertRaises(AssertionError):
            m.check_library(r["arm"],"MVTec/toothbrush",dict(lib, cold=dict(lib["cold"],mapped_middle=0)))
        with self.assertRaises(AssertionError):
            m.check_request(r,dict(lib,fit_sha="b"*64))

    def test_taps_windows_and_gates(self):
        for a, branch, bad in [
            ("r50_no16_ub","B",dict(active_taps=[8,16,24])),
            ("r50_no16_j","L",dict(window_bytes=4608)),
            ("r30_no16_pkb_j","H",dict(signals=dict(PKB0131=1.255,CP31=.9))),
            ("r35_j_plain","B",dict(local_used=True)),
            ("r34_p_111","B",dict(signals=dict(PKB0131=1.3,CP31=m.CP))),
            ("r69_mad","L",dict(statistic_bytes=80)),
            ("r69_pair","H",dict(signals=dict(pool=2.,cut=3.))),
            ("r39_typical_j","H",dict(pair_count=3*12*2304**2)),
            ("r88_b_shift","H",dict(checked_cells=[575,0])),
            ("r88_a_pin","L",dict(rows_per_tap=[8,2304,8])),
            ("r88_b_pin","H",dict(index_bytes=0))]:
            row, lib = fixture(a,branch)
            changed = dict(row,**bad)
            with self.subTest(arm=a), self.assertRaises(AssertionError):
                m.match_path(changed,changed,repeat=True)

    def test_partners_and_repeat(self):
        self.passed(*partner("prefix"))
        for high in (True,False):
            for scope in ("pair","partners","full"):
                self.passed(*partner(scope,high))
            self.passed(*partner("full",high,empty=True))
        r,lib = partner("partners")
        for delta in (dict(partner_cells=[2,4,6]),dict(suffix_uploaded=False),dict(pair_count=1),
                      dict(signal_scope="full"),dict(signals=dict(r["signals"],second_upper=1.6))):
            with self.assertRaises(AssertionError):
                m.check_request(dict(r,**delta),lib)

    def test_config_and_mapping(self):
        q, tags = m.sources([*m.R69,*m.R52])
        self.assertEqual(tags, ["R69","R52"])
        self.assertEqual(m.PROGS["r50_no16_j"],"two_tap_router")
        self.assertEqual(m.config("H","doc.md",list(q))["quality"],q)
        self.assertEqual(m.config("Hv","doc.md",list(q),False)["parents"],["R69v","R52v"])
        with self.assertRaises(AssertionError):
            m.config("H","doc.md",["ag"])
        m.match_path(dict(id="i",arm="ag"),dict(id="i",arm="ag"))
