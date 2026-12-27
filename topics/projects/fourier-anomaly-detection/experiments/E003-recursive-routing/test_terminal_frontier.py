"""Synthetic quality counts and shapes only. No registered result is required."""
from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import terminal_frontier as t
from terminal_frontier import f


BASE = (228,447,20,44,439,5)
BEST = (229,447,20,44,439,5)
M105 = ("pos","neg","abs","mass","uniform","none","rewind_pos","rewind_mass",
        "pre48","pre123","pre124","lattice","pre_lattice")


def candidates():
    result = {}
    for a in ("Full", "uniform", t.prev.PARENT, "r94_11"):
        route = a in t.ALIASES
        parent = t.ALIASES.get(a, a)
        base = dict(arm=a, quality_id=parent, selector="scan" if route else "static",
                    edge=672, k=576 if a=="Full" else 192, h_real=4 if route else 0,
                    branches=1+int(route), actions=1+int(route), modifier="",
                    merger_n32=32 if route else 0, middle_8_16_24="ttt" if route else "---",
                    cohorts="TA05", **dict(zip(f.QKEYS, BASE)))
        result[a] = t.prev.gl.shape({**base, **f.estimate(base)})
    a = t.phase.SIMPLE
    result[a] = t.prev.compact_cost(a, dict.fromkeys([a, f.P, f.M], BASE))
    for mode in M105:
        a = "m105_"+mode
        result[a] = t.prev.close.additional(a)
    return result


def previous(tags, times):
    assert tags == ["S105"] and times == ["TA05"]
    costs = candidates()
    binary = t.family("D107", set())
    names = {v["quality_id"] for v in costs.values()} | {f.P, f.M} | binary
    q = dict.fromkeys(names, BASE)
    paths = dict.fromkeys(names, ["prior"])
    groups = dict(D107=binary, S105=t.family("S105", names))
    rows, others, counts = t.rerank(q, paths, {b:dict(path="early") for b in binary}, groups)
    return (dict(inventory=rows, binary=others, candidates=list(costs.values()),
                 measured=[dict(arm="Full", timing_run="TA05")]),
            {"old":"hash"}, counts, {"TA05":{"a_front":1}})


def fresh(ev, tags):
    tag, = tags
    ev[tag] = "hash"
    add, old = t.GROUPS[tag]
    values = {**dict.fromkeys(old, BASE), **dict.fromkeys(add, BEST)}
    return values, dict.fromkeys(values, [tag])


class Terminal(TestCase):
    def test_depth(self):
        for depth in (7, 14, 21):
            for layout in ("A","R"):
                stop, thin = (t.path(f"z139_{layout}_{mode}{depth}")[-1] for mode in ("stop","thin"))
                self.assertEqual((stop["k"], stop["initial_visual"], stop["projected_rows"]), (0,192,37))
                self.assertEqual(thin["k"], 192*depth//28)
                self.assertEqual(stop["lm_layer_rows"], thin["lm_layer_rows"])
                self.assertGreater(stop["lm_dense_pairs"], thin["lm_dense_pairs"])
                self.assertEqual(thin["selection_steps"], 192)
                self.assertEqual(stop["lm_visual_schedule"], f"192x{depth}|0x{28-depth}")
        self.assertEqual(t.path("z139_F_stop7")[-1]["visual_layer_rows"], 4032)
        self.assertEqual(t.path("z139_R_stop14")[-1]["lm_dense_pairs"], 753340)
        self.assertEqual(t.path("z139_A_thin14")[-1]["lm_dense_pairs"], 495292)

    def test_rewind(self):
        for mode in M105:
            a = "m105_"+mode
            old = t.prev.close.additional(a)
            new = t.directed(a)
            for k in ("k","lm_layer_rows","lm_dense_pairs","projected_rows"):
                self.assertEqual(new[k], old[k])
        r = t.directed("m105_rewind_mass")
        self.assertEqual((r["initial_visual"], r["rewind_layers"], r["k"]), (576,4,48))
        self.assertEqual(r["lm_layer_rows"], 4*613+28*85)
        self.assertEqual(r["lm_dense_pairs"], 4*613**2+28*85**2)
        self.assertEqual(r["probe_reference_bytes"], 14336)
        self.assertEqual(t.directed("m105_none")["lm_visual_schedule"], "576x4|0x24")
        self.assertEqual(t.directed("m105_pre_lattice")["lm_visual_schedule"], "48x28")

    def test_physical(self):
        by = candidates()
        q = dict.fromkeys({v["quality_id"] for v in by.values()} | {f.P, f.M}, BASE)
        for new, _ in t.GROUPS.values():
            q.update(dict.fromkeys(new, BEST))
        for a in (*t.depth.ARMS, *t.phase.ARMS, *t.packed.QUALITY):
            r = t.cost(a, q, by)
            self.assertNotIn("cohorts", r)
            self.assertNotIn("schedule_A", r)
            self.assertEqual(r["quality_id"], a)
            if a in t.packed.QUALITY:
                self.assertEqual(r["vision_local_QK_AV_MAC"], 2*1280*28*36*64**2)
                self.assertEqual(r["vision_dense_local_QK_AV_MAC"]-r["vision_local_QK_AV_MAC"], 369937612800)
            if a in t.phase.ARMS:
                self.assertEqual((r["bank_features_B32"],r["retrieval_MAC32"],r["k"]), (0,0,192))
        self.assertEqual(t.cost("z139_R_thin7", q, by)["retrieval_MAC32"], 201125265408)
        self.assertEqual(t.cost("z139_A_thin7", q, by)["bank_features_B32"], 16*576*3584*2)
        self.assertEqual(t.cost("packed__r94_11", q, by)["bank_features_B32"], 273678336)
        self.assertNotIn("g140_H1", q)
        by["r94_11"]["retrieval_MAC32"] = 0
        with self.assertRaises(AssertionError):
            t.cost("packed__r94_11", q, by)

    def test_subsets_and_old_counts(self):
        with patch.object(t.prev, "inventory", side_effect=previous), patch.object(t.f, "gather", side_effect=fresh):
            for n in range(4):
                for subset in combinations(t.GROUPS, n):
                    tags = ["S105", *subset]
                    tables, ev, counts, clocks = t.inventory(tags, ["TA05"])
                    self.assertEqual(set(ev), {"old", *subset})
                    self.assertEqual(clocks, {"TA05":{"a_front":1}})
                    self.assertEqual(tables["measured"], [dict(arm="Full", timing_run="TA05")])
                    names = {r["arm"]:r for r in tables["inventory"]}
                    self.assertFalse(names.keys() & t.ALIASES.keys())
                    self.assertEqual(names[t.prev.PHYSICAL]["exports"].split("|"), ["prior", *subset])
                    self.assertEqual(counts["S105"]["front"], 0 if subset else 13)
                    self.assertEqual(counts["binary"]["front"], 0 if subset else 4)
                    self.assertTrue(all(r["quality_front"] == int(not subset) for r in tables["binary"]))
                    if subset:
                        total = sum(len(t.GROUPS[k][0]) for k in subset)
                        self.assertEqual(counts["all"]["front"], total)
                        self.assertEqual(counts["language"]["front"], total)
                        self.assertEqual(counts["all"]["distinct"], 2)

    def test_collision_and_partial_parent(self):
        for tag, (add, parents) in t.GROUPS.items():
            for a in parents:
                q = {t.ALIASES.get(m, m):BASE for m in parents}
                incoming, paths = fresh({}, [tag])
                incoming[a] = BEST
                with patch.object(t.f, "gather", return_value=(incoming, paths)), self.assertRaises(AssertionError):
                    t.join(tag, {}, q, {})
            incoming, paths = fresh({}, [tag])
            del incoming[add[0]]
            with patch.object(t.f, "gather", return_value=(incoming, paths)), self.assertRaises(AssertionError):
                t.join(tag, {}, q, {})
        with self.assertRaises(AssertionError):
            t.inventory(["S105"], ["TA11"])

    def test_bracket(self):
        q = {f.P:BASE, f.M:BASE, "binary":BEST, "b109_Llo":(230,*BEST[1:])}
        paths = dict.fromkeys(q, ["old"])
        rows, binary, counts = t.rerank(q, paths, {"binary":{"quality_front":1}}, {})
        self.assertEqual((binary[0]["quality_front"], binary[0]["no_bracket_front"]), (0,1))
        self.assertEqual(counts["no_bracket"]["front"], 1)
        self.assertEqual(next(r for r in rows if r["arm"]=="b109_Llo")["no_bracket_front"], "")

    def test_review_does_not_write(self):
        with (patch.object(t, "inventory", return_value=({}, {}, {}, {})),
              patch.object(t, "provenance", return_value={}),
              patch.object(t.Path, "mkdir") as mkdir):
            t.publish("review", ["S105"], ["TA05"])
            mkdir.assert_not_called()
