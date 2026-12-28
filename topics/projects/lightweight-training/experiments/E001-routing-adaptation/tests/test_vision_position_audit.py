from collections import defaultdict
from copy import deepcopy
import gzip
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer

from lt import vision_position_audit as audit


def example(i, visibility="visible"):
    return dict(view_id=str(i), support_view_ids=["ref"], group_id=i, category=str(i//4),
                visibility=visibility, mask_pixels=8 if visibility == "visible" else 0,
                loc=audit.px.QUADS[i%4] if visibility == "visible" else audit.NONE)


def answer(r, target):
    def make(menu, truth, pred, forced=None):
        return dict(raw=pred, forced=forced or pred, truth=truth, tied=False,
                    scores={x: float(x == pred) + .5*float(x == forced) for x in menu})
    pos = r["visibility"] == "visible"
    vis = "Yes" if pos else "No"
    code = "HS" if pos else audit.NONE
    binding = "HS@"+r["loc"] if pos else audit.NONE
    return dict(vis=make(["Yes", "No"], vis, vis), type=make(["HS", "AK", audit.NONE], code, code, "HS"),
                loc=make([*audit.px.QUADS, audit.NONE], r["loc"], target if pos else audit.NONE, target),
                binding=make([binding, "AK@lower-right", audit.NONE], binding, binding, "AK@lower-right"))


def synthetic(rows, follow=True, wrong=False):
    by = defaultdict(lambda: defaultdict(dict))
    for route in audit.ROUTES:
        for plan in audit.PLANS:
            for r in rows:
                start = audit.px.QUADS[r["group_id"]%4]
                if wrong:
                    start = audit.px.mirror(start, "h")
                change = follow and route == audit.FIXED and plan.startswith(("global_", "all_"))
                choice = audit.px.mirror(start, plan[-1]) if change else start
                by[route][plan][r["view_id"]] = answer(r, choice)
    return by


def packed():
    q = dict(idx=list(range(64)), sources=[[i] for i in range(64)], feature_sha256="a"*64,
             meta=dict(name="wide", k=64, hw=[16, 16], evidence="map", control="aligned", selected_wide=[.2]*64),
             extra_sha256="b"*64, adapted_sha256="c"*64)
    return dict(id=0, route="wide", view_id="0", slots=[dict(feature_sha256="f"*64), q], positions=["p"]*4)


def get(table, **filters):
    result, = [r for r in table if all(r[k] == v for k, v in filters.items())]
    return result


class VisionPositionAudit(unittest.TestCase):
    def test_registration_gate(self):
        with self.assertRaisesRegex(ValueError, "registration"):
            audit.registered(Path("/missing"), Path("/missing/runs/test"))
        with patch.object(Path, "is_file", return_value=True), patch.object(
                audit, "read", return_value=dict(run_id="bad", status="failed")):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                audit.registered(Path("/missing"), Path("/missing/runs/bad"))

    def test_frozen_slot(self):
        baseline, r, locks = packed(), example(0), defaultdict(dict)
        audit.layout(baseline, r, "e1_map", "WW", "wide", locks)
        changed = deepcopy(baseline)
        changed["route"] = audit.FIXED
        audit.layout(changed, r, "e1_map", "identity", audit.FIXED, locks)
        q = changed["slots"][1]
        q["feature_sha256"] = "e"*64
        q["adapted_sha256"] = "d"*64
        audit.layout(changed, r, "e1_map", "window_h", audit.FIXED, locks)
        for key in ("idx", "positions", "extra", "score", "reference", "replay"):
            t = deepcopy(changed)
            slot = t["slots"][1]
            if key == "idx":
                slot["idx"][-1] = 64
                slot["sources"][-1] = [64]
            elif key == "positions":
                t["positions"][2] = "other"
            elif key == "extra":
                slot["extra_sha256"] = "1"*64
            elif key == "score":
                slot["meta"]["selected_wide"][0] = .3
            elif key == "reference":
                t["slots"][0]["feature_sha256"] = "2"*64
            with self.assertRaises(ValueError, msg=key):
                audit.layout(t, r, "e1_map", "identity" if key == "replay" else "global_h", audit.FIXED, locks)
        active = deepcopy(changed)
        active["route"] = audit.ACTIVE
        active["slots"][1]["idx"][-1] = 66
        active["slots"][1]["sources"][-1] = [66]
        active["slots"][1]["extra_sha256"] = "7"*64
        audit.layout(active, r, "e1_map", "global_h", audit.ACTIVE, locks)

    def test_trace_alias(self):
        item = dict(native={"z": 1}, reference={"z": 2}, query={"z": 3})
        trace = dict(rgb_sha256="r", pixels_sha256="x", seen=list(range(32)), direct_match=True,
                     changed=list(audit.vp.GLOBAL), features=item["query"], rope_dtype="torch.float32",
                     native_rope=["a", "b"], applied_rope=["c", "d"])
        item["tower"] = trace
        rope = {}
        def verify(plan):
            audit.check_trace(item, plan, item["native"], item["reference"], item["query"], trace, "r", "x", rope)
        verify("global_h")
        with self.assertRaisesRegex(ValueError, "alias"):
            verify("global_v")
        with self.assertRaisesRegex(ValueError, "trace"):
            verify("window_v")
        trace["pixels_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "trace"):
            verify("global_v")

    def test_specificity_zero_and_wrong_anchor(self):
        rows = [example(i) for i in range(8)]
        out = list(audit.specificity(rows, synthetic(rows, False), 32, 7, {}))
        self.assertTrue(all(x["value"] == 0. for x in out))
        out = list(audit.specificity(rows, synthetic(rows, wrong=True), 32, 7, {}))
        for anchor, expected in [("truth", 0.), ("forced_wrong", 1.), ("forced_prior", 1.)]:
            val = get(out, effect="global_only", metric="forced", route=audit.FIXED,
                      anchor=anchor, basis="observed")
            self.assertEqual(val["value"], expected)
        # Pairing within a product with only one original quadrant removes its entire preference.
        one = [dict(example(i), category="same") for i in (0, 4)]
        out = list(audit.specificity(one, synthetic(one), 32, 7, {}))
        val = get(out, effect="global_only", metric="forced", route=audit.FIXED, anchor="truth", basis="excess")
        self.assertEqual((val["value"], val["lo"], val["hi"]), (0., None, None))

    def test_paired_tables(self):
        rows = [example(i, "visible" if i < 8 else "normal" if i < 12 else "invisible") for i in range(16)]
        by = synthetic(rows)
        locks = defaultdict(dict)
        values = {(ad, r, p): by[r][p] for ad in audit.PARENTS for r in audit.ROUTES for p in audit.PLANS}
        for r in rows:
            for p in audit.PLANS:
                locks["input"][r["view_id"], p, audit.ACTIVE] = list(range(64)), "", []
                locks["map"][r["view_id"], p, audit.ACTIVE] = list(range(64))
        tab = audit.summarize({"dev1": rows[:4]+rows[8:10]+rows[12:14],
                               "dev2": rows[4:8]+rows[10:12]+rows[14:]}, values, locks, 16, 7)
        main = dict(panel="pooled", subset="visible", adapter="m512")
        for effect, expected in [("global_only", 1.), ("window_only", 0.), ("global_minus_window", 1.),
                                 ("all_minus_global", 0.), ("interaction", 0.)]:
            for route, sign in ((audit.FIXED, 1), (audit.ACTIVE, 0), (audit.DIFF, -1)):
                entry = get(tab["specificity"], **main, basis="excess", anchor="truth", effect=effect,
                            route=route, metric="forced")
                self.assertEqual((entry["value"], entry["lo"], entry["hi"]), (sign*expected,)*3)
        for metric, expected in (("forced_loc", -1.), ("loc", -1.), ("type", 0.),
                                 ("forced_correct_h", -1.), ("forced_correct_v", 0.), ("mirror_prior", 1.)):
            entry = get(tab["effects"], **main, axis="h", route=audit.FIXED, effect="global_only", metric=metric)
            self.assertEqual(entry["delta"], expected)
        for subset in ("normal", "invisible"):
            section = [r for r in tab["specificity"] if r["subset"] == subset]
            self.assertTrue(section and all(r["anchor"] == "forced_prior" for r in section))
        for entries in tab.values():
            self.assertTrue(all(x.keys() == entries[0].keys() for x in entries))


@unittest.skipUnless(os.environ.get("LT_Z5_WW") == "1", "optional Z2-WW only")
class PriorTest(unittest.TestCase):
    def test_z2_read_only(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)), 4)
        root = Path(os.environ["LT_ROOT"])
        with self.assertRaisesRegex(ValueError, "incomplete grid"):
            audit.jobs(root, [])
        tok = Tokenizer.from_file(str(audit.fo.TOKENIZER))
        files, locks = [], defaultdict(dict)
        panels = audit.load_panels(root/"manifests", audit.px.DEVS, 1, files)
        rows = [r for p in panels.values() for r in p]
        for ad, run in audit.PARENTS.items():
            d = root/"runs"/run
            c = audit.registered(root, d)
            dest = defaultdict(dict)
            audit.fo.collect(d, panels, 1, tok, defaultdict(dict), dest, files)
            with gzip.open(d/"layouts.jsonl.gz") as stream:
                for r in rows:
                    t = audit.rs.parse(next(stream))
                    audit.layout(t, r, ad, "WW", "wide", locks)
                    for route in audit.ROUTES:
                        audit.layout(dict(t, route=route), r, ad, "identity", route, locks)
                    next(stream)  # WW pool is outside the endpoint comparison
                self.assertFalse(stream.read())
            block = dest[c["adapter"]+"/wide"]
            hits, forced = 0, 0
            for r in rows:
                if r["visibility"] == "visible":
                    answer = audit.px.decode(r, {k: block[q["question_id"]] for k, q in r["questions"].items()},
                                             "identity")
                    stat = audit.metrics(r, answer, answer, "h")
                    hits += stat["loc"]
                    forced += stat["forced_loc"]
            self.assertEqual((hits, forced), (48, 111) if ad == "m512" else (53, 117))
        self.assertEqual(len(locks["endpoint"]), 768)
        self.assertEqual(len(locks["ref"]), 118)
        sample = [rows[0], rows[-1]]
        for r in sample:
            q, _, _ = audit.read_cache(root, r["view_id"], r["image_sha256"], "identity", [])
            ref, _, _ = audit.read_cache(root, r["support_view_ids"][0], r["support_sha256s"][0], "identity", [])
            key = (r["view_id"], "identity", audit.FIXED)
            idx, sha, _ = locks["input"][key]
            result = audit.px.wide_check(q, ref, idx, sha, locks["map"][key])
            self.assertEqual(result["cpu_top64_overlap"], 64)
            # A synthetic native receipt replays real WW pixels and cached inputs without Z5 files.
            h = audit.vp._hashes(q)
            locks["trace"][r["view_id"], "identity"] = dict(native=h, query=h, tower=None,
                                                              reference=audit.vp._hashes(ref))
        with patch.object(audit, "PLANS", ("identity",)):
            cache, checks, rope = audit.verify_cache(root, {"native": sample}, locks)
        self.assertEqual(len(cache), len({r["support_view_ids"][0] for r in sample})+len(sample))
        self.assertEqual(len(checks), 2)
        self.assertEqual(rope, {})
        self.assertTrue(all(x["z_cos"] > .99999 and x["h16_cos"] > .99999 for x in checks))


if __name__ == "__main__":
    unittest.main()
