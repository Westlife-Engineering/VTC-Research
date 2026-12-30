"""Small CPU fixtures for Z2 acceptance. No model, tokenizer or discovery data."""
import copy
import math
import unittest
from unittest.mock import Mock, patch

import torch

from e002 import inc_regrid as worker, inc_regrid_check as check, inc_regrid_vision as vision
from e002.config import YES, NO, EOS
from e002.runlog import tensor_digest


def tower():
    modes = {}
    for mode, side in vision.SIDES.items():
        n = side**2*4
        win, xy = vision.coordinates(side, "cpu")
        h = {tag:check.sha((tag+mode).encode()) for tag in ("h0", "h16", "h24", "z")}
        h.update(window=tensor_digest(win), xy=tensor_digest(xy), patch="1"*64, mean="2"*64,
                 recovered=("1" if mode == "a" else "2")*64,
                 cos=check.sha(f"cos{n}".encode()), sin=check.sha(f"sin{n}".encode()))
        modes[mode] = dict(grid=[1, 2*side, 2*side], patch=2304, blocks=[n]*32, merger=n,
                           windows=list(range(0, n+1, 64)), full=[8, 16, 24, 32], hashes=h)
    return dict(modes=modes, dose=dict(original_norm=10., mean_norm=8., norm_ratio=.8, rms_ratio=.8,
                                       relative_l2=.6, changed_rows=2304))


def response():
    key = "image::binary"
    cells = list(range(12))
    q = dict(question_id=key, pair_id="pair", view_id="image", prefix="prefix", role="visible", product="part",
             camera="C1", area_bin="tiny", small_batch=False, defect_code="BX", kind="binary",
             truth_letter="Yes", truth_semantic="Yes", body="present?", max_new_tokens=4, menu={})
    ri, pos = check.positions(16, torch.tensor(cells), 56)
    trace = dict(template_sha256="4"*64, pos_sha256=tensor_digest(pos))
    proof = dict(cells=cells, rows=["1"*64, tensor_digest(ri), "2"*64, tensor_digest(torch.tensor(cells))],
                 questions={key:trace})
    sel = dict(**trace, ref_anchors=ri.tolist(), query_cells=cells, row_hashes=proof["rows"], support="R2",
               support_view_id="normal", source="origin", source_hash="3"*64)
    inp = dict(rows_query=12, rows_ref=16, length=84, text_tokens=56, stem_tokens=16, option_tokens=0,
               query_index=[i+593 for i in cells])
    a = dict(ids=[YES, EOS[0]], steps=2, text="Yes", first_token=YES, library_token=NO, decode_first=104,
             bf16_tie=True, decode_ok=True, stop="eos", first_in_candidates=True,
             top=[[YES, NO, 100, 101, 102], [5., 5., 2., 1., 0.]])
    base = dict(q, body_sha256=check.sha(q["body"].encode()), asked_id=key, variant="r2", support="R2",
                test="inc-native", status="passed", arm=check.c.ARM, selection=sel, input=inp, answer=a,
                scores=dict(Yes=math.log(.6), No=math.log(.4)), margin=math.log(.6)-math.log(.4))
    new = dict(copy.deepcopy(base), key=[check.c.ARM, "a", key], test="inc-regrid", seconds=.5, mode="a")
    return new, base, q, proof


class RegridAcceptance(unittest.TestCase):
    def test_compact_anchors_are_not_coverage(self):
        selected = [0, 1, 2, 11, 12, 13, 14, 15, 16, 24, 132, 143]
        anchors, cells = check.footprint("c", selected)
        self.assertEqual(anchors[:5], [0, 2, 4, 22, 48])
        self.assertEqual(anchors[-2:], [528, 550])
        self.assertEqual(cells, [i for i in range(576) if 12*(i//48)+(i%24)//2 in selected])
        self.assertIn(575, cells)
        self.assertNotIn(575, anchors)
        self.assertEqual(check.footprint("b", selected), (selected, selected))
        for ids in (selected[::-1], selected[:-1]+[144], selected[:-1]+[132]):
            with self.assertRaises(AssertionError):
                check.footprint("c", ids)

    def test_visual_evidence_and_corruption(self):
        proof = tower()
        prior = proof["modes"]["a"]["hashes"]
        cost = check.tower(proof, prior, {})
        self.assertEqual([cost[m]["layer_inputs"] for m in check.MODES], [73728, 73728, 18432])
        self.assertEqual([cost[m]["h0_norm"] for m in check.MODES], [10., 8., 8.])
        for mode, field, bad in (("a", "h16", "5"*64), ("c", "recovered", "1"*64),
                                 ("b", "cos", "0"*64), ("c", "xy", prior["xy"]),
                                 ("b", "mean", "3"*64), ("c", "window", prior["window"])):
            corrupted = copy.deepcopy(proof)
            corrupted["modes"][mode]["hashes"][field] = bad
            with self.assertRaises(AssertionError):
                check.tower(corrupted, prior, {})
        unchanged = copy.deepcopy(proof)
        unchanged["dose"].update(relative_l2=0., rms_ratio=1., changed_rows=0, norm_ratio=1., mean_norm=10.)
        unchanged["modes"]["b"]["hashes"]["h0"] = prior["h0"]
        self.assertEqual(check.tower(unchanged, prior, {})["c"]["changed_rows"], 0)
        for mutate in (lambda d:d["dose"].update(rms_ratio=.1),
                       lambda d:d["modes"]["c"].update(patch=576),
                       lambda d:d["modes"]["b"]["blocks"].pop()):
            corrupted = copy.deepcopy(proof)
            mutate(corrupted)
            with self.assertRaises(AssertionError):
                check.tower(corrupted, prior, {})

    def test_stable_grid_and_vote_order(self):
        # Tie 2:2 between the H16 and H24 quadrants, first vote is g24.
        raw = {}
        for layer, offset in (("16", 0), ("24", 78)):
            dev, cos = torch.zeros(144), torch.ones(144)
            dev[offset:offset+4] = .75
            cos[offset:offset+4] = .5
            raw[layer] = dict(dev=dev.tolist(), cos=cos.tolist())
        geo, vote, ids = check.geometry("c", raw)
        self.assertEqual(geo["g16"], dict(score=.5, cells=[0, 1, 2, 3], quadrant="upper-left"))
        self.assertEqual(vote, "lower-right")
        self.assertEqual(ids, list(range(12)))
        raw["16"]["cos"][5] = 0.
        with self.assertRaises(AssertionError):
            check.geometry("c", raw)

    def test_real_worker_schema_and_tampering(self):
        rng = torch.Generator().manual_seed(41)
        def features(n):
            return {k:torch.randn(n*n, *dims, generator=rng).bfloat16()
                    for k, dims in (("h16", (4, 9)), ("h24", (4, 9)), ("z", (11,)))}
        for mode, n in (("b", 24), ("c", 12)):
            _, d = worker.route(features(n), features(n), mode)
            data = check.route(mode, d, {})
            self.assertEqual(len(data["cells"]), 12 if mode == "b" else 48)
            self.assertEqual(data["anchors"], d["cells"])
            for field, value in (("vote", "other"), ("cells", d["cells"][::-1]),
                                 ("selected", d["selected"][::-1]), ("anchors", d["anchors"][::-1])):
                with self.assertRaises(AssertionError):
                    check.route(mode, dict(d, **{field:value}), {})
            d["layers"]["16"]["cos"] = "0"*64
            with self.assertRaises(AssertionError):
                check.route(mode, d, {})

    @patch.object(check, "template", return_value=("4"*64, 56, 16, 0))
    def test_replay_and_reuse_validate_full_input(self, template):
        lm = Mock(prefix="prefix")
        lm.tok.decode.return_value = "Yes"
        new, parent, q, proof = response()
        def run(row):
            return check.answer(row, parent, q, lm, "a", proof, "origin", "3"*64, "normal")
        self.assertEqual(run(new), run(parent))
        self.assertTrue(run(new)["changed_tie"])
        for path, field, bad in (("answer", "ids", [NO, EOS[0]]), ("selection", "pos_sha256", "x"),
                                 ("selection", "row_hashes", []), ("input", "query_index", [])):
            corrupted = copy.deepcopy(new)
            corrupted[path][field] = bad
            with self.assertRaises(AssertionError):
                run(corrupted)
        proof["questions"][q["question_id"]]["template_sha256"] = "x"
        with self.assertRaises(AssertionError):
            run(parent)

    @patch.object(check, "template", return_value=("4"*64, 56, 16, 0))
    def test_new_answer_uses_full_grid_coordinates(self, template):
        lm = Mock(prefix="prefix")
        lm.tok.decode.return_value = "Yes"
        row, parent, q, proof = response()
        cells, _ = check.footprint("c", list(range(12)))
        proof["cells"] = cells
        proof["rows"][3] = tensor_digest(torch.tensor(cells))
        row["mode"] = row["key"][1] = "c"
        row["input"]["query_index"] = [593+i for i in cells]
        row["selection"].update(query_cells=cells, row_hashes=proof["rows"])
        pos = tensor_digest(check.positions(16, torch.tensor(cells), 56)[1])
        row["selection"]["pos_sha256"] = proof["questions"][q["question_id"]]["pos_sha256"] = pos
        def run():
            return check.answer(row, parent, q, lm, "c", proof, "origin", "3"*64, "normal")
        self.assertEqual(run()["budget"], (16, 12))
        row["input"]["query_index"] = parent["input"]["query_index"]
        with self.assertRaises(AssertionError):
            run()

    def test_actual_generation_tie_and_eos(self):
        lm = Mock()
        lm.tok.decode.return_value = "Yes"
        row, _, q, _ = response()
        self.assertEqual(check.decode(row, q, lm, 103)["pred"], "Yes")
        for field, bad in (("library_token", YES), ("decode_first", 65), ("stop", "limit"),
                           ("ids", [YES, 104]), ("first_in_candidates", False)):
            corrupted = copy.deepcopy(row)
            corrupted["answer"][field] = bad
            with self.assertRaises(AssertionError):
                check.decode(corrupted, q, lm, 103)
