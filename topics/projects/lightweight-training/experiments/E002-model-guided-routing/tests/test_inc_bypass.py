"""Z3 CPU fixtures. Only library layout methods and synthetic local blocks are used."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from e002 import inc_bypass as worker, inc_bypass_vision as vision, inc_bypass_check as check
from e002.runlog import tensor_digest
from tests.test_inc_regrid import Layout, pixels, features
from tests.test_inc_regrid_check import response


class Transform(nn.Module):
    """A nonlinear phase-sensitive local update or an intervening full-grid change."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.shapes = []

    def forward(self, x, cu_seqlens, position_embeddings):
        self.shapes.append((len(x), cu_seqlens.tolist()))
        if self.kind == "global":
            return x.roll(-1, 0)
        delta = position_embeddings[0][:, :1]
        return (x.float().square()/256 + 2*delta).bfloat16()


def tower(active):
    vi = Layout()
    vi.dtype = torch.bfloat16
    if active:
        vi.blocks[8] = Transform("local")
        vi.blocks[15] = Transform("global")
        vi.blocks[22] = Transform("local")
    return vi


def simulate(data, phase, mode):
    """Independent scalar-channel reference. Input and output stay in window order."""
    x = data.reshape(576, 4).float()
    if mode == "i":
        return x
    mu = x.mean(dim=1, keepdim=True).bfloat16().float()
    rows = x if mode in ("a", "s") else mu
    raw = (rows.square()/256 + 2*phase).bfloat16()
    if mode == "a":
        return raw.float()
    if mode in ("c", "d"):
        y = raw[:, :1].float()
    else:
        y = raw.float().mean(1, keepdim=True).bfloat16().float()
    if mode == "d":
        return y.expand_as(x)
    return (x + (y-mu)).bfloat16().float()


class Bypass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vi = tower(True)
        cls.outputs, cls.proof = vision.encode(cls.vi, pixels())

    def test_layout_and_actual_calls(self):
        modes = self.proof["modes"]
        costs = check.tower(self.proof, modes["a"]["hashes"], {})
        self.assertEqual(check.MODES, worker.MODES)
        for mode in worker.MODES:
            for key in ("h16","h24","z"):
                t = self.outputs[mode][key]
                old = self.outputs["a"][key]
                n = int((old != t).any(-1).sum())
                self.assertEqual(costs[mode][key+"_vs_a_changed_rows"], n)
                self.assertAlmostEqual(costs[mode][key+"_vs_a_relative_l2"],
                    float((old.float()-t.float()).double().norm()/old.double().norm()), places=5)
        self.assertEqual([costs[k]["layer_inputs"] for k in check.MODES],
                         [73728, 41472, 73728, 73728, 49536, 49536])
        self.assertEqual([costs[k]["blocks"] for k in check.MODES], [32,18,32,32,32,32])
        windows = [(2304, list(range(0,2305,64)))]*3 + [(576, list(range(0,577,16)))]*2
        for index in (8, 22):
            self.assertEqual(self.vi.blocks[index].shapes, windows)
        self.assertEqual(self.vi.blocks[15].shapes, [(2304,[0,2304])]*6)
        self.assertTrue(all(not m._forward_hooks for m in self.vi.modules()))

    def test_both_spans_from_own_entry(self):
        px, grid = pixels()
        order, _ = self.vi.get_window_index(grid)
        entry = px[:, 0].view(576,4)[order]
        # Pull physical y from the raster cell and subpatch row, independently of the worker.
        y = 2*(order//24)[:,None] + torch.tensor([[0,0,1,1]])
        phase = y.float().cos()
        for m in worker.MODES:
            h15 = simulate(entry, phase, m)
            h16 = h15.flatten().roll(-1).view(576,4)
            h24 = simulate(h16, phase, m)
            for key, target in (("h16",h16), ("h24",h24)):
                self.assertTrue(torch.equal(self.outputs[m][key][:,:,0][order], target.bfloat16()), (m,key))
            self.assertTrue(torch.equal(self.outputs[m]["z"][:, :4][order], h24.bfloat16()))
        self.assertTrue(torch.equal(self.outputs["a"]["z"], tower(True)(px, grid)))
        self.assertEqual(len({tensor_digest(f["z"]) for f in self.outputs.values()}), 6)

    def test_zero_update_rounding_signed_zero_and_skip(self):
        x = torch.tensor([[1024., -0.], [1., 1.], [-1024., 3.], [1., 4.03125]],
                         dtype=torch.bfloat16).repeat(576,1)
        for m in worker.MODES:
            noop = Mock(side_effect=lambda t:t)
            out, info = vision._span(x, m, noop)
            self.assertEqual(noop.call_count, int(m != "i"))
            self.assertGreater(info["dose"]["quant_max_abs"], 0)
            if m == "d":
                self.assertTrue(bool((out[:,0] == .5).all()))
                self.assertEqual(info["dose"]["remaining_detail_l2"], 0.)
            else:
                self.assertEqual(tensor_digest(out), tensor_digest(x))
            check._span(m, info)
        with self.assertRaises(AssertionError):
            vision._span(x.float(), "a", lambda t:t)

    def test_corrupt_phases_and_tower_proof(self):
        vi = tower(False)
        rot = vi.rot_pos_emb
        vi.rot_pos_emb = lambda grid: rot(grid).flip(0)
        with self.assertRaises(AssertionError):
            vision.encode(vi, pixels())
        self.assertTrue(all(not m._forward_hooks for m in vi.modules()))
        corruptions = [
            ("c", lambda p:p["vs_a"]["z"].update(changed_rows=577)),
            ("i", lambda p:p["blocks"].__setitem__(8,2304)),
            ("c", lambda p:p["compact_windows"].pop()),
            ("s", lambda p:p["spans"]["8"]["hashes"].update(raw="4"*64)),
            ("c", lambda p:p["hashes"].update(compact_cos="4"*64)),
            ("d", lambda p:p["hashes"].update(compact_xy="0"*64)),
            ("b", lambda p:p["spans"]["16"]["hashes"].update(start="4"*64)),
            ("c", lambda p:p["spans"]["8"]["dose"].update(exit_quant_relative_l2=.001)),
            ("a", lambda p:p["hashes"].update(h24="0"*64)),
            ("d", lambda p:p["spans"]["16"]["dose"].update(remaining_detail_l2=1)),
        ]
        for m, mutate in corruptions:
            damaged = copy.deepcopy(self.proof)
            mutate(damaged["modes"][m])
            with self.assertRaises(AssertionError):
                check.tower(damaged, self.proof["modes"]["a"]["hashes"], {})

    def test_native_coordinates_and_signal_checks(self):
        q, r = features(24, 4), features(24, 3)
        native, top = worker.route(q, r, "a")
        for m in worker.MODES[1:]:
            inputs, proof = worker.route(q, r, m)
            self.assertEqual(proof, top)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(inputs[:4],native[:4])))
            result = check.route(m, proof, {})
            self.assertEqual(result["cells"], proof["selected"])
            self.assertEqual(result["anchors"], proof["cells"])
            self.assertEqual(len(result["cells"]), 12)
            for key, val in (("cells",proof["cells"][::-1]), ("vote","bad")):
                with self.assertRaises(AssertionError):
                    check.route(m, dict(proof, **{key:val}), {})
            proof["arrays"]["16"]["dev"][0] += .01
            with self.assertRaises(AssertionError):
                check.route(m, proof, {})

    def test_pack_all_first_pair_replay(self):
        lm = Mock(prefix="prefix")
        lm.ids_for.return_value = torch.tensor([[1, 2]])
        q = dict(prefix="prefix", body="body", question_id="qid")
        for first in (False, True):
            store, ledger = Mock(), Mock()
            modes = {m: dict(questions={}, cells=[], anchors=[], rows=[]) for m in worker.MODES}
            with patch.object(worker, "assemble", return_value=SimpleNamespace(pos=torch.zeros(3,1,2))) as pack, \
                    patch.object(worker, "answer_record", side_effect=lambda *a:dict(answer=dict(decode_ok=True,steps=2))):
                worker.read_out(SimpleNamespace(lm=lm, device="cpu"), q, "R2", modes, modes,
                                first, "fingerprint", store, ledger)
            self.assertEqual(pack.call_count, 6)
            self.assertEqual([c.args[0][1] for c in store.put.call_args_list], list(worker.MODES[int(not first):]))
            self.assertTrue(all("qid" in p["questions"] for p in modes.values()))

    @patch.object(check, "template", return_value=("4"*64, 56, 16, 0))
    def test_acceptance_parent_and_interventions(self, _):
        lm = Mock(prefix="prefix")
        lm.tok.decode.return_value = "Yes"
        row, parent, q, proof = response()
        row["test"] = "inc-bypass"
        def accept(m, x):
            return check.answer(x, parent, q, lm, m, proof, "origin", "3"*64, "normal")
        self.assertEqual(accept("a",row), accept("a",parent))
        for m in worker.MODES[1:]:
            row["mode"] = row["key"][1] = m
            self.assertTrue(accept(m,row)["changed_tie"])
            with self.assertRaises(AssertionError):
                accept(m,parent)
        row["selection"]["row_hashes"] = []
        with self.assertRaises(AssertionError):
            accept("d",row)
