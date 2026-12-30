"""CPU-only synthetic checks. No model or dataset required."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from e002 import inc_focus as f


def synthetic(arm, heads=28):
    gen = torch.Generator().manual_seed(97)
    n = 120
    data = SimpleNamespace(embeds=torch.empty(1,n,8), pred_row=n-1,
                           ref_rows=torch.arange(15,79), query_rows=torch.arange(81,105))
    groups = dict(A=[106,107], B=[109,110], C=[112,113], D=[115,116])
    cells = torch.arange(24)*24
    q, k, v = [torch.randn(1,h,n,8,generator=gen).bfloat16() for h in (heads,heads//2,heads//2)]
    base = torch.zeros(1,n,heads,8,dtype=torch.bfloat16)
    module = SimpleNamespace(layer_idx=0,num_key_value_groups=2)
    table, name = f.engine.ALL_ATTENTION_FUNCTIONS, f.engine.ATTENTION_NAME
    # Keep the stock registration and stub only SDPA, exercising the same dispatcher as LM.answer.
    with patch.object(f.engine, "sdpa_attention_forward", return_value=(base,None)):
        with f.intervene(data,groups,cells,arm) as log:
            for layer in range(1,29):
                module.layer_idx = layer-1
                out, _ = table[name](module,q,k,v,None,scaling=8**-.5)
                assert torch.equal(out[:,:-1],base[:,:-1])
                if layer not in f.LAYERS or arm == "identity":
                    assert torch.equal(out,base)
                else:
                    assert not torch.equal(out,base)
            module.layer_idx = 14
            assert table[name](module,q[:,:,:1],k,v,None,scaling=8**-.5)[0] is base
    assert table[name] is f.engine._attention
    return log


class Focus(unittest.TestCase):
    def test_scope_and_gqa(self):
        for arm in f.ARMS:
            log = synthetic(arm)
            self.assertEqual([r["layer"] for r in log], list(f.LAYERS))
            self.assertTrue(all(r["mass_error"] < 1e-6 and r["multiset_error"] == 0 for r in log))

    def test_restore_on_error(self):
        p = SimpleNamespace(embeds=torch.empty(1,120,8), pred_row=119,
                            ref_rows=torch.arange(15,79), query_rows=torch.arange(81,105))
        with self.assertRaisesRegex(ValueError, "missing"):
            with f.intervene(p, dict(A=[111]), torch.arange(24), "focus"):
                pass
        self.assertIs(f.engine.ALL_ATTENTION_FUNCTIONS[f.engine.ATTENTION_NAME], f.engine._attention)

    def test_group_permutation(self):
        stock = torch.arange(1,25).float().flip(0)[None]/601
        score = torch.stack([torch.arange(24), torch.arange(24).flip(0)])
        focus, _ = f.redistribute(stock, score, "focus")
        noreference, _ = f.redistribute(stock, score, "no-ref")
        shuffled, proposal = f.redistribute(stock, score, "shuffle")
        self.assertTrue(torch.equal(focus,proposal))
        self.assertTrue(torch.equal(focus.reshape(-1,4).roll(-1,1).reshape(1,24), shuffled))
        self.assertFalse(torch.equal(noreference,focus))
        for target in (focus,noreference,shuffled):
            self.assertAlmostEqual(float(target.sum()),float(stock.sum()),places=6)
        tied, _ = f.redistribute(stock, score*0, "focus")
        torch.testing.assert_close(tied, stock)

    def test_equal_option_weight_and_reference(self):
        data = torch.randn(4,4,88,generator=torch.Generator().manual_seed(37))
        zones = torch.arange(24)
        actual = f.specificity(data,[1]*4,zones)
        duplicated = f.specificity(data[:,[0,0,1,2,3]],[2,1,1,1],zones)
        torch.testing.assert_close(actual,duplicated)
        data[:,:,:64] = 0
        uniform = f.specificity(data,[1]*4,zones)
        torch.testing.assert_close(uniform[0],uniform[1])
        self.assertFalse(torch.equal(actual[0],uniform[0]))
        self.assertTrue(torch.equal(actual[1],uniform[1]))

    def test_content_excludes_none(self):
        tok = SimpleNamespace(encode=lambda s,add_special_tokens: [int(s)])
        ids = torch.zeros(1,1200,dtype=torch.long)
        ids[0,1170:1175] = torch.arange(1,6)
        menu = dict(A="a",B=f.NONE,C="c",D="d",E="e")
        options = dict(zip(menu,"12345"))
        rows = f.content_rows(tok, ids, torch.arange(106,111),menu,options)
        self.assertEqual(rows,dict(A=[106],C=[108],D=[109],E=[110]))
        ids[0,1171] = 1
        with self.assertRaises(ValueError):
            f.content_rows(tok,ids,torch.arange(106,111),menu,options)


class Audit(unittest.TestCase):
    def test_independent_weights_and_corruption(self):
        from e002.inc_focus_check import weights
        for arm in f.ARMS:
            trace = synthetic(arm)
            _, stock, diag = weights(trace,arm)
            self.assertEqual(stock.shape, (7,28,24))
            self.assertLess(diag["max_error"],1e-6)
        trace[0]["target"] = trace[0]["stock"]
        with self.assertRaisesRegex(ValueError, "proposed rule"):
            weights(trace,"shuffle")
        trace[0]["target"] = f.encode_weights(torch.zeros(28,24))
        with self.assertRaisesRegex(ValueError, "mass"):
            weights(trace,"shuffle")
        with self.assertRaisesRegex(ValueError, "coverage"):
            weights(trace[1:],"shuffle")

    def test_same_menu_difference(self):
        from e002.inc_focus_check import effects
        def case(role, arm, change):
            d = change if arm == "focus" else 0
            return dict(role=role,gate=0,correct=False,token_correct=False,non_none=False,invalid=False,
                        tie=False,scores=dict(A=d,B=1,C=4),none="C",letter="C" if role=="normal" else "A",
                        pair="pair",rid=role,product="sample",menu=dict(A="one",B="two",C=f.NONE))
        groups = [{a:case(role,a,d) for a in f.ARMS} for role,d in (("normal",2),("visible",3))]
        result = effects(groups)["focus"]["vs"]["identity"]
        self.assertEqual(result["visible_true"]["mean"],3)
        self.assertEqual(result["normal_same_letter"]["mean"],2)
        self.assertEqual(result["paired_difference"]["mean"],1)
        self.assertEqual(effects(groups[:1])["focus"]["vs"]["identity"]["paired_difference"],dict(n=0))
        groups[0]["identity"]["menu"]["A"] = "tampered"
        with self.assertRaisesRegex(ValueError,"menu"):
            effects(groups)

    def test_two_slot_positions(self):
        from e002.inc_focus_check import positions
        p = positions(torch.arange(24)*24, 194)
        self.assertEqual(p.shape, (3,1,194))
        self.assertEqual(p[:,0,78].tolist(), [15,36,36])
        self.assertEqual(p[:,0,79].tolist(), [39]*3)
        self.assertEqual(p[:,0,104].tolist(), [41,64,41])
        self.assertEqual(p[:,0,-1].tolist(), [153]*3)
