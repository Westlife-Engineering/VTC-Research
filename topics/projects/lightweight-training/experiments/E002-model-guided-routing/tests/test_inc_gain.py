"""Synthetic CPU-only N7 selection, treatment direction, and reuse checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from e002 import inc_gain as gain


class TestGain(unittest.TestCase):
    def test_native_reselects_each_state(self):
        def features(offset):
            h = torch.zeros((576,4,2),dtype=torch.bfloat16)
            h[:,:,0] = 1
            # Shared top 12, with disjoint lower-ranked H16 and H24 tails.
            f = {k:h.clone() for k in ("h16","h24")}
            f["z"] = torch.arange(576,dtype=torch.float32).reshape(-1,1).bfloat16()
            if offset is not None:
                for k,start in (("h16",offset),("h24",offset+60)):
                    f[k][start:start+72] = torch.tensor([1.,1.])
                    f[k][offset+60:offset+72] = torch.tensor([0.,1.])
            return f
        ref = features(None)
        for base in (0,200):
            layouts,score,witness = gain.native_layouts(ref,features(base))
            self.assertEqual(score,1.)
            self.assertEqual(witness["cos16"].count(0.),12)
            self.assertEqual(layouts["all28"][3].tolist(),list(range(base+60,base+72)))
            self.assertEqual(layouts["global"][3].tolist(),list(range(base,base+72)))
            self.assertEqual(layouts["full"][3].tolist(),list(range(576)))
            self.assertEqual(layouts["all28"][1].tolist(),[24*y+x for y in range(0,24,6) for x in range(0,24,6)])
            self.assertTrue(torch.equal(layouts["all28"][0],layouts["global"][0]))

    def test_ad_query_bit_first(self):
        host = SimpleNamespace(device="cpu",pair=lambda a,b,taps:dict(ref=dict(z=a),qry=dict(z=b)))
        def mock_states(label):
            return {s:(label+s,torch.full((576,2),int(s),dtype=torch.bfloat16),None) for s in "01"}
        refs,queries = mock_states("r"),mock_states("q")
        for c in gain.CELLS:
            (route,(r,ri,v,vi,_),info), = gain.layouts(host,"ad",refs,queries,c,Mock())
            self.assertIs(r,refs[c[1]][1])
            self.assertIs(v,queries[c[0]][1])
            self.assertEqual((info["query_pixels"],info["ref_pixels"]),("q"+c[0],"r"+c[1]))
            self.assertEqual((route,info["comparison"],info["g16"]),("ad","off",None))
            self.assertEqual((len(ri),len(vi)),(576,576))
            self.assertEqual(info["row_hashes"][::2],[info["ref_features"]["z"],info["query_features"]["z"]])

    def test_parent_replay_and_physical_alias(self):
        sel = dict(support="R2",support_view_id="ref",ref_anchors=[0],query_cells=[1],
                   row_hashes=["a","b","c","d"],template_sha256="t",pos_sha256="p",
                   embeds_sha256="e",comparison="absent")
        a = dict(decode_ok=True,ids=[1],steps=1,text="Yes",first_token=1,library_token=1,bf16_tie=False)
        row = dict(key=["core12.pool","r2","q"],selection=sel,answer=a,input={},truth_letter="Yes",
                   question_id="q",body_sha256="t",scores={"Yes":0.,"No":-1.},support="R2",margin=1.)
        parents = {("all28","q"):(row,{"line":77})}
        history = {}
        def ask(cell, first=False, **changes):
            return gain.answer(None,None,None,dict(sel,**changes),("all28",cell,"q"),
                               first,parents,history,Mock())
        with patch.object(gain,"answer_record",side_effect=lambda *args:dict(row,selection=args[3])) as gen:
            with self.assertRaisesRegex(ValueError,"00 layout"):
                ask("00",ref_anchors=[2])
            self.assertEqual(ask("00")["reused_from"],row["key"])
            self.assertEqual(ask("10",g16=.5)["reused_from"],["all28","00","q"])
            gen.assert_not_called()
            self.assertIsNone(ask("01",pos_sha256="new")["alias"])
            self.assertEqual(ask("11",pos_sha256="new")["alias"],"01")
            self.assertEqual(gen.call_count,1)
            history.clear()
            self.assertTrue(ask("00",True)["replay"])
            history.clear()
            gen.side_effect = lambda *args:dict(row,margin=-1.)
            with self.assertRaisesRegex(ValueError,"replay"):
                ask("00",True)


if __name__=="__main__":
    unittest.main()
