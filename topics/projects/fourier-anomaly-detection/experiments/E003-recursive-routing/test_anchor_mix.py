"""Synthetic counterexamples for the two-by-two addition to R114. No model or data."""
import copy
from types import SimpleNamespace
import unittest

import torch

from anchor_mix_verify import KEYS, MIX, ARM, blocks, bind_outer, signature
from anchor_mix_worker import make_view, attend
from anchor_mix_study import join
from runio import sha_tensor


class SyntheticCross(unittest.TestCase):
    def setUp(self):
        self.q = torch.arange(576*6,dtype=torch.float32).reshape(576,6).bfloat16()
        self.q[3,1] = 0.
        self.y = {"T":self.q+100., "C":-self.q-30.}
        self.ids = list(range(0,576,3))
        self.pair = dict(treated=[0,17,39,48],control=[6,11,12,567])

    def grid(self, pair):
        entries, calls = {}, {}
        views = {}
        for k in KEYS:
            x = make_view(self.q,self.y,pair,k)
            views[k] = x
            for i in range(576):
                anchor = "T" if i in pair["treated"] else ("C" if i in pair["control"] else None)
                a = k[1] if not anchor else (anchor if k[0] == anchor else "Q")
                self.assertTrue(torch.equal(x[i],self.y.get(a,self.q)[i]))
            p = SimpleNamespace(hidden=x[None],qpos=torch.arange(576),query=x)
            entries[k] = attend(p,self.ids,self.q,self.y,pair,k)
            calls[k] = {"active_sha":sha_tensor(x[self.ids])}
        inner = sorted(set(self.ids).intersection(pair["treated"]+pair["control"]))
        outer = sorted(set(self.ids)-set(inner))
        args = ({"blocks":entries,"scores":calls},{a:views[a+"Q"] for a in "QTC"},inner,outer,self.q)
        blocks(*args)
        return args

    def test_complete_grid_and_component_corruption(self):
        args = self.grid(self.pair)
        for name,part in (("TC","active"),("CT","outer"),("CC","inner")):
            bad = copy.deepcopy(args[0])
            bad["blocks"][name][part] = bad["blocks"]["QQ"][part]
            with self.assertRaises(AssertionError):
                blocks(bad,*args[1:])

    def test_transposing_whole_columns_matches_itself_but_not_drop(self):
        info, anchors, inner, outer, q = self.grid(self.pair)
        old = {"k":len(outer)}
        for name, source in (("base",q),("treated",self.y["T"]),("control",self.y["C"])):
            old[name] = {"active_sha":sha_tensor(source[outer])}
        bind_outer(info["blocks"],old,len(outer))
        # Swap every T/C "other" digest; column agreement alone cannot detect it.
        for a in "QTC":
            x,y = info["blocks"][a+"T"],info["blocks"][a+"C"]
            x["outer"],y["outer"] = y["outer"],x["outer"]
        blocks(info,anchors,inner,outer,q)
        with self.assertRaises(AssertionError):
            bind_outer(info["blocks"],old,len(outer))
        with self.assertRaises(AssertionError):
            bind_outer(info["blocks"],old,len(outer)-1)
        empty = {k:{"outer":None} for k in KEYS}
        bind_outer(empty,dict(k=0,base=None,treated=None,control=None),0)
        with self.assertRaises(AssertionError):
            bind_outer(empty,dict(k=0,base=None,treated=old["treated"],control=None),0)

    def test_zero_or_all_anchors(self):
        self.grid(dict(treated=[1,2],control=[4,5]))
        self.grid(dict(treated=self.ids[::2],control=self.ids[1::2]))

    def test_same_layout_wrong_tower_and_bit_flip(self):
        x = make_view(self.q,self.y,self.pair,"TC")
        inp = SimpleNamespace(hidden=x[None],qpos=torch.arange(576),query=x)
        for name in ("TT","CC","CT","CQ","QQ","QC"):
            with self.assertRaises(AssertionError):
                attend(inp,self.ids,self.q,self.y,self.pair,name)
        z = self.q.clone()
        z[3,1] = -0.
        self.assertTrue(torch.equal(z,self.q))
        bad = SimpleNamespace(hidden=z[None],qpos=torch.arange(576),query=z)
        with self.assertRaises(AssertionError):
            attend(bad,self.ids,self.q,self.y,self.pair,"QQ")

    def test_repeat_drops_only_source_reference_and_reuse_names(self):
        new = dict(base={"score":0.5},primary=1,reference="parent",swaps=[
            dict(donor=0,reference="d",scores={"TC":dict(score=1.,readout_arm="first")})])
        old = copy.deepcopy(new)
        old["primary"] = 2
        old["reference"] = "other"
        old["swaps"][0]["reference"] = "e"
        old["swaps"][0]["scores"]["TC"]["readout_arm"] = "fresh"
        self.assertEqual(signature(old),signature(new))
        old["swaps"][0]["scores"]["TC"]["score"] = 2.
        self.assertNotEqual(signature(old),signature(new))

    def test_replay_and_assignment(self):
        old = dict(id="q",role="A",tiny=True,branch="L",base={"R":0.},swaps=[
            dict(donor=i,status="ok",treated_scores={"R":dict(common=1.,local=3.)},
                 control_scores={"R":dict(common=2.,local=4.)}) for i in range(2)])
        new = dict(id="q",role="A",arm=ARM,branch="L",base=dict(score=0.,position_hash="a"),swaps=[
           dict(donor=i,status="ok",energy=dict(treated_energy=3.,control_energy=1.),
                scores={k:dict(score=float(n),yes=0.,no=-float(n),position_hash="a")
                        for n,k in enumerate(KEYS)}) for i in range(2)])
        self.assertEqual(join([old],[new]),dict(images=1,replays=10,crossed=8,skipped=0))
        self.assertEqual([old["swaps"][1]["mix"][k] for k in MIX],[5.,6.,7.,8.])
        wrong = copy.deepcopy(new)
        wrong["swaps"][1]["scores"]["QT"] = new["swaps"][1]["scores"]["QC"]
        with self.assertRaises(AssertionError):
            join([old],[wrong])
        with self.assertRaises(AssertionError):
            join([old],[])
        wrong2 = copy.deepcopy(new)
        wrong2["swaps"][0]["scores"]["TT"]["position_hash"] = "b"
        with self.assertRaises(AssertionError):
            join([old],[wrong2])


if __name__ == "__main__":
    unittest.main()
