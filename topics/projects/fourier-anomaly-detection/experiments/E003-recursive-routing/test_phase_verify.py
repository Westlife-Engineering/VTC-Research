"""R140 CPU-only geometry, replay evidence and hook failure tests."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import phase_plan as p
import phase_verify as v
import phase_worker as w
from runio import sha_tensor
from worker import mask_evidence


def example():
    slots = torch.arange(576)+9
    pos = torch.arange(613).expand(3,1,-1).clone()
    pos[0,0,slots] = 9
    pos[1,0,slots] = torch.arange(576)//24+9
    pos[2,0,slots] = torch.arange(576)%24+9
    pos[:,:,585:] -= 552
    ids = torch.arange(613)[None]
    ids[0,slots] = 151655
    hidden = torch.zeros(1,613,3584,dtype=torch.bfloat16)
    hidden[0,:,0] = torch.arange(613).bfloat16()
    hidden[0,:,1] = (torch.arange(613)%24).bfloat16()
    return NS(ref_n=0, shape=(24,24), inputs=ids, mask=torch.ones_like(ids), hidden=hidden,
              qpos=slots, pos=pos, query=hidden[0,slots])


def evidence():
    prompt = example()
    s = dict(id="one", role="A", sha256="e"*64, label=1, target=([0,25,28,575],[1,7,3,2]))
    rec = dict(image=s["sha256"], file="f"*64,signature=w.prompt_signature(prompt))
    layouts = v.grids()
    hashes = v.expected_hashes(prompt.query.view(torch.uint8).numpy(), prompt.pos.numpy(),
                               prompt.qpos.numpy(), layouts)

    def record(a):
        cells = p.POSITIONS[a]
        live = prompt.inputs[0] != 151655
        live[prompt.qpos[cells]] = True
        return dict(id=s["id"],role=s["role"],sha256=s["sha256"],arm=a,action=a,
                    branch="single",readout_arm=a,steps=0,x=None,k=192,selected=cells.copy(),
                    order=cells.copy(),position_hash=sha_tensor(prompt.pos[:,:,live]),
                    active_sha=sha_tensor(prompt.query[cells]),cache_sha=rec["file"],
                    layers=28,projected=229,score=1.,yes=-1.,no=-2.,
                    **rec["signature"],**mask_evidence(s,cells))

    witness = record("uniform")
    old = {k:x for k,x in witness.items() if k not in ("active_sha","cache_sha","layers","projected")}
    return s,rec,old,[record(a) for a in p.ARMS],witness,layouts,hashes


class Phase(unittest.TestCase):
    def test_geometry_and_original_implementation(self):
        from ivt.route import uniform
        grids = v.grids()
        self.assertEqual(grids,p.POSITIONS)
        self.assertEqual(sorted(uniform(24,24,192).tolist()),grids["uniform"])
        self.assertNotIn("uniform",p.ARMS)
        for family in p.FAMILIES:
            blocks = [grids[k] for k in p.fields(family)]
            self.assertEqual(sorted(sum(blocks,[])),list(range(576)))
            for ids in blocks:
                self.assertEqual(ids,sorted(ids))
                y,x = np.divmod(ids,24)
                if family in ("D","M"):
                    for coord in (x,y):
                        self.assertEqual(np.bincount(coord).tolist(),[8]*24)
                else:
                    self.assertEqual(len(set(y if family=="H" else x)),8)
        for name in p.CENTERS:
            self.assertEqual(grids[name],[575-i for i in reversed(grids[name])])

    def test_geometry_hashes_and_historical_score(self):
        args = evidence()
        v.verify_group(*args)
        s, rec, old, batch, _, grids, hashes = args
        v.verify_group(s,rec,old,batch,None,grids,hashes)
        for key, bad in (("id","other"),("role","calibration"),("layers",27),("projected",37),
                         ("order",batch[0]["order"][::-1]),("selected",batch[1]["selected"]),
                         ("active_sha",batch[1]["active_sha"]),("position_hash",batch[1]["position_hash"]),
                         ("hit",99),("defect",576),("coverage",None),("k",48),("score",float("nan")),
                         ("cache_sha","0"*64),("readout_arm","uniform"),("action","uniform")):
            copy = deepcopy(args)
            copy[3][0][key] = bad
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify_group(*copy)
        for which in (2,4):
            copy = deepcopy(args)
            copy[which].update(score=1.,yes=-4.,no=-5.)
            with self.assertRaises(AssertionError):
                v.verify_group(*copy)
        copy = deepcopy(args)
        copy[3][1] = copy[3][0]
        with self.assertRaises(AssertionError):
            v.verify_group(*copy)
        copy = deepcopy(args)
        copy[0]["label"] = 0
        for item in [copy[2],*copy[3],copy[4]]:
            item.update(hit=None,defect=None,coverage=None)
        v.verify_group(*copy)

    @torch.inference_mode()
    def test_real_row_observation_and_cleanup(self):
        prompt = example()
        norms = [torch.nn.Identity() for _ in range(28)]
        head = torch.nn.Identity()
        host = NS(lm=NS(layers=[NS(input_layernorm=t) for t in norms]),model=NS(lm_head=head))
        wanted = p.POSITIONS["g140_M2"]
        for fault in ("none","order","missing","first","text","projection","abort"):
            def fake(host, p0, ids, *, audit):
                self.assertTrue(audit)
                self.assertEqual(ids.tolist(),wanted)
                live = p0.inputs[0]!=151655
                live[p0.qpos[ids]]=True
                x = p0.hidden[:,live]
                if fault=="first":
                    x[0,9,0] += 1
                if fault=="text":
                    x[0,-1,0] = 0
                layers = norms[:]
                if fault=="order":
                    layers[2],layers[3] = layers[3],layers[2]
                if fault=="missing":
                    layers.pop()
                if fault=="abort":
                    raise RuntimeError("stopped")
                for layer in layers:
                    x = layer(x)
                head(x.new_zeros(1).expand(1,37 if fault=="projection" else 229,152064))
                # A separate audit read must not be confused with the primary read.
                norms[0](x)
                return 1.,-1.,-2.,p0.pos[:,:,live]

            with patch.object(w,"score",fake):
                if fault=="none":
                    r = w.read(host,prompt,"g140_M2",wanted,9,True)
                    self.assertEqual(r["active_sha"],sha_tensor(prompt.query[wanted]))
                else:
                    with self.assertRaises(RuntimeError if fault=="abort" else AssertionError):
                        w.read(host,prompt,"g140_M2",wanted,9,True)
            self.assertFalse(head._forward_hooks)
            self.assertTrue(all(not t._forward_pre_hooks for t in norms))


if __name__ == "__main__":
    unittest.main()
