"""CPU synthetic tests for all-length D6.4 reader interventions."""
import unittest
from types import SimpleNamespace

import torch

from e002 import inc_readers as original, inc_readers_x as r, inc_readers_x_check as audit
from e002.config import IMAGE_TOKEN, VISION_END, VISION_START


def template(length):
    ids = [0]*14+[VISION_START]+[IMAGE_TOKEN]*576+[VISION_END,VISION_START]
    ids += [IMAGE_TOKEN]*576+[VISION_END]+[0]*(length-618)
    q = torch.arange(24)*3
    return SimpleNamespace(input_ids=torch.tensor([ids]),embeds=torch.zeros(1,length,8),pred_row=length-1,
                           ref_rows=torch.arange(15,591),query_rows=torch.arange(593,617),
                           stem_rows=torch.arange(632,648),option_rows=torch.arange(648,length-8),
                           index=(torch.arange(15,591),593+q),pos=audit.positions(q.tolist(),length))


def tensors(length):
    rng = torch.Generator().manual_seed(39)
    return [torch.randn(1,h,n,8,generator=rng) for h,n in ((4,length-591),(2,length),(2,length))]


class ReaderXTests(unittest.TestCase):
    def test_layout_and_coordinates(self):
        for kind,length in (("binary",656),("type",704),("location",685)):
            p = template(length)
            self.assertEqual(r.layout(p,range(0,72,3),kind)["T"],[617,length])
            self.assertEqual(p.pos[0,0,617].item(),65)
            self.assertEqual(int(p.pos.max())+1,length-552)
            self.assertEqual(p.pos[:,0,593+12].tolist(),[41,42,53])
            p.stem_rows[0] = 617
            with self.assertRaises(AssertionError):
                r.layout(p,range(0,72,3),kind)

    def test_mask_and_binary_parity(self):
        for length in (656,685,704):
            keep = r.columns(length,"cpu")
            valid = torch.ones(length,dtype=torch.bool)
            valid[15:591] = False
            valid[15:591].view(24,24)[::3,::3] = True
            q,k,v = tensors(length)
            future = torch.arange(length)>torch.arange(591,length)[:,None]
            scores = q@k.repeat_interleave(2,1).transpose(2,3)*.31
            for arm in r.ARMS:
                args = (r.kv.suffix_sdpa,arm,keep,q,k,v,2,.31)
                out,changed = r.mix(*args)
                if length==656:
                    self.assertTrue(torch.equal(original.mix(*args)[0],out))
                use = torch.tensor([arm[i]=="1" for i in [0]*2+[1]*24+[2]*(length-617)])
                allowed = (valid[None,:]|use[:,None]) & ~future
                expected = scores.masked_fill(~allowed,-torch.inf).softmax(-1)@v.repeat_interleave(2,1)
                torch.testing.assert_close(out,expected.transpose(1,2))
                self.assertTrue(torch.equal(changed[0],use))
                self.assertTrue(torch.equal(changed[1],~use))
                altered = v.clone()
                altered[:,:,617:] += 100
                alt,_ = r.mix(r.kv.suffix_sdpa,arm,keep,q,k,altered,2,.31)
                self.assertTrue(torch.equal(out[:,:26],alt[:,:26]))
                self.assertFalse(torch.equal(out[:,-1],alt[:,-1]))

    def test_dense_decode_and_checks(self):
        class Text(torch.nn.Module):
            def forward(self,**kw):
                return kw["past_key_values"]
        lm = SimpleNamespace(text=Text())
        pack = template(690)
        q,k,v = tensors(690)
        bank = dict(data=[(k[:,:,:591],v[:,:,:591])]*28,prefix=["a","b"],full_hash="c")
        kv = r.kv
        orig = kv.suffix_sdpa
        with r.readers(lm,pack,bank,"110") as trace:
            track = lm.text(inputs_embeds=pack.embeds,position_ids=pack.pos,use_cache=True)
            for i in range(28):
                key,val = track.update(k[:,:,591:],v[:,:,591:],i)
                mod = SimpleNamespace(layer_idx=i,num_key_value_groups=2)
                kv.engine.ALL_ATTENTION_FUNCTIONS[kv.engine.ATTENTION_NAME](mod,q,key,val,scaling=.31)
            lm.text(inputs_embeds=pack.embeds[:,:1],past_key_values=track,use_cache=True)
            for i in range(28):
                key,val = track.update(k[:,:,:1],v[:,:,:1],i)
                self.assertEqual(key.size(2),691)
        self.assertEqual(audit.check_trace("110",trace,2,690),[56,672,73*28])
        for arm,n in (("001",690),("110",656)):
            with self.assertRaises(AssertionError):
                audit.check_trace(arm,trace,2,n)
        with self.assertRaises(RuntimeError):
            with r.readers(lm,pack,bank,"001"):
                raise RuntimeError()
        self.assertIs(kv.suffix_sdpa,orig)
        self.assertFalse(lm.text._forward_pre_hooks)

    def test_pair_replay_and_absent_location(self):
        qs = {i:[dict(question_id=f"{i}_{j}") for j in range(n)] for i,n in [(0,5),(1,6)]}
        self.assertEqual(len(r.expected([0,1],qs,"R1")),5*5+6*3)
        keys = r.expected([1,0],qs,"R2")
        self.assertEqual(len(keys),6*5+5*3)
        self.assertTrue(all(v=="r2" and (a in r.MAIN or q.startswith("1_")) for a,v,q in keys))
        case = dict(N_binary=1,N_type=1,N_location=1,N_joint=1,V_binary=1,V_type=1)
        audit.annotate_case(case)
        self.assertEqual(case["both_type"],1)
        self.assertNotIn("both_all",case)
        self.assertNotIn("both_location",case)
