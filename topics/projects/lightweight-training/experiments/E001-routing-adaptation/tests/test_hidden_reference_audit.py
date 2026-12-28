"""K8 independent B3 bytes, causality and tamper checks. No GPU data."""
import unittest

import torch

from lt import hidden_reference as ref, hidden_reference_audit as a


class HiddenReferenceAudit(unittest.TestCase):
    def test_masks(self):
        lengths = (97,122,117)
        start = 19
        idx = torch.arange(64)*4
        for loc in (list(range(16)),list(range(0,64,4)),list(range(48,64))):
            batch = [(torch.zeros((n,2),dtype=torch.bfloat16),torch.empty((3,n)),[],
                      [(1,17),(start,start+64)]) for n in lengths]
            _,bank = ref.masks(batch,idx,idx[loc],4)
            expected = a.masks(lengths,start,loc)
            self.assertEqual(expected,{k:a.signature(v) for k,v in bank.items()})
            self.assertNotEqual(expected,a.masks(lengths[::-1],start,loc))
            self.assertNotEqual(expected,a.masks(lengths,start+1,loc))
        for lens,loc in ((lengths+(97,),list(range(16))),(lengths,[0]*16),
                         ((97,83,117),list(range(16)))):
            with self.assertRaises(ValueError):
                a.masks(lens,start,loc)

    def test_scope(self):
        a.source(a.EXP)
        c = dict(a.expected(),source_dir="/unused",source_hash="x",commit="x",
                 env_hash=a.digest(a.ROOT/"provenance/pip.freeze"))
        a.protocol(c)
        for changes in (dict(fields=["vis","type","loc","binding"]),dict(k=16),dict(key_depth="wide"),
                        dict(stop=16),dict(panels=["dev1"]),dict(init_sha256="0"*64)):
            with self.assertRaises(ValueError):
                a.protocol(dict(c,**changes))

    def test_block(self):
        rng = torch.Generator().manual_seed(21)
        h = torch.randn(3,1,16,3584,generator=rng).bfloat16().repeat(1,3,1,1)
        loc = [0,1]+list(range(8,22))
        h[2,:,:2] = h[1,:,:2]
        info = dict(**ref.diagnostics(h),sha256=a.signature(h))
        stats = a.verify_block(info,loc,h)
        self.assertEqual(stats["no_access"],2)
        self.assertTrue(stats["questions_identical"])
        self.assertEqual(stats["no_access_max"],0)
        for changes in (dict(sha256="a"*64),dict(common=3.),dict(max=0.),
                        dict(length_drift=.5),dict(question_spread=float("nan"))):
            with self.assertRaises(ValueError):
                a.verify_block(dict(info,**changes),loc,h)
        h[2,0,0,0] += 1
        # A valid checksum and valid moments must not hide an impossible prefix effect.
        with self.assertRaisesRegex(ValueError,"causally inaccessible"):
            a.verify_block(dict(**ref.diagnostics(h),sha256=a.signature(h)),loc,h)

    def test_small_effect(self):
        generator = torch.Generator().manual_seed(22)
        h = torch.randn(1,1,16,3584,generator=generator).bfloat16().repeat(3,3,1,1)
        h[2,:,1:,0] += .125
        info = dict(**ref.diagnostics(h),sha256=a.signature(h))
        x = a.verify_block(info,[0]+list(range(9,24)),h)
        self.assertGreater(x["with_access_mean"],0)
        self.assertLess(x["max_error"],2e-8)
        h[0,0,0] = 0.
        with self.assertRaises(ValueError):
            a.diagnostic(h)

    def test_link(self):
        pack = dict(embedded=["0"*64]*3,lengths=[100,130,120],positions=["4"*64]*3)
        base = dict(group="g",short_pack=pack,long_pack=pack,core_in_long=list(range(16)),
                    masks={"open":"3"*64})
        r = dict(base,embedding_max=0.,embedding_changed=0,blocks={str(k):{} for k in a.BLOCKS},
                 logits={m:"2"*64 for m in a.MODES})
        self.assertEqual(a.check_record(r,base)["short_pack_cpu_matches"],3)
        for changes in (dict(masks={}),dict(embedding_max=1.),dict(group="other"),
                        dict(long_pack=dict(pack,positions=["1"*64]*3)),dict(core_in_long=[0]*16)):
            with self.assertRaises(ValueError):
                a.check_record(dict(r,**changes),base)


if __name__=="__main__":
    unittest.main()
