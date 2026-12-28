import copy
import hashlib
import json
import unittest

import torch

from lt.spatial_intervention import POLICIES, transform


def fixture(k=16, offset=93, idx=None):
    if idx is None:
        idx = torch.randperm(256, generator=torch.Generator().manual_seed(42))[:k].sort().values
    length = 27+k+8
    x = torch.randn(length,19,generator=torch.Generator().manual_seed(12)).bfloat16()
    p = torch.arange(length).repeat(3,1)
    p[:,27:27+k] = offset+torch.stack([idx*0,idx//16,idx%16])
    packed = (x,p,[42,47],[(4,20),(27,27+k)])
    q = dict(idx=idx,z=torch.zeros_like(x[27:27+k]),sources=[[i] for i in idx.tolist()],
             extra=torch.randn(k,8),adapted=x[27:27+k].clone(),
             meta=dict(name="wide",hw=[16,16],k=k,selected_wide=list(range(k))))
    return packed,[dict(idx=torch.arange(16),z=x[4:20].clone()),q]


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def inversions(p):
    return sum(y<x for i,x in enumerate(p) for y in p[i+1:])


class SpatialTest(unittest.TestCase):
    def test_all_arms_preserve_inputs(self):
        for k in (16,64):
            packed,slots = fixture(k)
            before = copy.deepcopy((packed,slots))
            x,p,opts,spans = packed
            a,b = spans[-1]
            for name in POLICIES:
                (out, new, options, new_spans), meta = transform(packed,slots,name,return_meta=True)
                json.dumps(meta,allow_nan=False)
                self.assertEqual(opts,options)
                self.assertEqual(spans,new_spans)
                self.assertEqual(out.dtype,torch.bfloat16)
                self.assertTrue(torch.equal(out[:a],x[:a]) and torch.equal(out[b:],x[b:]))
                self.assertTrue(torch.equal(new[:,:a],p[:,:a]) and torch.equal(new[:,b:],p[:,b:]))
                self.assertTrue(torch.equal(new[0],p[0]))
                self.assertEqual(meta["query_span"],[a,b])
                self.assertEqual(meta["positions_before_sha256"],digest(p))
                self.assertEqual(meta["positions_after_sha256"],digest(new))
                self.assertEqual(meta["before_sha256"],digest(x[a:b]))
                self.assertEqual(meta["after_sha256"],digest(out[a:b]))
                self.assertEqual(meta["reference_sha256"],digest(x[4:20]))
                self.assertEqual(meta["restored_sha256"],digest(x[a:b]))
                perm = torch.tensor(meta["permutation"])
                self.assertTrue(torch.equal(out[a:b][perm.argsort()],x[a:b]))
                self.assertTrue(torch.equal(out[a:b],slots[1]["adapted"][perm]))
                self.assertEqual(slots[1]["idx"][perm].tolist(),meta["source_idx"])
                self.assertEqual(meta["rope_idx"],((new[1,a:b]-93)*16+(new[2,a:b]-93)).tolist())
                self.assertTrue(torch.equal(transform(packed,slots,name)[0],out))
                if name=="identity":
                    self.assertTrue(torch.equal(new,p) and torch.equal(out,x))
            torch.testing.assert_close(packed[:2],before[0][:2],rtol=0,atol=0)
            for key in ("z","idx","extra","adapted"):
                self.assertTrue(torch.equal(slots[1][key],before[1][1][key]))
            for key in ("sources","meta"):
                self.assertEqual(slots[1][key],before[1][1][key])

    def test_dense_flip_then_gather_not_reversal_or_half_swap(self):
        idx = torch.tensor([0,1,7,8,14,15,16,38,43,124,127,128,153,181,244,255])
        packed,slots = fixture(idx=idx)
        chart = torch.arange(256).reshape(16,16)
        for axis,dim in (("h",1),("v",0)):
            mirrored = chart.flip(dim).flatten()[idx]
            self.assertFalse(torch.equal(mirrored,255-idx))
            self.assertFalse(torch.equal(mirrored,idx^(8 if dim==1 else 128)))
            expected_perm = mirrored.argsort()
            self.assertFalse(torch.equal(expected_perm,torch.arange(16).flip(0)))
            for mode in ("rope","order","both"):
                _,meta = transform(packed,slots,mode+"_"+axis,return_meta=True)
                perm = torch.arange(16) if mode=="rope" else expected_perm
                self.assertEqual(perm.tolist(),meta["permutation"])
                self.assertEqual((idx if mode=="order" else mirrored)[perm].tolist(),meta["rope_idx"])
                original = torch.tensor(meta["source_idx"])
                actual = torch.tensor(meta["rope_idx"])
                def quadrant(i):
                    return (i//128)*2+(i%16)//8
                bit = 0 if mode=="order" else (1 if dim==1 else 2)
                self.assertTrue(torch.equal(quadrant(original)^bit,quadrant(actual)))

    def test_factorial_permutations_and_no_op(self):
        for idx in (16*torch.arange(16)+3,torch.arange(16),None):
            packed,slots = fixture(idx=idx)
            arms = {p:transform(packed,slots,p,return_meta=True) for p in POLICIES}
            n = 0
            for axis in ("h","v"):
                a,b,c = [arms[t+"_"+axis] for t in ("rope","order","both")]
                perm = b[1]["permutation"]
                self.assertEqual(perm,c[1]["permutation"])
                self.assertTrue(torch.equal(a[0][0],packed[0]))
                self.assertTrue(torch.equal(b[0][0],c[0][0]))
                self.assertTrue(torch.equal(a[0][1][:,27:43][:,perm],c[0][1][:,27:43]))
                n += inversions(perm)
            self.assertEqual(n,120)
            if idx is not None:
                no_op = "order_v" if idx.max()<16 else "order_h"
                self.assertTrue(torch.equal(arms[no_op][0][0],packed[0]))
                self.assertTrue(torch.equal(arms[no_op][0][1],packed[1]))

    def test_fail_closed_on_source_or_coordinate_drift(self):
        for variant in ("shift","duplicate","group","budget","name","policy"):
            p,s = fixture()
            if variant=="shift":
                p[1][1,30] += 1
            elif variant=="duplicate":
                s[1]["idx"][1] = s[1]["idx"][0]
            elif variant=="group":
                s[1]["sources"][0].append(3)
            elif variant=="budget":
                p[3][0] = (5,20)
            elif variant=="name":
                s[1]["meta"]["name"]="pool"
            with self.assertRaises(ValueError):
                transform(p,s,"rope_xy" if variant=="policy" else "both_h")


if __name__=="__main__":
    unittest.main()
