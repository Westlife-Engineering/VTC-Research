import unittest
import torch
from transformers import DynamicCache
from prequestion.state import append,stack,strip
from prefixreuse.kvcore import fingerprint


def make(n,v):
    z=(torch.arange(n)[None,None,:,None]+v).expand(1,2,n,8).contiguous().half()
    return ((z,z+2),(z+3,z+5))


class TestPrequestion(unittest.TestCase):
    def test_tail(self):
        for n in (93,142,289):
            source=make(n,0)
            text=strip(source)
            for old,new in zip(source,text,strict=True):
                for a,b in zip(old,new,strict=True):
                    self.assertTrue(torch.equal(a[:,:,-16:],b))
                    self.assertEqual(b.untyped_storage().nbytes(),16*2*8*2)
                    self.assertNotEqual(a.untyped_storage().data_ptr(),b.untyped_storage().data_ptr())
                    a[:,:,:-16]=-123
                    self.assertFalse((b==-123).any().item())
            self.assertEqual(fingerprint(strip(source)),fingerprint(text))

    def test_header_does_not_copy_other_rows(self):
        left=make(76,1000)
        a=make(289,0)
        b=make(142,147)
        self.assertEqual(fingerprint(strip(a)),fingerprint(strip(b)))
        h=append(left,strip(a))
        self.assertEqual(fingerprint(h),fingerprint(append(left,strip(b))))
        self.assertTrue(torch.equal(h[1][1][:,:,:76],left[1][1]))
        self.assertTrue(torch.equal(h[1][1][:,:,76:],a[1][1][:,:,-16:]))
        self.assertEqual(h[1][1].size(2),92)

    def test_bank_permutation(self):
        rows=[make(16,i*100) for i in range(4)]
        p,q=stack(rows),stack(rows[::-1])
        before=fingerprint(p)
        cache=DynamicCache.from_legacy_cache(p)
        for j,kv in enumerate(q):
            for i,t in enumerate(kv):
                self.assertTrue(torch.equal(p[j][i].flip(0),t))
            cache.update(kv[0],kv[1],j)
        self.assertEqual(cache.get_seq_length(),32)
        self.assertEqual(fingerprint(p),before)
