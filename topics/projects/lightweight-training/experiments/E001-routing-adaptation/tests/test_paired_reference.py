import unittest

import torch

from lt.host import slot_info
from lt.learn import inputs
from lt.paired_reference import affinity, greedy, slots, POLICIES
from lt.routes import Routes


def sample(h=16):
    return dict(hw=(h,h),z=torch.randn(h*h,18).bfloat16(),h16=torch.randn(h*h,4,20).bfloat16())


class ReferenceChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(86)
        self.q,self.r=sample(),sample()
        self.pair=Routes(self.q,[self.r])

    def test_ties_and_reuse(self):
        self.assertEqual(greedy(torch.zeros(3,4)),[0,1,2])
        tied=torch.tensor([[1,3,2,0],[1,3,2,2],[1,3,2,2]],dtype=torch.float)
        self.assertEqual(greedy(tied),[1,2,3])
        tied[0,0]=float('nan')
        with self.assertRaises(AssertionError):
            greedy(tied)

    def test_anchor_and_query_invariants(self):
        c=dict(action='eval',feature='map',ref_k=[16])
        refs={}
        for k in (16,64):
            raw=slot_info(inputs(self.pair,'wide',k,c))
            for p in POLICIES:
                ref,query=inputs(self.pair,'ref_'+p,k,c)
                self.assertEqual(slot_info([query])[0],raw[1])
                keys=ref['idx'].tolist()
                self.assertEqual(len(keys),16)
                self.assertEqual(sorted(set(keys)),keys)
                self.assertEqual(refs.setdefault(p,slot_info([ref])[0]),slot_info([ref])[0])
                if p=='pool':
                    self.assertEqual(slot_info([ref])[0],raw[0])
                elif p=='grid':
                    self.assertEqual(keys,[16*i+j for i in (2,6,10,14) for j in (2,6,10,14)])
                else:
                    self.assertTrue(set(ref['meta']['ordered_query'])<=set(query['idx'].tolist()))
                for j,(i,source) in enumerate(zip(keys,ref['sources'],strict=True)):
                    if p not in ('blur','pool'):
                        self.assertEqual(i==source[0],p!='shuffle')
                    expected=self.r['z'][list(source)].float().mean(0).bfloat16()
                    self.assertTrue(torch.equal(expected,ref['z'][j]))
        self.assertEqual(refs['aligned']['idx'],refs['shuffle']['idx'])
        self.assertEqual(refs['aligned']['idx'],refs['blur']['idx'])
        self.assertNotEqual(refs['aligned']['feature_sha256'],refs['shuffle']['feature_sha256'])

    def test_identical_image_and_leave_center_out(self):
        ordered=[2,32,57,188,255]
        same=Routes(self.r,[self.r])
        for p in ('ring','match'):
            self.assertEqual(greedy(affinity(same,ordered,p)),ordered)
        old=affinity(self.pair,ordered,'ring').clone()
        self.q['h16'][57].neg_()
        new=affinity(self.pair,ordered,'ring')
        torch.testing.assert_close(old[2],new[2],atol=1e-6,rtol=0.)

    def test_protocol(self):
        for pair,k,ref in ((self.pair,17,[16]),(self.pair,64,[8]),
                           (Routes(self.q,[self.r,self.r]),16,[16])):
            with self.assertRaises(ValueError):
                slots(pair,'ref_match',k,ref)
        with self.assertRaises(AssertionError):
            inputs(self.pair,'ref_shuffle',64,dict(action='train',ref_k=[16]))
