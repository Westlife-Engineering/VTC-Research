import unittest
import torch
from e002.features import TAPS
from e002.inc_direct import summarize
from e002.inc_search import route,signal
from e002.inc_weight import correction
from e002.inc_weight_retry import inspect,stabilized


class Search(unittest.TestCase):
    def test_changes_rank(self):
        n=len(TAPS)
        f=dict(z=torch.randn(576,16).bfloat16(),dev=torch.zeros(n,576),top5_cos=torch.ones(n,576,5))
        f["dev"][:,300:324]=.3
        f["dev"][:,100:124]=.4
        f["top5_cos"][:,300:324,0]=.71
        f["top5_cos"][:,100:124,0]=.98
        v=route("g16.avg64",f,f["z"],"q")
        w=route("gap24.avg64",f,f["z"],"q")
        self.assertEqual(v[3].tolist(),list(range(300,324)))
        self.assertEqual(w[3].tolist(),list(range(100,124)))
        self.assertTrue(torch.equal(v[0],w[0]))
        self.assertTrue(torch.equal(v[2],f["z"][300:324]))
        self.assertEqual(summarize(signal(f,"g16").double().numpy(),24)[2].tolist(),v[3].tolist())
        f["top5_cos"][TAPS.index(16),0,0]=.8
        with self.assertRaises(ValueError):
            signal(f,"g16")

    def test_large_common_logit(self):
        # FP32 addition to a large positive logit can lose the low bits of log(9).
        t=48
        q=k=torch.full((2,t,1),256.,dtype=torch.bfloat16)
        v=torch.arange(t).repeat(2,1).unsqueeze(-1).bfloat16()
        ref=torch.tensor([1,2])
        original=correction(q,k,v,ref,1.,9.)
        centered=stabilized(q,k,v,ref,1.,9.)
        self.assertGreater(original[-1].item(),2.e-5)
        self.assertLess(centered[-1].item(),2.e-5)
        self.assertLess(inspect(q,k,ref,1.,9.,*centered[1:3])["observed"],2.e-5)
        self.assertTrue(torch.equal(original[1],centered[1]))
        self.assertTrue(torch.equal(stabilized(q,k,v,ref,1.,1.)[0],torch.zeros_like(centered[0])))
