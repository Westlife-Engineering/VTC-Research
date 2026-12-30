import unittest
import numpy as np
import torch
from e002.inc_mid import route as mid
from e002.inc_triage import calibrate,route,decision,FIXED,SHORT,LONG
from e002.features import TAPS
from e002.inc_account import intervals


class Decisions(unittest.TestCase):
    def test_unseen_product(self):
        rows={i:dict(n=str(i),product="a",t10="18") for i in range(21)}
        rows[21]=dict(n="321",product="held",t10="18")
        config=calibrate({a:rows for a in FIXED},rows,"held",10)
        self.assertEqual(config["t"][SHORT],18)
        rows[21]["n"]="-313"
        self.assertEqual(config,calibrate({a:rows for a in FIXED},rows,"held",10))
        self.assertEqual(config["confirm"],15)
        self.assertTrue(route({SHORT:18.1},0,config)["border"])
        self.assertFalse(route({SHORT:19},15,config)["visual"])

    def test_gate(self):
        y=dict(n="18",N_binary_pred="")
        self.assertEqual(decision(y,"N",18,0),"invalid")
        self.assertEqual(decision(y,"N",18,10),"No")

    def test_overlap(self):
        result=intervals([(1,4),(2,3),(2,5),(7,10)])
        self.assertEqual(result["busy_s"],7)
        self.assertEqual(result["uncovered_s"],2)

    def test_partition(self):
        z=torch.randn(576,16,generator=torch.Generator().manual_seed(42)).bfloat16()
        x=dict(z=z,dev=torch.randn(len(TAPS),576))
        for n,name,size in [(14,"q16",72),(15,"late24",24)]:
            a,b=[mid(name+"."+k+str(n*n),x,z,"a") for k in ["raw","avg"]]
            self.assertEqual(len(a[0]),n**2)
            self.assertEqual(len(a[2]),size)
            self.assertTrue(torch.equal(a[0],z[a[1]]))
            for i in (1,2,3):
                self.assertTrue(torch.equal(a[i],b[i]))
            axis=a[4]["reference"]["axis_segments"]
            mass=torch.tensor(np.outer(axis,axis)).flatten()
            self.assertEqual(mass.sum(),576)
            self.assertLess((b[0].float().T@mass.float()/576-z.float().mean(0)).abs().max(),.002)
