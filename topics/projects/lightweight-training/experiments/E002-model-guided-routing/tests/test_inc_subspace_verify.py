from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import torch
from e002 import inc_subspace_verify as verify
from e002.inc_account import table


class SubspaceProjectionProof(unittest.TestCase):
    def test_role_energy_and_missing(self):
        basis=torch.zeros((16,32),dtype=torch.bfloat16)
        basis[:15,:15]=torch.eye(15)
        x=torch.zeros((3,32),dtype=torch.bfloat16)
        x[0,0]=2
        x[1,16]=3
        y=torch.zeros_like(x)
        modified=x.clone()
        modified[0,0]=4
        used=torch.tensor([True,True,True])
        rec=verify.measure(x,y,modified,y,basis,used,torch.tensor([True,False,False]))
        self.assertEqual((rec["ignored"],rec["used"],rec["shared"]),(1,2,1))
        self.assertAlmostEqual(rec["pre"],.5)
        self.assertAlmostEqual(rec["post"],2.)
        self.assertAlmostEqual(rec["removed"],-1.5)
        self.assertAlmostEqual(rec["total"],2.5)
        rec=verify.measure(x,y,modified,y,basis,~used,used)
        self.assertIsNone(rec["pre"])
        self.assertIsNone(rec["post"])

    def test_inclusive_bound(self):
        with TemporaryDirectory() as t:
            folder=Path(t)
            main=[]
            dose=[]
            gates={"qwen":True,"ad":False}
            for m in gates:
                for s in ("R1","R2"):
                    for k in ("r_touch-f_touch","r_touch-r_ring"):
                        main.append(dict(model=m,support=s,subset="all",metric=k,n=360,draws=4000,
                                         value=.1,lo=0. if m=="qwen" and s=="R1" else .01))
                    dose.append(dict(model=m,support=s,arm="joint",n=8640,nondegenerate=8208,matched=8554))
            table(folder/"main.csv",main)
            table(folder/"dose.csv",dose)
            verify.validate_gate(folder,dict(gate=gates))
            with self.assertRaises(ValueError):
                verify.validate_gate(folder,dict(gate=dict(qwen=False,ad=False)))
