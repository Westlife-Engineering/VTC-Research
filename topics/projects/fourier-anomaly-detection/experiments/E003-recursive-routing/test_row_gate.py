import unittest
import numpy as np
import row_gate as rg
import row_verify as rv


class GateTest(unittest.TestCase):
    def test_column_identity(self):
        x=np.tile(np.arange(rv.SHAPE[0],dtype=np.float32)[:,None],(1,576))
        self.assertEqual(rv.SHAPE,(25,576))
        for i,mode in enumerate(rv.ALL):
            full=rv.four(x,mode)
            self.assertEqual(full.shape,(4,576))
            self.assertEqual(full[:,4].tolist(),[0,3*i+1,3*i+2,3*i+3])
            full[1]=0.
            self.assertEqual(x[3*i+1,7],3*i+1)
        with self.assertRaises(AssertionError):
            rv.four(x,"missing")

    def test_gate_reference(self):
        rng=np.random.RandomState(42)
        for n in (12,32):
            library=rng.rand(n,4,576).astype("f4")
            pre,info=rg.fit(library)
            self.assertEqual(info["examples"],n)
            self.assertEqual(info["normal_sha"],rv.sha_array(library))
            check=rg.ref.estimate(library)
            for q in [np.zeros_like(library[0]),np.full_like(library[0],2),library[1]]:
                scored=rg.score(q,pre)
                branch,_,signal=rg.ref.route(q,check)
                self.assertEqual(scored["pkb"],(branch=="H",signal["PKB0131"]))
                self.assertEqual(set(scored),set(rg.BGS))
                self.assertIs(type(scored["no_mean"][0]),bool)

    def test_witness(self):
        a=np.zeros((4,576),dtype="f4")
        b=a.copy()
        self.assertEqual(rv.compare(a,b),(0,0.))
        b[2,9]=1e-6
        self.assertEqual(rv.compare(a,b)[0],1)
        b[0,9]=1e-7
        with self.assertRaises(AssertionError):rv.compare(a,b)
        b[0,9]=0;b[3,0]=.01
        with self.assertRaises(AssertionError):rv.compare(a,b)

    def test_names(self):
        names=rg.names("G22")+rg.names("G24")
        self.assertEqual(len(names),16)
        self.assertEqual(len(set(names)),16)
        self.assertEqual(names[-1],"r24_shift_mean_no_mean")
        self.assertEqual(names[0],"r22_whole_pkb")


if __name__=="__main__":
    unittest.main()
