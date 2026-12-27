"""Check R28 with an independent scalar list oracle, including no disagreement and exact ties."""
import unittest
import hashlib
import numpy as np
import disputed as m


def oracle(a,chosen,visual,arm):
    s=sorted(range(len(a)),key=lambda i:(-float(a[i]),i))[:192]
    core=set(s)&set(chosen)
    center=int(s[0])
    def distance(i):return (i//24-center//24)**2+(i%24-center%24)**2
    result=list(core)
    for name,seq,mode in zip(("S","J"),(s,list(chosen)),m.MODES[arm],strict=True):
        x=sorted((int(i) for i in seq if i not in core),key=lambda i:(-float(a[i]),i))
        for j in range(len(x)//2):
            i,k=x[2*j:2*j+2]
            if mode=="top":index=0
            if mode=="near":index=int(distance(k)<distance(i))
            if mode=="far":index=int(distance(k)>distance(i))
            if mode=="blind":
                u="42|R28|%s|%s|%d"%(visual,name,j)
                index=hashlib.sha256(u.encode()).digest()[0]%2
            result.append((i,k)[index])
        if name=="J" and len(x)%2:result.append(x[-1])
    return sorted(result,key=lambda i:(-float(a[i]),i))


class Disputed(unittest.TestCase):
    def test_order(self):
        gen=np.random.default_rng(42)
        for n in (1,6,576):
            a=gen.integers(n,size=576).astype(np.float32)
            s=np.argsort(-a,kind="stable")
            for count in (0,1,2,3,4,37,190,191):
                j=np.r_[s[:192-count],s[192:192+count]]
                visual=hashlib.sha256(j.tobytes()).hexdigest()
                p=m.pool(a,j,visual)
                self.assertEqual(p["m"],count)
                for arm in m.ARMS:
                    chosen=m.pick(p,arm)
                    self.assertEqual(chosen.tolist(),oracle(a,j,visual,arm))
                    self.assertEqual(m.describe(p,arm)["changed_vs_j"],count//2)
                for side in ("S","J"):
                    ids=p["sides"][side]
                    self.assertTrue((p["d"][ids["near"]]<=p["d"][ids["far"]]).all())
                    self.assertEqual(int((ids["near"]!=ids["far"]).sum()),p["meta"][side]["changed"])
                if count<=1:
                    self.assertEqual(set(m.pick(p,"r28_blind")),set(j))

    def test_reject(self):
        a=np.arange(576,dtype=np.float32)
        v="1"*64
        j=np.argsort(-a)[:192]
        for q in (j[::-1],np.zeros_like(j),np.arange(192),j[:180]):
            with self.assertRaises(AssertionError):m.pool(a,q,v)

    def test_equal_distances(self):
        a=np.zeros(576,np.float32);a[25]=2
        s=np.argsort(-a,kind="stable")[:192]
        j=np.r_[s[(s!=1)&(s!=24)],[300,301]]
        p=m.pool(a,j,"a"*64)
        left=p["sides"]["S"]
        self.assertEqual(int(left["near"][0]),1)
        self.assertEqual(int(left["far"][0]),1)
        self.assertEqual(p["meta"]["S"]["changed"],0)
