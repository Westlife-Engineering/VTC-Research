import unittest
import numpy as np
import tri_data as td
import tri_identify as u


class Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        td.install()
        cls.tables,cls.columns,cls.expected=u.census()

    def test_domain(self):
        lines=np.arange(2*u.L,dtype=np.int32)
        total=0
        for k,p in self.tables.items():
            full=np.column_stack((lines,np.zeros_like(lines),np.zeros_like(lines),np.full_like(lines,p[1].shape[1]-1)))
            domain,counts=u.dedup(k,p,full,self.columns)
            np.testing.assert_array_equal(domain,counts)
            total+=int(domain.sum())
        self.assertEqual(total,self.expected['all'])
        self.assertLess(total,13413317940)
        print('representatives',self.expected,flush=True)

    def test_swaps(self):
        ix=np.array([j for j,(a,b,c)in enumerate(td.TRIPLES)if b!=c and (a,c,b)in td.NUM])
        rev=np.array([td.NUM[td.TRIPLES[j][0],td.TRIPLES[j][2],td.TRIPLES[j][1]]for j in ix])
        self.assertGreater(len(ix),0)
        for k in ('H01-CP15','H03-CP30','H13-CP34'):
            p=self.tables[k]
            size=p[1].shape[1]
            for a in (0,1,size//2,size-1):
                state=np.full_like(ix,a)
                left,mask=u.codes(p,ix,state)
                right,other=u.codes(p,u.L+rev,state)
                np.testing.assert_array_equal(left,right)
                np.testing.assert_array_equal(mask,other)
                self.assertEqual(bool(mask.any()),k[:3]!='H13'and a not in (0,size-1))

    def test_raw_equality(self):
        stamp,h,x,_=u.m.basis()
        raw,lookup={},{}
        cases=np.r_[0,1,2,373,5967,688,td.FIRST[5967],td.SAME[5967],u.L-2,u.L-1]
        for key in ('H01-CP15','H03-CP30','H04-CP48','H13-CP15','H13-CP30'):
            g,j=td.KEYS[u.KEYS.index(key)]
            z=np.r_[np.unique(x[h[g],j]),np.inf]
            p=self.tables[key]
            lines=np.r_[cases,cases+u.L]
            for a in (0,1,10,len(z)//2,len(z)-1):
                ids,multi=u.codes(p,lines,np.full_like(lines,a))
                for pos,c,m in zip(lines,ids,multi,strict=True):
                    q=td.IDS[pos%u.L]
                    target=x[:,j]>=z[a]
                    value=np.where(h[g],np.where(target if pos<u.L else ~target,q[1],q[2]),q[0])
                    assignment=value.astype(np.uint8).tobytes()
                    self.assertEqual(np.unique(value).size==3,m)
                    self.assertEqual(raw.setdefault(assignment,c),c)
                    self.assertEqual(lookup.setdefault(c,assignment),assignment)
        self.assertEqual(len(raw),len(lookup))


if __name__=='__main__':
    unittest.main()
