import unittest
import numpy as np
import tri_engine as t
import tri_data as td


class TestThree(unittest.TestCase):
    def test_roster(self):
        self.assertEqual(td.COUNT,11790)
        self.assertEqual(sum(v['states']for v in td.axes_table()),13413317940)
        catalog=td.roster()
        self.assertEqual(sum(r['main']for r in catalog),45*225)
        self.assertEqual(len({r['row']for r in catalog if r['B']=='other'}),45*223+3*(30+30+180+5))
        for x,row in zip(td.TRIPLES,catalog,strict=True):
            a,b,c=x
            self.assertEqual(td.TRIPLES[row['G']],(a,b,b))
            self.assertEqual(td.TRIPLES[row['W2']],(a,b,a))
            if row['swap']!='':
                self.assertEqual(td.TRIPLES[row['swap']],(a,c,b))

    def test_actions(self):
        for a,b in td.CHUNKS:
            pairs,left,right,actual,w2=td.layout(a,b)
            l,u,m=td.IDS[a:b].T
            self.assertTrue(np.array_equal(pairs[right[actual],1],np.r_[u,m]))
            self.assertTrue(np.array_equal(pairs[left[actual],1],np.r_[m,u]))
            self.assertTrue(np.array_equal(pairs[right[w2],1],np.r_[u,l]))
            self.assertTrue(np.array_equal(pairs[left[w2],1],np.r_[l,u]))
            self.assertTrue(np.array_equal(pairs[right[w2],0],np.r_[l,l]))
            self.assertTrue(np.array_equal(pairs[left[actual],0],np.r_[l,l]))

    def test_projection(self):
        pair=np.array([[1,2],[1,3],[1,1]],dtype=np.int32)
        gate=np.array([True,False,True,False])
        raw=np.arange(len(gate)*4).reshape(-1,4)
        any_data=(gate,~gate,None,raw,raw,None,np.arange(4),np.arange(4))
        coords={(ph,d):np.ones((4,2))for d in td.DS for ph in ('cal','test')}
        data=td.transform({d:{'a':any_data}for d in td.DS},coords,pair)
        for d in td.DS:
            for j in range(4):
                for k,(a,b)in enumerate(pair):
                    self.assertEqual(data[d]['a'][3][j,k],raw[j,b if gate[j] else a])
                    self.assertEqual(data[d]['a'][4][j,k],raw[j,a if gate[j] else b])

    def test_ties(self):
        q=np.zeros((4,3,7))
        q[:,:,0]=[[4,6,3],[4,5,1],[3,6,4],[1,5,4]]
        s=np.zeros((4,3,6))
        s[:,:,1]=q[:,:,0]
        a=np.array([0,2])
        b=np.array([1,3])
        for d in td.DS:
            z=t.test_change(q,s,d,a,b)
            self.assertTrue(z[:,1].all())
            self.assertEqual(z[:,2,:].tolist(),[[False,False,True],[False,True,False]])
        s[:,:,1]=.5
        s[0,1,1]+=.25*td.TOL
        self.assertFalse(t.test_change(q,s,td.K,a,b).any())
