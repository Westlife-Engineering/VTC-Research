"""Unit checks for the shared event axis, endpoint reversals and masks."""
import unittest
import numpy as np
import cp_core as cc
import cp_data as cd


class Check(unittest.TestCase):
    def test_spread(self):
        data={}
        for d in cd.DS:
            for ph in ('cal','test'):
                x=np.array([[.1],[.6],[.2],[.4],[.4]])
                h=np.array([[False,True,False,True,True]])
                data[ph,d]=dict(values=x,trigger=h)
        z,ax,pos,coords=cd.grid(data,0,0)
        np.testing.assert_array_equal(z,[.4,.6,np.inf])
        for d in cd.DS:
            np.testing.assert_array_equal(z,ax[d][pos[d]])
            np.testing.assert_array_equal(coords['cal',d][:,1],[.4,.6,.4,.4,.4])

    def test_columns(self):
        l,h=cc.order(7)
        np.testing.assert_array_equal(l,np.arange(14))
        self.assertEqual(h.dtype,np.int32)
        np.testing.assert_array_equal(h[l],np.roll(l,7))

    def test_h_collapses_with_outside(self):
        n=4
        bags={}
        products={}
        coords={}
        x=np.arange(4*len(cd.hf.ARMS),dtype=np.float64).reshape(4,-1)
        t=np.zeros(4,np.int8)
        ix=np.arange(4)
        for d in cd.DS:
            products[d]={'fine':(None,None,t,x,x,None,ix,ix)}
            for ph in ('cal','test'):
                bags[ph,d]=dict(trigger=np.array([[False,True,True,False]]))
                coords[ph,d]=np.column_stack([np.zeros(4),np.arange(4)])
        views=cc.design(products,bags,0)
        selected=cc.restrict(views,coords,2,n+2)
        for d in cd.DS:
            a,b,y,c,q,_,i,j=selected[d]['fine']
            for rep,matrix in enumerate((c,q)):
                lo,hi=cd.COLUMNS[2:2+n].T
                np.testing.assert_array_equal(matrix[:,:n],x[:,lo])
                np.testing.assert_array_equal(matrix[[0,3],n:],x[[0,3]][:,lo])
                np.testing.assert_array_equal(matrix[[1,2],n:],x[[1,2]][:,hi])

    def test_bits(self):
        v=np.ones((3,15,3))
        v[0,:,1]=-1
        v[1,12,0]=0
        v[1,14,2]=-1.e-12
        f=cc.omission_ids(v)
        np.testing.assert_array_equal(f,[32767,20480,0])
        np.testing.assert_array_equal(cc.pr.rs.ok(cc.dummy(f,15)),cc.pr.rs.ok(v))

    def test_identity(self):
        self.assertEqual(len(cd.roster()),1274)
        for v in cd.roster():
            self.assertEqual(cd.DIRECTIONS[v['reverse_row']],v['reverse'])
            self.assertEqual(cd.PAIRS[v['row']],(v['low'],v['high']))


if __name__=='__main__':
    unittest.main()
