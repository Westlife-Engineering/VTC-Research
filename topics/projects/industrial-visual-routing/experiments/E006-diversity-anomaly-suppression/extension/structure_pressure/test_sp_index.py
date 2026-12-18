import unittest
import numpy as np
from sp_index import (product,fold,LABELS,TRIPLES,COLUMNS,ADJUST,WIN,BACKGROUND,REF)


class Variants(unittest.TestCase):
    def test_swaps(self):
        rng=np.random.default_rng(77)
        n=57
        seq=rng.choice(55,size=27,replace=False)
        for d in (0,7):
            values=rng.standard_normal((27,len(COLUMNS)+len(ADJUST)))
            values[:,1]=values[:,0]
            values[:6,27]=values[:6,25]
            p=fold.Product('test',seq,13,values,fold.canonical(values),np.zeros(14),[],[],{})
            codes=rng.integers(0,3,(n,62))
            codes[2:4]=codes[0]
            lines=rng.choice(BACKGROUND,n)
            lines[2:4]=lines[0]
            x=dict(line=lines,mask=np.packbits(np.stack((codes>0,codes==1),axis=1),axis=2))
            ref,ids,book,_=product(p,x,d)
            np.testing.assert_array_equal(ids[0],ids[2])
            np.testing.assert_array_equal(p.recover(book[ref]),values[:,:len(REF)])
            for j,k in enumerate(lines):
                l,u,b=[COLUMNS.index(a)for a in TRIPLES[k]]
                st,one,_,five=[COLUMNS.index(a)for a in WIN]
                def shift(a,y):
                    return len(COLUMNS)+ADJUST.index((COLUMNS[a],COLUMNS[y]))
                true=[]
                for i,branch in enumerate(codes[j,seq+d]):
                    w=[l,u,b][branch]
                    orig=[l,u,st][branch]
                    big=[l,u,five][branch]
                    row=[w,[l,u,l][branch],[l,l,b][branch],[l,u,u][branch],[l,b,b][branch],[l,b,u][branch],
                         orig,[l,u,one][branch],big,l,u,b,[l,shift(l,u),shift(l,b)][branch],
                         [l,u,shift(st,b)][branch],[l,u,shift(five,b)][branch],
                         *([w,orig,w,big] if i<13 else [orig,w,big,w])]
                    true.append(values[i,row])
                np.testing.assert_array_equal(p.recover(book[ids[j]]),np.asarray(true))


if __name__=='__main__':
    unittest.main()
