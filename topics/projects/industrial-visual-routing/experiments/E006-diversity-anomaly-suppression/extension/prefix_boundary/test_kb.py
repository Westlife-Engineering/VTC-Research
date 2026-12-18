"""Integer-axis and real prefix tests."""
import unittest
import numpy as np
import sys
import kb_grid as u
import kb_probe as w


class Tests(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(150)
        a,b=(np.array([rng.permutation(576)[:192]for _ in range(48)],np.int16)for _ in (0,1))
        b[0]=a[0]
        b[1]=a[1,::-1]
        b[2]=np.roll(a[2],1)
        x=u.prefixes(a,b)
        reference=np.array([[len(set(i[:k])-set(j[:k]))for k in range(1,193)]for i,j in zip(a,b)])
        self.assertTrue(np.array_equal(x,reference)and np.array_equal(u.prefixes(b,a),x))

    def test_missing(self):
        blocks={k:np.array([[0.,1.,4.]])for k in u.SPLITS}
        axis,native,ix=u.grid(blocks,0)
        self.assertEqual(len(axis),15)
        for key,v in blocks.items():
            self.assertTrue(np.array_equal(v.T<axis,v.T<native[key[1]][ix[key[1]]]))

    def test_layout(self):
        self.assertEqual(len(u.LINES),72)
        self.assertEqual(len(set(u.ENDPOINTS)),78)
        self.assertTrue(np.array_equal(u.ACTIONS[::2,:2],u.ACTIONS[1::2,1::-1]))


def example():
    u.verify_archive()
    prior=u.histories()
    data=u.prepare(prior)
    witness=w.Witness(prior,{})
    for k in (1,24,96,192):
        row,axis,calls=u.tile(data,k-1,witness)
        u.require(row['counts'].shape==(1,72,14) and len(row['u']),'P54 actual scan')
        print(k,len(row['u']),witness.matches,calls,flush=True)
    u.require(witness.matches==1716,'all P52 original checks')
    for key in u.SPLITS:
        ph,d=key
        a=prior[2]
        x=dict(zip(u.base.COLUMNS,u.base.score_source().scores[key].T,strict=True))
        for i,(risk,t,c,l,b) in enumerate(u.SETTINGS):
            for j,col in enumerate(u.PAIRS[i]):
                y=x[u.base.UPPER[j]].copy()
                diffuse=a[f'CP31-{ph}-{d}']<c
                y[diffuse]=x[u.base.BACKGROUNDS[b]][diffuse]
                low=u.cc.histories()[2][f'{risk}-{ph}-{d}']<t
                y[low]=x[u.base.LOWER[l]][low]
                u.require(u.mixture.same_bits(y,data.bank.scores[key][:,u.COLUMNS.index(col)]),'direct routing')
    print('P54 observation check',witness.matches,u.observed()['prefix'].max(),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--example']:example()
    else:unittest.main()
