"""Test the bound mask width, exact threshold polarity and identical-phase low rules."""
from argparse import ArgumentParser
import unittest
import numpy as np
import ns_grid as u
import ns_probe as probe


class Tests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(u.LINES),254)
        self.assertEqual(sum(probe.prior_count(k)for k in u.RISK),18720)
        self.assertEqual(u.TRIPLES[5],('X_RO_2_FR','X_OO_8_FO','A5_side_3'))

    def test_polarity(self):
        for k,t in u.CUES:
            x=np.array([np.nextafter(t,-np.inf),t,np.nextafter(t,np.inf)])
            chosen=u.choose({a:x for a,b in u.CUES})
            for j,(key,cut,arm,when)in enumerate(u.GATES):
                if (key,cut)==(k,t):
                    self.assertTrue(np.array_equal(chosen[:,j],[1,0,0]if when=='lt'else[0,1,1]))

    def test_width(self):
        self.assertEqual(u.mask_cells.__defaults__,(range(8),))
        self.assertEqual(u.base.mask_cells.__defaults__,(range(112),))
        self.assertIs(u.tile.__globals__['mask_cells'],u.mask_cells)


def example():
    prior=u.histories()
    data=u.prepare(prior)
    guard=probe.Witness(prior,{})
    for k in u.SPLITS:
        ph,d=k
        raw=u.early.read_scores(d,ph)[1]
        s=data.bank.scores[k]
        for j,(src,t,arm,when)in enumerate(u.GATES):
            v=prior[2][src+'-'+ph+'-'+d]
            expected=np.where(v<t if when=='lt'else v>=t,raw[arm],raw['X_RO_2_LR'])
            assert u.mixture.same_bits(expected,s[:,u.COLUMNS.index(u.LOWER[3+j])])
    j=u.RISK.index('TM0711')
    q,axis,calls=u.tile(data,j,guard)
    u.require(q['counts'].shape==(8,254,14)and len(axis)==45 and guard.matches==1440,'P53 full pilot tile')
    print('accepted P53 pilot',len(q['u']),guard.matches,calls,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--example',action='store_true')
    if p.parse_args().example:example()
    else:unittest.main(argv=['test_ns'])
