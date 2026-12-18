"""P52 preflight and bounded observational check of the original and virtual U."""
from argparse import ArgumentParser
import unittest
import numpy as np
import cc_grid as u
import cc_probe as probe


class Tests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual((len(u.LINES),len(u.UPPER),u.TOTAL),(256,128,1198080))
        self.assertEqual(u.TRIPLES[129],u.base.TRIPLES[6])
        self.assertEqual(u.ENDPOINTS[-1],'A5_side_5')

    def test_geometry_rules(self):
        x=np.tile([-1.,0.,1.],(len(u.FEATURES),1)).T
        a=u.choose(x,u.FEATURES,np.zeros(len(u.GATES)))
        self.assertTrue(np.all(a[:,::2]==(x[:,0:1]>=0)))
        self.assertTrue(np.all(a[:,1::2]==(x[:,0:1]<0)))

    def test_exact_thresholds(self):
        x=np.array(u.THRESHOLDS)
        self.assertTrue(np.array_equal(u.quantize(x),x))
        self.assertTrue(np.array_equal(u.quantize(np.nextafter(x,-np.inf)),u.BINS[:-1]))
        self.assertTrue(np.array_equal(u.quantize(np.nextafter(x,np.inf)),x))

    def test_overlap(self):
        for j,k in u.HISTORY_LINES:
            self.assertEqual(u.base.TRIPLES[j],u.TRIPLES[k])
        self.assertEqual(sum(probe.prior_count(r)for r in u.RISK),18720)


def example():
    u.verify_archive()
    history=u.histories()
    data=u.prepare(history)
    witness=probe.Witness(history,{})
    j=u.RISK.index('TM0711')
    level,axis,rows,calls=next(u.mask_cells(data,j,[4]))
    witness('TM0711',level,axis,rows)
    u.require(witness.matches==180 and rows['counts'].shape==(1,256,14),'P52 smoke dimensions')
    u.require(len(rows['u'])and np.array_equal(rows['change'][rows['change']%45==0],
              np.arange(len(u.LINES))*45),'all P52 lanes')
    u.require(np.any(rows['line']>=128),'high line id test')
    f=u.visual.load_features()
    for key in u.SPLITS:
        x=u.visual.subset(f,*key)
        earlier=u.base.score_source().scores[key]
        for k,(name,q,side) in enumerate(u.GATES):
            v=x['values'][:,list(f['feature_names']).index(name)]
            y=f['values'][f['phase']=='normal',list(f['feature_names']).index(name)]
            choose=v>=np.quantile(y,q)
            if side=='lt':choose=~choose
            col=np.array([u.base.COLUMNS.index(arm)for arm in u.base.UPPER])[choose.astype(np.int64)]
            answer=data.bank.scores[key][:,u.COLUMNS.index(u.UPPER[2+k])]
            u.require(u.mixture.same_bits(answer,earlier[np.arange(len(col)),col]),'P52 raw equivalence')
    print('P52 bounded check',len(rows['u']),calls,witness.matches,len(u.GATES),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--example',action='store_true')
    a=p.parse_args()
    if a.example:example()
    else:unittest.main(argv=['test_cc'])
