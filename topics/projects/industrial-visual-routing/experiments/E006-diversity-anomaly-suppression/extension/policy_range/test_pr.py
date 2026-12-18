"""Boundary tests and finite, end-to-end P56 observational checks."""
import sys
import unittest
import numpy as np
import pr_grid as u
import pr_probe as probe


class Tests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(sum(probe.prior_count(k)for k in u.RISK),3411200)
        self.assertEqual(u.STATE_COUNT,16400)
        self.assertEqual(u.TRIPLES[8],(u.ns.LOWER[119],u.base.UPPER[0],'A5_side_3'))
        self.assertEqual(u.mask_cells.__defaults__,(range(u.WIDTH),))

    def test_boundary(self):
        counts=np.zeros((3,192),np.int16)
        for k,h,_ in u.OPS:counts[:,k-1]=[h-1,h,h+1]
        y=u.choose(counts)
        for j,(_,_,op)in enumerate(u.OPS):
            self.assertEqual(y[:,j].tolist(),[False,True,True]if op=='ge'else [True,False,False])

    def test_lower(self):
        self.assertEqual(len(u.COLUMNS),len(set(u.COLUMNS)))
        self.assertEqual(tuple(u.COLUMNS[i]for i in u.ACTIONS[3]),(u.base.LOWER[0],u.UPPER[3],u.base.BACKGROUNDS[0]))


def example():
    u.verify_archive()
    prior=u.histories()
    data=u.prepare(prior)
    for k in ('TM0177','TM0190'):
        guard=probe.Witness(prior,{})
        for m,axis,row,calls in u.mask_cells(data,u.RISK.index(k),[4]):
            guard(k,m,axis,row)
            u.require(guard.matches==32800 and np.array_equal(row['change'][row['change']%16400==0],np.arange(32)*16400)
                    and len(row['u']),'P56 bounded example')
            print('P56 example',k,len(row['u']),guard.matches,calls,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--example']:example()
    else:unittest.main()
