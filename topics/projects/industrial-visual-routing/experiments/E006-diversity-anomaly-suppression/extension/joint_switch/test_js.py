"""P55 synthetic inventory plus all 13 by 8 by 45 image-level predicate checks."""
import unittest
import numpy as np
import sys
import js_grid as u
import js_probe as probe


class Tests(unittest.TestCase):
    def test_dimensions(self):
        self.assertEqual(u.TOTAL,1198080)
        self.assertEqual(len(set(u.TRIPLES)),256)
        self.assertEqual(len(u.ENDPOINTS),34)
        self.assertEqual(u.mask_cells.__defaults__,(range(8),))

    def test_parents(self):
        self.assertEqual(sum(map(probe.prior_count,u.RISK)),299520)
        self.assertEqual(len(set.intersection(*[{i for _,i in v}for v in u.OLD_LINES.values()])),4)
        for name,pairs in u.OLD_LINES.items():
            for old,new in pairs:
                self.assertEqual(u.TRIPLES[new],u.PARENTS[name].u.TRIPLES[old])

    def test_actions(self):
        self.assertTrue(np.array_equal(u.ACTIONS[:,0].reshape(16,16),np.tile(u.ACTIONS[::16,0,None],(1,16))))
        self.assertTrue(np.array_equal(u.ACTIONS[:,1].reshape(16,16),np.tile(u.ACTIONS[None,:16,1],(16,1))))
        self.assertEqual(set(u.ACTIONS[:,2]),{u.COLUMNS.index('A5_side_3')})


def example():
    u.verify_archive()
    prior=u.histories()
    data=u.prepare(prior)
    grids=probe.cube_proofs()
    for ph,d in u.SPLITS:
        k=f'-{ph}-{d}'
        for name,(_,_,axes)in grids.items():
            u.require(np.array_equal(axes['masks'+k],data.masks[ph,d])and
                     all(np.array_equal(axes[z+k],data.risk[ph,d][i])for i,z in enumerate(u.RISK)),
                     'all signed field decisions')
    for key in ('TM0190','TM0177'):
        witness=probe.Witness(prior,grids)
        row,_,calls=u.tile(data,u.RISK.index(key),witness)
        u.require(witness.matches==probe.prior_count(key)and len(row['u']),'prior checks')
        print('P55 checks',key,witness.matches,len(row['u']),calls,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--example']:example()
    else:unittest.main()
