"""Focused checks for the P40 indexing, labels and a full gate pilot."""
from itertools import product
import time,sys,unittest
import numpy as np
import fc_scan as q


class Cube(unittest.TestCase):
    def test_ids(self):
        a=13
        expected=np.array(list(product(range(a),repeat=3)))
        indices=np.arange(a**3)
        np.testing.assert_array_equal(q.positions(expected,a),indices)
        np.testing.assert_array_equal(q.coordinates(indices,a),expected)
        np.testing.assert_array_equal(q.coordinates(q.positions(q.PREVIOUS)),q.PREVIOUS)
        self.assertEqual(8,len(np.unique(q.positions(q.PREVIOUS))))

    def test_assignment(self):
        from types import SimpleNamespace
        f=SimpleNamespace(cp=np.array([0.,1.,.435,.434]),risk=np.array([.8,.1,1.25,1.25])[:,None])
        np.testing.assert_array_equal(q.native.branches(f,0,1.25,.435),[0,0,1,2])


def real(gate):
    q.h.install()
    t=time.monotonic()
    data=q.inputs()
    ready=q.prepare(data)
    print('ready',q.key(gate),time.monotonic()-t,flush=True)
    arr,stats,fp=q.evaluate(data,gate,ready,verbose=True)
    print('checked',gate,stats,fp,sum(v.nbytes for v in arr.values()),round(time.monotonic()-t,3),flush=True)


if __name__=='__main__':
    if '--real'in sys.argv:real(int(sys.argv[-1]))
    else:unittest.main()
