"""D143. Scope, ties, nonidentification, strict order and finite solver checks."""
from fractions import Fraction
from unittest import TestCase

import numpy as np

import ordinal_grid as og


def saturating():
    u = np.array([0,1,-1,0,0],float)
    v = np.array([0,1,-1],float)
    return np.maximum(0,u[:,None]+v[None,:])


class Orders(TestCase):
    def test_monotone_saturation_all_predicted_signs(self):
        q = saturating()
        def effects(x):
            return x[1]-x[2], x[2]-x[0]
        for u in (q[0],q[3]):
            self.assertEqual(effects(q[1]-u),(1.,-1.))
        self.assertEqual(effects(q[1]-q[3]-q[2]+q[4]),(2.,-1.))
        self.assertEqual(effects(q[1])[1],-1.)
        self.assertFalse(any(v[0] for v in og.evaluate(q[None],Fraction(0)).values()))

    def test_local_contradiction(self):
        q = saturating()
        q[0] = [0,-1,0]
        r = og.evaluate(q[None],og.EPS[1])
        self.assertTrue(r["incompatible"][0] and r["any_flip"][0])
        self.assertFalse(r["four"][0])
        self.assertFalse(r["score_only"][0])
        self.assertFalse(r["shift_only"][0])

    def test_double_cancellation(self):
        # Every row and every column is sorted. Yet u1-u0>v1-v0 and u2-u1>v2-v1
        # conflict with u2-u0<v2-v0. This excludes detectors based on flips alone.
        q = np.array([[1,2,6],[3,4,7],[5,8,9],[10,11,12],[13,14,15]],float)
        for e in og.EPS:
            r = og.evaluate(q[None],e)
            self.assertTrue(r["higher_only"][0])
            self.assertFalse(og.linear_fits(q,e))

    def test_boundary_and_binary_tail(self):
        q = np.zeros((4,5,3),float)
        q[:,1,1]=.125
        q[:,3,2]=.25
        q[1,1,1]=np.nextafter(.125,1.)
        q[2,1,2]=np.nextafter(0.,-1.)
        q[3,1,1]=np.nextafter(.125,0.)
        r=og.evaluate(q,og.EPS[1])
        self.assertEqual(r["forward_flip"].tolist(),[False,True,True,False])
        self.assertEqual(r["incompatible"].tolist(),[False,True,True,False])
        self.assertTrue(all(og.linear_fits(v,og.EPS[1])==ok for v,ok in zip(q,[True,False,False,True])))

    def test_against_general_linear_solver(self):
        rng=np.random.default_rng(42)
        for n in range(2,6):
            random=rng.integers(-3,4,(24,n,3)).astype(float)/8
            monotone=np.sort(np.sort(random,axis=-1),axis=-2)
            linear=(rng.normal(size=(24,n,1))+rng.normal(size=(24,1,3)))
            q=np.concatenate([random, monotone, linear, np.tanh(linear)+random/9])
            for eps in og.EPS:
                expect=[og.linear_fits(x,eps) for x in q]
                for table in (q,q[:,::-1,::-1]):
                    self.assertEqual(og.fits(og.order(table,eps)).tolist(),expect)
        self.assertEqual(len(og.levels(5)),60)
        self.assertTrue(np.all(og.levels(5)%5==0))

    def test_redundant_origins_and_duplicate_inequalities(self):
        q=np.array([[-3,-2,-1],[-3,-1,0],[-1,0,1],[1,1,3]],float)/8
        z=np.array([0,1,3,6])[:,None]+np.array([0,2,4])[None,:]
        self.assertTrue(np.all((q.ravel()[:,None]<=q.ravel())|(z.ravel()[:,None]>z.ravel())))
        self.assertTrue(og.linear_fits(q,og.EPS[0]))
        self.assertTrue(og.fits(og.order(q[None],og.EPS[0]))[0])

    def test_reject_malformed(self):
        q=saturating()[None]
        for bad in (np.full_like(q,np.nan),q[:0],q[0],q[:,:1],q.astype(np.float32)):
            with self.assertRaises(ValueError):
                og.evaluate(bad,og.EPS[1])
        with self.assertRaises(ValueError):
            og.order(q,Fraction(-1))
