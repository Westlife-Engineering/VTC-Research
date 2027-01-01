import unittest
from candidate_audit import classify


class ScreeningTest(unittest.TestCase):
    def test_ties_different_paths_and_controls(self):
        def point(name,hit=10,n=4,i=5,k=16,t='T1',label='none',exclude=''):
            return dict(arm=name,k=k,stage=t,extra_labels=label,exclusion=exclude,
                        visible_joint=hit,normal_fpr=n,invisible_fpr=i)
        rows=classify([point('a'),point('same'),point('worse',n=6),
                       point('trade',n=2,i=6),point('more',k=64,hit=14),
                       point('mask',hit=15,label='mask'),point('adapted',t='T2',hit=17),
                       point('probe',hit=20,exclude='numerical')])
        self.assertEqual([r['frontier'] for r in rows],[1,1,0,1,1,1,1,None])
        self.assertEqual(rows[2]['dominated_by'],'a same')

    def test_gradient_controls_keep_their_own_supervision(self):
        from unittest.mock import patch
        from candidate_audit import labels
        fit=dict(name='model',type='t2')
        spec=dict(model=dict(weights=dict(path='/root/model/96.pt'),seed=42),name='k16.centered')
        with patch('candidate_audit.e.read',return_value=dict(job=dict(runs=[fit]))):
            self.assertEqual(labels(spec),('T2','none',''))
            fit['cue_supervision']='loc'
            self.assertEqual(labels(spec),('T2 location CE','none',''))
            fit['cue_supervision']='other'
            self.assertEqual(labels(spec),('T2 visibility + type CE','none',''))
            fit['cue_supervision']='mixed'
            with self.assertRaises(RuntimeError):
                labels(spec)
