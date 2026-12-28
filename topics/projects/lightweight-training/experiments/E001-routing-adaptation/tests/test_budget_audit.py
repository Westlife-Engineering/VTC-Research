import unittest

import numpy as np

from lt.budget_audit import decision, reversed_policy, train_shift, swaps, report


class TestBudgetAudit(unittest.TestCase):
    def test_policy_online_independent(self):
        training=np.arange(10.)
        values=np.array([9.,4.,3.,7.,6.,5.])
        rev,on=reversed_policy(values,training)
        self.assertEqual(rev.tolist(),[16,112,112,16,16,112])
        self.assertEqual(on.tolist(),[16,112,112,16,16,16])
        self.assertEqual(rev.sum(),len(values)*64)
        self.assertEqual(reversed_policy(values[::-1],training)[1][::-1].tolist(),on.tolist())

    def test_semantics_and_tie_order(self):
        q=dict(option_ids=dict(A='upper',B='no-visible-defect',C='lower'),letters=list('ABC'),target=0)
        raw=dict(option_order=['upper','no-visible-defect','lower'],logits=[1.,2.,.5],pred='B')
        self.assertEqual(decision(q,'loc',raw),(False,True,True,-1.,True))
        v=decision(q,'loc',dict(raw,logits=[0.,1.,1.]))
        self.assertEqual(v,(False,False,True,0.,False))
        with self.assertRaises(ValueError):
            decision(q,'loc',dict(raw,pred='A'))

    def test_disentangle_interaction(self):
        x=np.zeros((3,3,3,5))
        x[0,:,:,2]=1.
        x[:,:,0,1]=1.
        x[:,:,:,3]=-1.
        x[0,0,:,0]=1.
        x[0,0,:,3]=1.
        x[0,0,:,1]=1.
        x[0,1,1,1]=1.
        x[1,2,:,0]=1.
        x[1,2,:,3]=1.
        sched=np.array([16,112,64])
        results,ref,*_=swaps(x,sched,np.zeros((3,3)))
        self.assertEqual(results['actual'].sum(),6)
        self.assertEqual(results['alarm_swap'].sum(),5)
        np.testing.assert_array_equal(results['choice_swap'],ref)
        np.testing.assert_array_equal(results['shift64'],ref)
        with self.assertRaises(ValueError):
            swaps(x,np.array([48,16,64]),np.zeros((3,3)))
        rows=[dict(group_id=str(i),category=str(i%2),visibility=v)
              for i,v in enumerate(('visible','invisible','normal'))]
        metrics,count=report(rows,x,dict(trial=sched),np.zeros((3,3)),'dev1','test',40,42)
        self.assertEqual(metrics[0]['lost'],3)
        self.assertEqual(metrics[0]['rescued'],3)
        self.assertEqual(sum(k['positive'] for k in count),1)
        self.assertEqual(metrics[2]['net'],0)

    def test_shift_is_train_only(self):
        x=np.zeros((768,3,3,5)); x[:,2,:,3]=1.
        self.assertEqual(train_shift('route',x)[:,1].tolist(),[0.,0.,1.])
        with self.assertRaises(ValueError):
            train_shift('dev1',x)


if __name__=='__main__':
    unittest.main()
