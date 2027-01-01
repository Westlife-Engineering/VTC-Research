import unittest

import continuation as c
import matrix as m
import design as d


class ContinuedTest(unittest.TestCase):
    def make(self):
        parent='t1-s42'
        fits={parent:dict(final=dict(sha256='base'),path='t1',spec=dict(type='t1',seed=42))}
        jobs=c.matched_training(fits,42)['jobs']+m.crossed(fits,controls=False)['jobs']
        for job in jobs:
            for s in job['runs']:
                self.assertEqual(s['parent_sha256'],'base')
                self.assertEqual(s['parent'],'t1')
                fits[s['name']]=dict(final=dict(sha256=s['name']),spec=s)
        return fits


    def test_second_only_keeps_the_language_reference(self):
        from engine import Bank
        bank=Bank.__new__(Bank)
        bank.table={'left':('ra','lang-A'),'right':('rb','lang-B')}
        self.assertEqual(bank.get({'refs':[(0,'left'),(1,'right')]},'B'), ('lang-A',['rb'],['right']))
        fits=self.make()
        job,=c.second_only_training(fits,42)['jobs']
        run,=job['runs']
        self.assertEqual((run['parent_sha256'],run['which'],run['k']), ('base','B',16))
        fits[run['name']]=dict(final=dict(sha256='b-only'),spec=run)
        a,b=c.second_only_arms(fits,42)
        self.assertEqual((a['which'],b['which'],a['model']),('A','AB',b['model']))
        items={r['name'] for r in c.evaluate(fits,42)}|{a['name'],b['name'],'k16.t3_wide_p0'}
        plan=d.main_design(items)
        self.assertEqual(list(plan['groups']['k16.continued_support_b_ab']),
                         [a['name'],b['name'],'k16.ct_wide_on_a','k16.t3_wide_p0'])
        self.assertEqual(len(plan['groups']['k16.continued_support_a_b']),4)
        run['which']='A'
        with self.assertRaisesRegex(ValueError,'B-only'):
            c.second_only_arms(fits,42)

    def test_deployments(self):
        fits=self.make()
        actual={a['name']:a for a in c.evaluate(fits,42)}
        self.assertEqual(len(actual),21)
        for name,fit,mode,which in [
            ('k16.ct_r2_on_wide','t3-k16-r2_p0-s42','wide','AB'),
            ('k16.ct_single_ab','t3-k16-single-s42','wide','AB'),
            ('k16.ct_wide_from_64','t3-k64-wide_p0-s42','wide','AB'),
            ('k64.ct_full_wide_a','t3-k256-full-s42','wide','A')]:
            a=actual[name]
            self.assertEqual((a['model']['weights']['sha256'],a['mode'],a['which']),(fit,mode,which))
        for k in (16,64):
            for route in ('wide','r2'):
                actual[f'k{k}.t3_{route}_p0']=None
        groups=d.main_design(actual)['groups']
        self.assertEqual(groups['k16.continued_router'],
            ['k16.t3_wide_p0','k16.ct_wide_on_r2','k16.ct_r2_on_wide','k16.t3_r2_p0'])
        self.assertEqual(len([g for g in groups if '.continued_' in g]),6)

    def test_cross_budget_router_holds_weight(self):
        fits=self.make()
        specs={a['name']:a for a in c.evaluate(fits,42)}
        for k in (16,64):
            for r in ('wide','r2'):
                arm=m.arm(k,'t3_'+r+'_p0',m.fitted(fits,f't3-k{k}-{r}_p0-s42'),r)
                specs[arm['name']]=arm
        extra=c.cross_budget(specs)
        self.assertEqual(len(extra),4)
        specs.update({a['name']:a for a in extra})
        swapped=specs['k64.ct_wide_from_16_on_r2']
        self.assertEqual(swapped['mode'],'r2')
        self.assertEqual(swapped['model'],specs['k16.t3_wide_p0']['model'])
        pairs=d.main_design(specs)
        for k in (16,64):
            for g in ('transferred_router','budget_by_train_route_wide','budget_by_train_route_r2'):
                a,b,x,y=pairs['groups'][f'k{k}.'+g]
                self.assertTrue({(a,b),(a,x),(b,y),(x,y)} <= set(pairs['pairs']))
        specs['k16.t3_wide_p0']['model']={}
        with self.assertRaises(RuntimeError):
            c.cross_budget(specs)

    def test_specialist_parent_must_match(self):
        from full import parent
        fits={f't4-k{k}-{mode}_ab-s42':dict(spec={'type':'t4'},path='not-t4',
                              final=dict(step=384,sha256='test'))
              for k in (16,64) for mode in ('wide','r2')}
        job=c.specialists(fits)['jobs'][0]['runs'][0]
        self.assertEqual(job['type'],'t4c')
        with self.assertRaisesRegex(RuntimeError,'unexpected parent'):
            parent(job)
        with self.assertRaisesRegex(RuntimeError,'specialist path'):
            parent(dict(job,position='shift'))
