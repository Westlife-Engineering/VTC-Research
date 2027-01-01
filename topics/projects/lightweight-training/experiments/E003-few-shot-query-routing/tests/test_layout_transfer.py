import unittest

import layout_transfer as lt


class LayoutTransfer(unittest.TestCase):
    def setUp(self):
        self.fits={'t1-s42':dict(path='origin',final=dict(step=384,sha256='seed42'))}
        for k,tag,mode,refs in ((256,'full','full',''),(16,'wide_p0','wide','AB'),
                                (16,'single','wide','A'),(16,'pool','pool',''),(16,'div','div','')):
            s=lt.m.newfit('t3',42,k,mode,refs,tag=tag,fits=self.fits)
            self.fits[s['name']]=dict(spec=s,final=dict(step=96,sha256=tag))

    def test_matrix(self):
        spec=lt.train(self.fits)
        self.assertEqual(2,len(spec['jobs']))
        for k,job in zip((16,64),spec['jobs'],strict=True):
            self.assertEqual([(k,'pool',''),(k,'div','')],[(a['k'],a['mode'],a['which']) for a in job['runs']])
        arms=lt.evaluate(self.fits,16)
        self.assertEqual(len({arm['name'] for arm in arms}),16)
        names={n for _,_,n in lt.cells(16)}
        self.assertEqual(len(names),24)
        self.assertSetEqual({arm['name'] for arm in arms},names-{f'k16.{n}' for n in lt.EXISTING.values()})
        for arm in arms:
            self.assertEqual(arm['which'],{'pool':'','div':'','r2':'AB','wide':
                'A' if arm['name'].endswith('_on_single') else 'AB'}[arm['mode']])
        stats=lt.contrasts(names)
        self.assertEqual(len(stats['groups']),4)
        diagonal=lt.contrasts(names|{'k16.t3_r2_p0'})['pairs']
        for start in ['k16.ct_single_a','k16.layout_pool_on_pool','k16.layout_div_on_div']:
            for end in ['k16.t3_wide_p0','k16.t3_r2_p0']:
                self.assertIn((start,end),diagonal)
        self.assertTrue(all(a in names and b in names and a!=b for a,b in stats['pairs']))
        self.assertEqual(stats['groups']['k16.wide_vs_div'],
            ['k16.layout_div_on_div','k16.layout_wide_on_div','k16.layout_div_on_wide','k16.t3_wide_p0'])

    def test_only_anchored_endpoints(self):
        self.fits['t3-k16-pool-s42']['spec']['parent_sha256']='bad'
        with self.assertRaisesRegex(RuntimeError, 'unmatched endpoint'):
            lt.evaluate(self.fits,16)
