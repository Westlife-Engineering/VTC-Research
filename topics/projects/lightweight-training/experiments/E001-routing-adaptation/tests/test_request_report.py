"""Synthetic evidence fixtures. Never starts an experiment or reads GPU measurements."""
import copy
import csv
import io
import unittest

from lt.request_audit import Parity
from lt.request_report import by_visibility, csv_text, product_sensitivity, profile, stages
from lt.timing_panel import timing_panel
from lt.request_protocol import fixed_length


def trace(arm,i,r,extra,solo=False):
    times = dict(query_prep=1.,query_vision=11.)
    if not solo:
        times['reference_prep'] = 1.
    times.update(reference_vision=.1 if solo else 11.,route=3.+extra)
    if not solo:
        times.update(pack_pre=.5,adapter=2.)
    times.update(pack_post=1.,prefill=4.,head_id=.25,decode=5.,decoded=.1)
    duration = sum(times.values())
    return dict(index=i,repeat=r,arm=arm,kr=0 if solo else 16,elapsed_ns=round(1e6*(duration+.2)),
                stages=dict(stream=times,host=times.copy(),span_ms=duration))


def parity_sample():
    c = dict(timing_arms=[dict(name='left',route='wide',key='model',k=16,kr=16,
                               init_sha256='a',arch='m512')])
    m = {'model':dict(init_sha256='a',arch='m512',weights='hash')}
    row = dict(qid='q',arm='left',repeat=0,ids=[32,151645],stop='eos',text='A',pred='A',
               view='x',reference='y',field='vis',answer='A',packed_sha256='payload',positions='p',
               layout=[1,2],input_length=90,option_ids=[32,33],options=[.125,0])
    return c,m,row


class Report(unittest.TestCase):
    def test_dashboard(self):
        self.assertEqual(list(csv.DictReader(io.StringIO(csv_text([
            dict(arm='A,x',ms=1.),dict(arm='B',gpu=4)])))),
            [dict(arm='A,x',ms='1',gpu=''),dict(arm='B',ms='',gpu='4')])

    def test_means(self):
        for solo in (False,True):
            traces = [trace(a,i,r,i*j,solo) for i in range(3) for r in range(2)
                      for j,a in enumerate(('a','b'))]
            rows = {x['stage']:x for x in stages(['a','b'],traces,3,2,120)}
            self.assertAlmostEqual(rows['stream.route']['delta_ms'],1.)
            self.assertAlmostEqual(rows['elapsed']['delta_ms'],1.)
            self.assertAlmostEqual(rows['host.pack']['mean_ms'],1. if solo else 3.5)
            self.assertAlmostEqual(rows['stream.residual']['mean_ms'],.2)
            self.assertLess(rows['stream.route']['lo'],1.)
            self.assertGreater(rows['stream.route']['hi'],1.)
            for key in ('host','stream'):
                parts = [rows[key+'.'+k]['mean_ms'] for k in ('query','reference','pack','lm','route','residual')]
                self.assertAlmostEqual(sum(parts),rows['elapsed']['mean_ms'])
                parts = [rows[key+'.'+k]['mean_ms'] for k in
                         ('query','reference','route_pack','first_lm','decode_text','residual')]
                self.assertAlmostEqual(sum(parts),rows['elapsed']['mean_ms'])
                self.assertAlmostEqual(rows[key+'.selection_first_lm']['mean_ms'],sum(parts[2:4]))
                self.assertAlmostEqual(rows[key+'.selection_first_lm']['delta_ms'],1.)

    def test_shuffled_answers(self):
        _,panel,_ = timing_panel()
        answers = []
        for i,spec in enumerate(panel):
            f = spec['field']
            q = spec['questions'][f]
            answers.append(dict(index=i,field=f,qid=q['question_id'],answer=q['answer'],pred=q['answer']))
        perfect = by_visibility(answers,panel)
        self.assertEqual(perfect['visible_vis_correct'],24)
        self.assertEqual(perfect['visible_correct'],96)
        self.assertEqual(perfect['normal_positive']+perfect['invisible_positive'],0)
        for row,spec in zip(answers,panel,strict=True):
            letters = spec['questions']['vis']['option_ids']
            if row['field']=='vis':
                row['pred'] = next(k for k,v in letters.items() if v=='Yes')
        noisy = by_visibility(answers,panel)
        self.assertEqual(noisy['visible_vis_correct'],24)
        self.assertEqual(noisy['normal_vis_positive'],12)
        self.assertEqual(noisy['invisible_vis_positive'],12)

    def test_repeated_products(self):
        products = list(range(24))*8
        cases = [dict(index=i,arm=name,repeat=r,elapsed_ns=1000000*(5-j),
                      pred='A' if (i%8 or j) else 'B',answer='A')
                 for i in range(192) for j,name in enumerate(('a','b')) for r in range(3)]
        table = product_sensitivity(cases,['a','b'],products,draws=64)
        cell = table['a','b','p50']
        self.assertEqual(cell['faster_products'],24)
        self.assertEqual(cell['cluster_delta_lo'],-1.)
        self.assertEqual(cell['cluster_speedup_hi'],1.25)
        self.assertEqual(cell['net_correct'],24)
        self.assertEqual(cell['more_correct_products'],3)
        self.assertLess(cell['cluster_net_lo'],24)
        self.assertNotIn('net_correct',table['a','b','p95'])
        with self.assertRaises(ValueError):
            product_sensitivity(cases,['a','b'],products[:-1])

    def test_wrong_event(self):
        x = trace('a',1,1,0)
        x['stages']['span_ms'] += .05
        with self.assertRaises(ValueError):
            profile(x)
        x['stages']['span_ms'] -= .05
        del x['stages']['host']['head_id']
        with self.assertRaises(ValueError):
            profile(x)

    def test_cross_job(self):
        c,m,row = parity_sample()
        replay = Parity()
        self.assertEqual(replay.observe(c,m,[row]),0)
        self.assertEqual(replay.observe(c,m,[dict(row,side=448)]),1)
        self.assertEqual(replay.observe(c,m,[dict(row,stop='fixed',ids=[32,151645]+[32]*6,text='AAAAAAA')]),1)
        with self.assertRaises(ValueError):
            replay.observe(c,m,[dict(row,stop='fixed',ids=[32,13,151645]+[32]*5)])
        reverse = Parity()
        reverse.observe(c,m,[dict(row,stop='fixed',ids=[32,151645]+[32]*6)])
        with self.assertRaises(ValueError):
            reverse.observe(c,m,[dict(row,ids=[32,151643])])
        for key,value in (('ids',[33,151645]),('ids',[32,45,151645]),('layout',[3,4]),
                          ('packed_sha256','other'),('options',[.5,.2]),('answer','B'),('text','B')):
            with self.assertRaises(ValueError):
                replay.observe(c,m,[dict(row,**{key:value})])
        warm = Parity()
        warm.observe(c,m,[dict(row,repeat=-1)])
        with self.assertRaises(ValueError):
            warm.observe(c,m,[dict(row,repeat=-1,positions='wrong')])
        changed = copy.deepcopy(m)
        changed['model']['weights'] = 'not-the-same'
        with self.assertRaises(ValueError):
            replay.observe(c,changed,[row])

    def test_fixed(self):
        self.assertTrue(fixed_length(dict(suite='fixed8')))
        self.assertTrue(fixed_length(dict(suite='pilot',pilot_fixed=True)))
        self.assertFalse(fixed_length(dict(suite='pilot')))
        self.assertFalse(fixed_length(dict(suite='wall')))


if __name__=='__main__':
    unittest.main()
