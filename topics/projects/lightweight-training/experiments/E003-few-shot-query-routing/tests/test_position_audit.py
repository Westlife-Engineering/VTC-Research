import unittest
from types import SimpleNamespace

import position_audit as a


class PositionTest(unittest.TestCase):
    def test_targets(self):
        names=['k16.t3_r2_p0','k16.t3_wide_p2','k16.t3_r2_shift','k16.wide_ab','k16.r2_ab',
               'k16.r2_p1_shift','k16.p1_scale','k16.t2_r2_p2_coords','k16.t3_r3_r2','k64.t2_r2_p2_coords']
        self.assertEqual(set(a.targets(names)),{
            ('k16.t3_r2_p0','k16.t3_r2_shift',False),
            ('k16.wide_ab','k16.p1_scale',True),
            ('k16.r2_ab','k16.r2_p1_shift',True),
            ('k16.r2_ab','k16.t2_r2_p2_coords',True)})

    def test_offsets(self):
        self.assertEqual(a.offsets([{'offsets':[[1,0],[1,0]]}])['within_image_rms'],0.)
        r=a.offsets([{'offsets':[[1,0],[-1,0]]}])
        self.assertEqual(r['row_shift'],0.)
        self.assertAlmostEqual(r['within_image_rms'],.5**.5)

    def test_equivalence(self):
        layout=dict(idx=[0],raw='x',adapted='a',final='a',score_sha='s',a_sha256='a',
                    router_support_ids=['A','B'],llm_support_ids=['A'],logits_sha256='same',input_sha256='t')
        row=dict(group_id='g',view_id='v',field='vis',target=0,prompt_sha256='p',support_view_ids=['A'],
                 option_order=['Yes','No'],option_token_ids=[1,2],spans=[[1,17],[18,19]],length=25,
                 logits=[.125,0],first_id=1,positions='p',input_sha256='t')
        panel=SimpleNamespace(layout={n:{'g':layout.copy()} for n in ('a','b')},
            pred={n:{'q':row.copy()} for n in ('a','b')},
            specs={'b':dict(model=dict(head='p2'),controls=dict(output_mode='zero'))})
        self.assertEqual(a.audit(panel,'a','b',True)['written'],0)
        panel.pred['b']['q'].update(first_id=2,logits=[0,.125])
        with self.assertRaisesRegex(Exception,'zero-output'):
            a.audit(panel,'a','b',True)
        panel.specs['b']['controls']={}
        self.assertEqual(a.audit(panel,'a','b',True)['changed_gap_le_0125'],1)
        panel.pred['b']['q']['positions']='other'
        with self.assertRaisesRegex(Exception,'feature head'):
            a.audit(panel,'a','b',True)
