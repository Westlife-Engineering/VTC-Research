from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
from inference import Arm

import endpoint_fields as ep
from test_formal_stats import make_row, prediction


class FieldTests(TestCase):
    def setUp(self):
        row=make_row('g','visible')
        self.data={}
        for stage in ('early','late'):
            records={}
            for field in ('vis','type','loc'):
                q=row['questions'][field]
                logits=[int(i==int(stage=='late')) for i in range(len(q['letters']))]
                records[q['question_id']]=prediction(stage,row,field,logits)
            self.data[stage]=records

    def test_assign_purely_by_field(self):
        before=deepcopy(self.data)
        out=ep.splice(self.data,'early','late','offline')
        self.assertEqual(self.data,before)
        self.assertEqual([d['pred'] for d in out.values()],['A','B','B'])
        self.assertEqual([d['route'] for d in out.values()],['offline']*3)
        out=ep.splice(self.data,'late','early','inverse')
        self.assertEqual([d['pred'] for d in out.values()],['B','A','A'])

    def test_real_field_switch_uses_only_registered_trajectory(self):
        base=dict(name='k16.t4_wide_ab',mode='wide',k=16,which='AB',position='p0')
        early=dict(base,model=dict(seed=42,weights=dict(step=384,path='/a/old/384.pt',sha256='abc')))
        late=dict(base,model=dict(seed=42,weights=dict(step=96,path='/a/new/96.pt')))
        src=dict(name='new',type='t4c',mode='wide',k=16,which='AB',parent='/a/old',
                 parent_sha256='abc',seed=42)
        with patch.object(ep.e,'read',return_value=dict(job=dict(runs=[src]))):
            tag=ep.coupled(early,late)
            self.assertEqual(ep.validate_live(tag)['model'],late['model'])
            src['parent_sha256']='altered'
            with self.assertRaises(RuntimeError):
                ep.validate_live(tag)
        arm=Arm(tag['name'],'first',16,detail_net='last')
        self.assertEqual([arm.for_field(k) for k in ('vis','type','loc')],['first','last','last'])
        with self.assertRaises(RuntimeError):
            arm.for_field('combined')

    def test_prompt_and_budget_drift(self):
        for k in ('prompt_sha256','target','option_order','kq','field'):
            records=deepcopy(self.data)
            records['late']['g-type'][k]=None
            with self.assertRaises(RuntimeError):
                ep.splice(records,'early','late','offline')
        self.data['early'].pop('g-vis')
        with self.assertRaises(RuntimeError):
            ep.splice(self.data,'early','late','offline')

    def test_peak_fields_require_matched_weights_slots_and_controls(self):
        from types import SimpleNamespace
        raw,center,_,_,ref=ep.peak_names(16,'wide')
        spec=dict(name=raw,k=16,mode='wide',which='AB',
                  model=dict(head='p5',input_mode='peak',seed=42,
                             weights=dict(path='/run/peak/96.pt',sha256='p',step=96)))
        baseline=dict(model=dict(seed=42,weights=dict(path='/train/384.pt',sha256='t')))
        specs={raw:spec,center:dict(spec,name=center,controls=dict(output_mode='centered')),ref:baseline}
        x=dict.fromkeys(('idx','raw','score_sha','llm_support_ids','router_support_ids',
                         'view_id','a_sha256','adapted'),'fixed')
        panel=SimpleNamespace(specs=specs,layout={n:{'g':x.copy()} for n in specs})
        src=dict(name='peak',type='t2',seed=42,k=16,mode='wide',which='AB',parent_sha256='t')
        with patch.object(ep.e,'read',return_value=dict(job=dict(runs=[src]))), \
             patch.object(ep.e,'digest',side_effect=lambda f:'p' if 'peak' in f else 't'):
            self.assertEqual(ep.check_peak(panel,16,'wide'),42)
            for entry,key in ((src,'parent_sha256'),(specs[center],'controls'),
                              (panel.layout[ref]['g'],'adapted'),(panel.layout[center]['g'],'idx')):
                saved=entry[key]
                entry[key]='drift'
                with self.assertRaises(RuntimeError):
                    ep.check_peak(panel,16,'wide')
                entry[key]=saved
