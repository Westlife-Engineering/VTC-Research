import unittest
from unittest.mock import patch

import transfer_cue as tc


class CueTransferTest(unittest.TestCase):
    def test_no_implicit_training_arms(self):
        names={tc.name(stage,r) for stage in tc.RECEIVERS for r in tc.RULES}
        names.update('k16.'+anchor for anchor in tc.RECEIVERS.values())
        d=tc.contrasts(names)
        self.assertEqual(len(d['groups']),3)
        for a,b,c,e in d['groups'].values():
            self.assertTrue({(a,b),(c,e),(a,c),(b,e)}<=set(d['pairs']))
        names.remove(tc.name('t3_r2','centered'))
        self.assertEqual(len(tc.contrasts(names)['groups']),2)

    def test_source_and_recipient_must_match(self):
        from types import SimpleNamespace
        src=dict(type='t2',mode='wide',seed=42,head='p5',input_mode='peak',parent_sha256='p')
        dst=dict(type='t3',mode='wide',seed=42,name='t3-k16-wide_p0-s42',parent_sha256='different')
        model=dict(seed=42,weights={'weights':'x'},input_mode='peak',adapter_from='src',recipient='t3_wide')
        net=SimpleNamespace(kind='p5')
        source=(src,dict(steps=96,adapter_in='a',adapter_out='a'))
        receiver=(dst,dict(steps=96))
        with patch.object(tc,'endpoint',side_effect=[source,receiver]):
            with self.assertRaisesRegex(RuntimeError,'different T1'):
                tc.attach(net,model)
        dst['seed']=43
        with patch.object(tc,'endpoint',side_effect=[source,receiver]):
            with self.assertRaisesRegex(RuntimeError,'unexpected transplant'):
                tc.attach(net,model)

    def test_blind_probe_reuses_three_answers_per_stage(self):
        parent='k16.t2_wide_p5_peak'
        specs={parent:dict(name=parent,mode='wide',which='AB')}
        fixed=[dict(name=tc.name(s,'normal'),controls={},model=dict(recipient=s))
               for s in ('t3_wide','t4_wide')]
        with patch.object(tc,'arms',return_value=fixed):
            flips=tc.probe_arms(specs)
            complete=tc.probe_arms(specs,flips_only=False)
            t4=tc.probe_arms(specs,('t4',),flips_only=False)
            for items,n in ((flips,6),(complete,15),(t4,5)):
                self.assertEqual(len({i['name'] for i in items}),n)
                self.assertEqual(len(items),n)
            self.assertTrue(all(a in complete for a in flips+t4))
            self.assertTrue(all(i['name'].startswith('k16.transfer_t4_wide_') for i in t4))
            self.assertTrue(all(i['controls']['output_mode'] in ('centered_lr','centered_ud') for i in flips))
            with self.assertRaises(RuntimeError):
                tc.probe_arms(specs,('t4','t4'))
