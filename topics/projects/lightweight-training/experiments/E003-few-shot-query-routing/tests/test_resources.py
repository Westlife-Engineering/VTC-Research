import copy
import unittest

import lease_audit
from resources import timeline


class PilotMemoryTest(unittest.TestCase):
    def test_peaks_can_occur_in_different_stages(self):
        from pathlib import Path
        from unittest.mock import patch
        from resources import pilot_memory

        root = Path('worker')
        bank = dict(mem=dict(peak=10, reserved=12))
        done = dict(bank=bank, layouts=1, questions=3)

        def read(path):
            if path.name == 'train-cache.json':
                return dict(bank=bank)
            return dict(mem=dict(peak=23 if path.parent.name == 'smoke-full' else 9, reserved=24))

        rows = [dict(mem=dict(peak=20, reserved=29))]
        with patch('resources.json_lines', return_value=rows):
            verified = []
            self.assertEqual(pilot_memory(root, done, read, verified.append), dict(peak=23, reserved=29))
            self.assertEqual(verified, [root / 'pilot-timing.jsonl'])
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                pilot_memory(root, dict(done, layouts=2, questions=6), read, verified.append)
            rows[0]['mem']['reserved'] = 12
            with self.assertRaisesRegex(ValueError, 'invalid'):
                pilot_memory(root, done, read, verified.append)


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.lease=dict(start=1,end=12,gpu=3,wall_s=11,rc=0)
        self.records=[
            dict(ts=3,gpu=3,event="handoff",shell=18,before=dict(pids=[21],uuid="a")),
            dict(ts=4,gpu=3,event="worker",pid=22),
            dict(ts=7,gpu=3,event="worker_end",pid=22,rc=0),
            dict(ts=11,gpu=3,event="restored",pids=[23],used=13514,uuid="a")]
        self.watcher=dict(event="single_worker_continued",pid=18,gpu=3,ts=6,reason="occupied")

    def test_separates_pre_release_and_post_restoration(self):
        for events in [self.records,[dict(event="guard_stability")]+self.records]:
            r=lease_audit.audit(self.lease,events,self.watcher,"a")
            self.assertEqual([r[k] for k in ("occupied_before_handoff_s","handoff_to_verified_s",
                                             "verified_to_return_s","worker_process_s","exit_to_verified_s")],
                             [2,8,1,3,4])

    def test_bad_exit_still_needs_receipt(self):
        self.records[2]["rc"]=1
        self.lease["rc"]=1
        self.watcher["reason"]="pipe_closed"
        lease_audit.audit(self.lease,self.records,self.watcher,"a")
        with self.assertRaises(ValueError):
            lease_audit.audit(self.lease,self.records[:-1],self.watcher,"a")

    def test_card_process_identity_clock_and_memory(self):
        for idx,fields in [(3,dict(gpu=4)),(3,dict(uuid="b")),(3,dict(pids=[21])),
                           (3,dict(used=10)),(2,dict(pid=23)),(2,dict(ts=1)),(0,dict(shell=27))]:
            records=copy.deepcopy(self.records)
            records[idx].update(fields)
            with self.assertRaises(ValueError):
                lease_audit.audit(self.lease,records,self.watcher,"a")

    def test_union_versus_sum(self):
        r=timeline([self.lease,dict(start=4,end=9,wall_s=5,gpu=1),dict(start=14,end=17,wall_s=3,gpu=1)])
        self.assertEqual([r['calendar_s'],r['occupied_s'],r['max_cards']],[16,14,2])
        self.assertAlmostEqual(r['gpu_hours']*3600,19)
        with self.assertRaises(ValueError):
            timeline([self.lease,self.lease])


class CostTableTest(unittest.TestCase):
    def test_only_predict_matching_pilot_recipes(self):
        from cost_report import forecasts
        step=dict(type='t2',name='t2-k16-p2_coords-s44',seed='44',updated='3',k='16',steps='96',
                  run='r',mode='wide',supports='AB',step_mean_s='2.1',train_s='205',peak_allocated_gib='18')
        pilot=[dict(branch='smoke-p2-16',trainable_parameters='3',k_query='16',mean_step_s='2')]
        values=list(forecasts([step,dict(step,name='t2-k16-p3_coords-s44')],pilot))
        self.assertEqual(len(values),1)
        self.assertEqual(values[0]['estimate_s'],192.)
        with self.assertRaises(ValueError):
            list(forecasts([dict(step,mode='r2')],pilot))

    def test_step_summary_reconciles_wall_clock(self):
        from cost_report import fit_summary,CLOCKS
        row=dict(type='t2',k='16',steps='96',train_s='7',peak_allocated_gib='20',peak_reserved_gib='22',
                 **{name:'1' for name in CLOCKS})
        values=list(fit_summary([row,row]))
        self.assertEqual(len(values),1)
        self.assertEqual(values[0]['total_s'],14.)
        self.assertAlmostEqual(values[0]['seconds_per_step_including_io'],7./96)
        with self.assertRaises(ValueError):
            list(fit_summary([dict(row,train_s='6')]))
