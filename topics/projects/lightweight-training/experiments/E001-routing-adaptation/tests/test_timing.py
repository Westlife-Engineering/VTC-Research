import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from lt.timing import protocol, summaries
from lt.timing_panel import PANEL_SHA


class Timing(unittest.TestCase):
    def test_lock(self):
        for n in ('t1','t2','t3'):
            spec=json.loads((Path(__file__).resolve().parents[1]/f'configs/{n}.json').read_text())
            c={**spec['common'],**spec['jobs'][0]}
            self.assertEqual(protocol(c)[0],c['timing_arms'][0]['name'])
            for patch in (dict(warm=4),dict(repeats=1),dict(timing_sha='x'),dict(micro_eval=4),
                          dict(require_cache=True),dict(slots=[0,1]),dict(parents=[]),
                          dict(timing_arms=c['timing_arms']*2)):
                with self.assertRaises(ValueError):
                    protocol(dict(c,**patch))

    def test_identity_and_repetition(self):
        panel=[]
        records=[]
        for i in range(192):
            f=('vis','type','loc','binding')[i%4]
            qid='q'+str(i)
            q=dict(question_id=qid,answer='A',letters=['A','B'])
            panel.append(dict(field=f,group_id=i,questions={f:q}))
            for rep in range(3):
                for arm in ('x','y'):
                    records.append(dict(qid=qid,repeat=rep,arm=arm,field=f,answer='A',group_id=i,
                      elapsed_ns=1000000*(2 if arm=='x' else 1),pred='A' if arm=='x' else 'B',
                      generated=1,input_length=100,kq=64,kr=[16],positions='p',first_id=10,
                      options=[.5,.7],layout={'ids':[1,3]},peak_bytes=2,baseline_bytes=1,peak_reserved=3))
        report=summaries(panel,['x','y'],records,draws=16)
        self.assertEqual(report['quality']['y']['correct'],0)
        self.assertEqual(report['quality']['x']['vis_correct'],48)
        self.assertEqual(report['rows'][-1]['speedup'],2.)
        with self.assertRaises(AssertionError):
            summaries(panel,['x','y'],records+[records[-1]],draws=16)
        with self.assertRaises(AssertionError):
            summaries(panel,['x','y'],records[:-1]+[dict(records[-1],pred='A')],draws=16)
        with self.assertRaises(AssertionError):
            summaries(panel,['x','y'],records[:-1]+[dict(records[-1],positions='other')],draws=16)
