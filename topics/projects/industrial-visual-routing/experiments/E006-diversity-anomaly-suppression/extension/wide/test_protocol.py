import unittest
import importlib.util
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from common6 import DS
from contract6 import items_for
import wide_plan as w


class Design(unittest.TestCase):
    def test_levels(self):
        v=list(w.specification().values())
        self.assertEqual(len(v),48)
        self.assertEqual(len(set(v)),48)
        self.assertEqual({f for f,k in v},{'fixed','linear','A1','D1','lambda'})
        self.assertTrue({('A1',18432),('D1',4096),('fixed',4096),('linear',4096),('lambda',1024)}<=set(v))
        self.assertEqual({k for f,k in v if f=='fixed'},{k for f,k in v if f=='linear'})

    def test_endpoint_series(self):
        import wide_analysis as a
        group=a.axes_for(w.specification())
        self.assertEqual(list(group['D1'].values())[-1],'G_1')
        self.assertEqual(list(group['lambda'].values())[-1],'AN')
        for k in group:
            self.assertEqual(len(set(group[k].values())),len(group[k]))
        repeat=np.tile(np.arange(192),(7,1))
        np.testing.assert_array_equal(a.overlap(repeat,repeat[:,::-1]),np.full(7,192))
        np.testing.assert_array_equal(a.overlap(repeat,repeat+48),np.full(7,144))
        np.testing.assert_array_equal(a.overlap(repeat,repeat+204),np.zeros(7))

    def test_joint_bands(self):
        import wide_analysis as a
        s=np.array([[.25,.5,.75],[.125,.5,.875],[.375,.5,.625]])
        levels={'lambda':{0:'V',4:'ST',16:'new'}}
        names=['V','ST','new']
        result=list(a.summary(levels,names,{'ap':s},
                    {n:np.tile(np.arange(192)+i*3,(4,1)) for i,n in enumerate(names)}))
        self.assertEqual(result[0]['radius'],.25)
        self.assertEqual(result[0]['joint_low'],.25)
        self.assertEqual(result[-1]['vs_ST'],.25)
        self.assertEqual(result[-1]['peak_fraction'],1.)
        self.assertEqual(result[-1]['changed_cells_previous'],3)

    def test_estimate(self):
        self.assertAlmostEqual(w.estimate(),4765.546)

    def test_submissions_bind_full_grid(self):
        with TemporaryDirectory(dir=w.ROOT) as temp:
            path=w.Path(temp)
            lock=path/'protocol.json'
            w.put(lock,{'stamp':'test'})
            parents={name:name+'-sha' for name in w.SOURCES}
            expected=list(w.specification())
            def allocate(tag,refs,**scope):
                folder=path/tag
                w.put(folder/'config.json',{'scope':scope})
                return folder
            for phase,count in (('smoke',8),('dev',40)):
                name=w.tag(phase)
                gates={p:p+'-sha' for p in w.dependencies(phase)}
                with (patch.object(w,'LOCK',lock), patch.object(w,'check',return_value='test'),
                      patch.object(w,'allocate',side_effect=allocate),
                      patch.object(w,'run_dir',side_effect=lambda tag:path/tag),
                      patch.object(w,'gates',return_value=gates),
                      patch.object(w.fleet,'enqueue') as enqueue):
                    jobs=w.submit(phase,'test',parents)
                    self.assertEqual(enqueue.call_count,count)
                    self.assertEqual(len(jobs),count)
                    self.assertEqual(w.load(path/name/'config.json')['scope']['arms'],expected)
                    for key,job in jobs.items():
                        self.assertEqual(job['gates'],gates)
                        self.assertEqual(job['protocol'],w.hashfile(lock))
                        self.assertEqual(w.check_job(job,key,'test'),items_for(job))
                    with self.assertRaisesRegex(Exception,'changed earlier evaluation'):
                        w.submit(phase,'test',{})

    def test_samples(self):
        all_ids=set()
        for phase,n,jobs in (('smoke',16,8),('dev',615,40)):
            tasks=dict(w.shards(phase))
            self.assertEqual(len(tasks),jobs)
            rows=[s for v in tasks.values() for s in items_for(v)]
            self.assertEqual(len(rows),n)
            self.assertEqual(len({s['group_id'] for s in rows}),n)
            for s in rows:
                self.assertEqual(s['source'],'KSDD2')
                self.assertEqual(s['split'],'dev')
                self.assertNotIn(s['id'],all_ids)
                all_ids.add(s['id'])
        self.assertEqual(all_ids,{s['id'] for s in w.cohort('KSDD2','dev')[1]})

    def test_gates(self):
        self.assertEqual(set(w.SOURCES),{a+'-test-'+d for a in ('challenge','extra') for d in DS})
        self.assertEqual(set(w.dependencies('dev'))-set(w.dependencies('smoke')),{'wide-smoke'})
        self.assertEqual(len(w.dependencies('smoke')),10)
        with self.assertRaises(Exception):
            w.tag('test')

    def test_lock(self):
        self.assertEqual(w.fleet.HERE,w.DIR)
        self.assertEqual(w.fleet.F,w.ROOT/'fleet')
        self.assertTrue(all(x.parent==w.fleet.F for x in (w.fleet.P,w.fleet.CONTROL,w.fleet.DONE)))

    def test_compatibility_lane_safeguard(self):
        spec=importlib.util.spec_from_file_location('wide_compat_lane',w.DIR/'lane6.py')
        lane6=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lane6)
        with TemporaryDirectory(dir=w.ROOT) as temp:
            control=w.Path(temp)
            (control/'heartbeat').touch()
            now=(control/'heartbeat').stat().st_mtime
            with (patch.object(lane6,'CONTROL',control),
                  patch.object(lane6.os,'getppid',return_value=2),
                  patch.object(lane6.time,'time',return_value=now),
                  patch.object(lane6.time,'sleep',side_effect=InterruptedError),
                  patch.object(lane6.os,'_exit',side_effect=SystemExit) as exit_lane):
                with self.assertRaises(InterruptedError):
                    lane6.safeguard(2)
                exit_lane.assert_not_called()
                with self.assertRaises(SystemExit):
                    lane6.safeguard(3)
                exit_lane.assert_called_once_with(75)
                exit_lane.reset_mock()
                (control/'stop').touch()
                with self.assertRaises(SystemExit):
                    lane6.safeguard(2)
                exit_lane.assert_called_once_with(75)
                exit_lane.reset_mock()
                (control/'stop').unlink()
                (control/'heartbeat').unlink()
                with self.assertRaises(SystemExit):
                    lane6.safeguard(2)
                exit_lane.assert_called_once_with(75)

    def test_parent_witnesses(self):
        from stage6 import read_index
        from stages import read_index as extended
        from contract6 import read_row
        from history6 import Archive
        base=w.install()
        prior=read_index('dev',base)
        factor=extended('dev',w.DS,w.main_check())
        import confirm
        challenger=confirm.index('dev',w.DS,confirm.check())
        old=Archive(validate=True)
        for i in (0,8,170,630):
            s=w.cohort('KSDD2','dev')[1][i]
            a=read_row(prior[s['id']])
            b=read_row(factor[s['id']])
            hist=old.get(s)
            self.assertEqual(a['mapping'],b['mapping'])
            self.assertEqual(a['mapping'],hist['mapping'])
            self.assertEqual(b['parent_row'],prior[s['id']]['sha'])
            c=read_row(challenger[s['id']])
            self.assertEqual(c['parent_row'],prior[s['id']]['sha'])
            outputs={**hist['arms'],**a['outputs'],**b['outputs'],**c['outputs']}
            self.assertEqual(len(outputs),229)
            seen={}
            for entry in outputs.values():
                key=tuple(entry['selected'])
                obs=[entry[t] for t in ('s','yes','no','position_hash','generated_ids')]
                self.assertEqual(seen.setdefault(key,obs),obs)
            self.assertEqual(len(b['features']['top1024']),64)
            for method in w.ANCHOR:
                self.assertEqual(len(outputs[method]['selection_order']),192)

    def test_failed_attempt_preserved(self):
        from wide_fleet import unresolved
        with TemporaryDirectory(dir=w.ROOT) as temp:
            path=w.Path(temp)
            f=SimpleNamespace(**{k:path/k for k in ('P','ACTIVE','DONE','FAILED')})
            key='trial.json'
            job={'source':'test'}
            record=dict(job=job,fingerprint=w.digest(job))
            w.put(f.FAILED/(key+'.8'),record)
            self.assertTrue(unresolved(f))
            w.put(f.ACTIVE/key,dict(**record,retry_of=key+'.8'))
            self.assertFalse(unresolved(f,True))
            self.assertTrue(unresolved(f))
            (f.ACTIVE/key).unlink()
            w.put(path/'done.json',dict(fingerprint=record['fingerprint']))
            w.put(f.DONE/key,dict(**record,attempt=str(path),sha256=w.hashfile(path/'done.json')))
            self.assertFalse(unresolved(f))
            self.assertTrue((f.FAILED/(key+'.8')).is_file())
            (path/'done.json').unlink()
            w.put(path/'done.json',{})
            with self.assertRaises(Exception):
                unresolved(f)


if __name__=='__main__':
    unittest.main()
