"""A failed timing queue must be retryable without consuming old attempts."""
import json

import pytest

from redistribution import dispatch, runner
from signalops.provenance import read, sha, write


def timing_jobs(tmp_path,monkeypatch):
    monkeypatch.setattr(dispatch,'task_dir',lambda j:tmp_path/j['task'])
    folder = tmp_path/'session'
    folder.mkdir()
    jobs = [{'gpu':i,'task':f'task-{i}'} for i in (0,1)]
    for j in jobs:
        g = j['gpu']
        path = tmp_path/j['task']/'trial'
        write(path/'launch.json',dict(time=dict(wall=5)))
        parts = {'launch.json':sha(path/'launch.json')}
        rec = dict(**j,session='session',kind='timer',pids=[g+1],uuid='GPU'+str(g),attempt='trial',
                   time=dict(seconds=2),files=parts)
        write(path/'done.json',rec)
        write(folder/f'gpu{g}.json',dict(rc=0,uuid=rec['uuid'],role='timer',pid=g+1))
    return folder,jobs


@pytest.mark.parametrize('issue',['outside','empty','extra','exit','corrupt','monitor'])
def test_timing_retry(tmp_path, monkeypatch, issue):
    folder,jobs = timing_jobs(tmp_path,monkeypatch)
    ok = dict(at=6,pids='GPU0, 1, 100\nGPU1, 2, 128')
    sample = ok.copy()
    if issue=='outside':
        sample.update(at=8)
    elif issue=='empty':
        sample.update(pids='GPU0, 1, 100')
    elif issue=='extra':
        sample['pids']+='\nGPU1, 3, 200'
    elif issue=='monitor':
        sample.update(error='missed')
    elif issue=='exit':
        f = folder/'gpu1.json'
        write(f,{**read(f),'rc':1})
    elif issue=='corrupt':
        write(tmp_path/'task-1'/'trial'/'launch.json',dict(time=dict(wall=5.1)))
    (folder/'gpu-processes.jsonl').write_text(json.dumps(sample)+'\n')
    with pytest.raises(AssertionError):
        dispatch._publish_timing(folder,jobs)
    assert not list(tmp_path.glob('*/accepted.json'))
    assert len(list(tmp_path.glob('*/trial/done.json')))==2


def test_timing_seal(tmp_path, monkeypatch):
    folder,jobs = timing_jobs(tmp_path,monkeypatch)
    write(folder/'gpu-processes.jsonl',dict(at=6,pids='GPU0, 1, 100\nGPU1, 2, 128\nGPU2, 3, 150'))
    dispatch._publish_timing(folder,jobs)
    assert all(read(tmp_path/j['task']/'accepted.json')['task']==j['task'] for j in jobs)
    with pytest.raises(AssertionError):
        dispatch._publish_timing(folder,jobs)


def test_mapping_preserves_permission(tmp_path,monkeypatch):
    devices = {n:'GPU'+str(n) for n in (1,3,4)}
    monkeypatch.setattr(runner,'idle',lambda:devices)
    monkeypatch.setattr(runner,'META',tmp_path)
    write(tmp_path/'hardware.json',dict(devices=devices))
    jobs = [dict(arm=a,op=o,cost=n) for a in 'LMHN' for o in ('Q','K16') for n in (1,2,3)]
    runner.timer_map(jobs,tmp_path,2)
    assert {j['gpu'] for j in jobs}=={1,3}
    for a in 'LMHN':
        for o in ('Q','K16'):
            assert len({j['gpu'] for j in jobs if j['arm']==a and j['op']==o})==1
    previous = list(map(dict,jobs))
    runner.timer_map(jobs,tmp_path,3)
    assert previous==jobs
