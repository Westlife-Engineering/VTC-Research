"""Single local dispatcher for short, pre-registered GPU41 batches; restore original reservation."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
import traceback
import uuid

from .locks import ROOT, REAL, REVISION, disk, digest, verify

EXP = Path(os.environ['LT_EXP'])
WORK = EXP.parents[4]
RES = Path.home() / 'llava_latency_benchmark'
SH = RES / 'benchmark.sh'
SESSION = 'llava_latency_benchmark'
CODE = sys.executable
SCRIPTSHA = '1c2372fe000326643fea773274e527ca3c6faf1b0d95f18780f63b413f01abc7'
GPU_IDS = set(range(8))
TIMEOUT = 1740


def command(*cmd):
    return sp.check_output([str(c) for c in cmd], text=True).strip()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def event(msg, **data):
    print(json.dumps({'at':stamp(), 'event':msg, **data}, ensure_ascii=False), flush=True)


def new(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def read(path):
    return json.loads(path.read_bytes())


def gpus():
    raw = command('nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv,noheader,nounits')
    result = {}
    for line in raw.splitlines():
        i, uid, name, mem, util = line.split(', ')
        result[int(i)] = dict(uuid=uid, name=name, mem=int(mem), util=int(util), pids=[])
    byid = {v['uuid']: k for k, v in result.items()}
    for line in command('nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits').splitlines():
        uid, pid = line.split(', ')
        result[byid[uid]]['pids'].append(int(pid))
    assert set(result) == GPU_IDS and all('RTX 3090' in x['name'] for x in result.values())
    return result


def proc(pid):
    try:
        d = Path(f'/proc/{pid}')
        if d.stat().st_uid != os.getuid():
            return None
        return (d / 'cmdline').read_bytes().decode().strip('\0').split('\0')
    except (OSError, ValueError):
        return None


def supervisor():
    v = sp.run(['tmux', 'list-panes', '-t', '='+SESSION, '-F', '#{pane_pid}'],
               capture_output=True, text=True)
    if v.returncode:
        return False
    pid = int(v.stdout.strip())
    assert proc(pid) == ['bash', str(SH), 'run']
    env = Path(f'/proc/{pid}/environ').read_bytes().decode().split('\0')
    for var in env:
        if var.startswith('GPUS='):
            assert var == 'GPUS=0,1,2,3,4,5,6,7'
        if var.startswith('REPEATS='):
            assert var == 'REPEATS=500'
    return True


def owned_card(i, d):
    file = RES / f'gpu{i}.pgid'
    if not file.is_file():
        return False
    pg = int(file.read_text())
    if proc(pg) != ['bash', str(SH), 'card', str(i), d['uuid']] or os.getpgid(pg) != pg:
        return False
    if not d['pids']:
        return False
    for pid in d['pids']:
        p = proc(pid)
        if not (p and os.getpgid(pid) == pg and any(x.endswith('/measure.py') for x in p)
                and any(x.startswith(str(RES / f'gpu{i}')+'/') for x in p)):
            return False
    return True


def reservation_check():
    assert os.getuid() == SH.stat().st_uid and digest(SH) == SCRIPTSHA
    assert supervisor(), 'original supervisor missing'
    gpu = gpus()
    eligible = []
    for i, d in gpu.items():
        file = RES / f'gpu{i}.pgid'
        if file.exists():
            pg = int(file.read_text())
            assert proc(pg) == ['bash', str(SH), 'card', str(i), d['uuid']] and os.getpgid(pg) == pg
            if owned_card(i, d) or not d['pids']:
                eligible.append(i)
        elif not d['pids']:
            eligible.append(i)
    event('reservation_precheck', devices=gpu, eligible=eligible)
    assert eligible
    return eligible


def original(action):
    assert action in ('start','stop') and digest(SH) == SCRIPTSHA
    env = dict(os.environ, GPUS='0,1,2,3,4,5,6,7', REPEATS='500')
    for var in ['PYTHONPATH', 'LT_EXP', 'LT_ROOT', 'CUDA_VISIBLE_DEVICES', 'XDG_CACHE_HOME',
                'TORCH_HOME','HF_HOME','PYTHONNOUSERSITE','TRANSFORMERS_OFFLINE','HF_HUB_OFFLINE']:
        env.pop(var, None)
    r = sp.run(['bash',str(SH),action],env=env,capture_output=True,text=True,timeout=60,check=True)
    event('original_'+action, output=r.stdout.strip(), stderr=r.stderr.strip())


def restore(wait=120):
    if not supervisor():
        original('start')
    assert supervisor()
    end = time.monotonic() + wait
    while True:
        gpu = gpus()
        held = [i for i, d in gpu.items() if owned_card(i, d)]
        occupied = [i for i, d in gpu.items() if d['pids'] and i not in held]
        if len(held)+len(occupied) == 8 or time.monotonic() > end:
            event('reservation_restored', held=held, occupied=occupied, devices=gpu)
            if len(held)+len(occupied) != 8:
                raise RuntimeError('reservation not fully restored')
            return
        time.sleep(2)


def materialize(spec):
    verify()
    # Snapshot worker code before reservation release. Any later changes only affect a new batch.
    tmp = ROOT / 'provenance' / ('src-'+uuid.uuid4().hex)
    tmp.mkdir()
    for name in ('lt','tests','configs'):
        shutil.copytree(EXP / name, tmp / name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('env.sh', 'PLAN.md', 'TREE.md'):
        shutil.copy2(EXP / name, tmp / name)
    (tmp/'tracked.diff').write_bytes(sp.check_output(['git','diff','HEAD','--',str(EXP)],cwd=WORK))
    (tmp/'status.txt').write_text(command('git','status','--short','--branch')+'\n')
    new(tmp/'sha256.json', {str(f.relative_to(tmp)):digest(f) for f in sorted(tmp.rglob('*')) if f.is_file()})
    src_hash = digest(tmp/'sha256.json')
    commit = command('git','rev-parse','HEAD')
    jobs = []
    for inp in spec['jobs']:
        cfg = dict(seed=42, side=448, taps=[16], slots=[0], ref_k=[16], start=0, stop=None,
                   stride=1, soft_limit=1580, k=64, fields=['vis','type','loc','binding'])
        cfg.update(spec.get('common', {}))
        cfg.update(inp)
        assert len(cfg['slots']) == len(cfg['ref_k']) and cfg['soft_limit'] <= 1620
        assert cfg['action'] in ('prepare','smoke','train','eval','timing')
        files = [ROOT/'manifests'/(name+'.jsonl') for name in cfg['panels']]
        cfg['manifests'] = {str(f):digest(f) for f in files}
        cfg['model_revision'] = REVISION
        cfg['dataset_revision'] = REAL
        cfg['source_hash'] = src_hash
        cfg['source_dir'] = str(tmp)
        cfg['commit'] = commit
        cfg['env_hash'] = digest(ROOT/'provenance/pip.freeze')
        cfg['precision'] = 'BF16 host / FP32 adapter'
        cfg['attention'] = 'sdpa'
        cfg['timeout_seconds'] = TIMEOUT
        parents = cfg['parents'] = list(cfg.get('parents', []))
        for key in ('init','resume','gate'):
            if cfg.get(key):
                file = Path(cfg[key])
                cfg[key+'_sha256'] = digest(file)
                if file.parent.name not in parents:
                    parents.append(file.parent.name)
        if cfg.get('request_suite'):
            from .request_protocol import validate
            assert len(spec['jobs'])==1
            validate(cfg)
        elif cfg['action']=='timing':
            from .timing import protocol
            assert len(spec['jobs'])==1
            for arm in cfg['timing_arms']:
                weight=Path(arm['init'])
                assert digest(weight)==arm['init_sha256'] and weight.parent.name in parents
            protocol(cfg)
            if cfg.get("timing_reference"):
                from .timing_reference import validate
                validate(cfg)
        for parent in parents:
            assert (ROOT/'runs'/parent/'exit.json').is_file(), parent
        ident = command(CODE, WORK/'tools/register_run.py', '--new-id', '--host', 'gpu41')
        out = ROOT / 'runs' / ident
        out.mkdir()
        new(out/'config.json',cfg)
        jobs.append((out, cfg))
    new(tmp/'jobs.json', {d.name:c['label'] for d,c in jobs})
    event('registered', batch=spec['batch'], src=str(tmp), jobs=read(tmp/'jobs.json'))
    return jobs


def start_job(i, state, job):
    d, cfg = job
    assert not state['pids'] and state['mem'] < 500 and state['util'] <= 5
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=state['uuid'], PYTHONPATH=cfg['source_dir'])
    args = [CODE, '-B', '-u', '-m', 'lt.worker', str(d)]
    cmd = 'cd '+shlex.quote(str(EXP))+' && source ./env.sh && cd '+shlex.quote(cfg['source_dir'])+' && '\
           +f"CUDA_VISIBLE_DEVICES={state['uuid']} PYTHONPATH={shlex.quote(cfg['source_dir'])} "+shlex.join(args)
    new(d/'request.json', dict(gpu=i, state=state, at=stamp(), command=cmd,
                                config_sha256=digest(d/'config.json')))
    with (d/'stdout.log').open('xb') as log:
        t = time.monotonic()
        p = sp.Popen(args, cwd=cfg['source_dir'], env=env, stdout=log, stderr=sp.STDOUT, start_new_session=True)
    event('started', gpu=i, label=cfg['label'], pid=p.pid, run=d.name)
    return p, t, d, cfg


def end_job(i, state, reason):
    p, t, d, cfg = state
    if (d/'exit.json').exists():
        return read(d/'exit.json')['status']
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:
            p.wait(timeout=15)
        except sp.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=8)
    elapsed = time.monotonic()-t
    result = read(d/'result.json') if (d/'result.json').exists() else {}
    status = 'passed' if p.returncode == 0 and result.get('complete') else (
        'incomplete' if p.returncode == 75 or reason != 'exited' else 'failed')
    receipt = dict(status=status, at=stamp(), rc=p.returncode, reason=reason, seconds=elapsed,
                   gpu_hours=elapsed/3600, gpu=i, pid=p.pid, free_bytes=shutil.disk_usage(ROOT).free)
    new(d/'exit.json',receipt)
    event('finished', label=cfg['label'], run=d.name, **receipt)
    return status


def run(spec):
    assert socket.gethostname() == 'gpu41' and __debug__ and WORK.name == 'VTC-Research-lt-e001'
    assert command('git','branch','--show-current') == 'gpu41/lightweight-training-e001'
    assert spec['jobs'] and len({j['label'] for j in spec['jobs']}) == len(spec['jobs'])
    disk(int(spec.get('reserve_gib', 32)) << 30)
    active, failed = {}, []
    eligible = reservation_check()
    pending = materialize(spec)
    started = False
    cleanup = False
    try:
        cleanup = True
        original('stop')
        assert not supervisor()
        timer = time.monotonic()
        while pending or active:
            now = time.monotonic()
            disk(8 << 30)
            for i, state in list(active.items()):
                p, t, d, c = state
                if p.poll() is None and now - t < TIMEOUT:
                    continue
                status = end_job(i, state, 'deadline' if p.poll() is None else 'exited')
                del active[i]
                if status != 'passed':
                    failed.append(d.name)
            if pending:
                states = gpus()
                for i in eligible:
                    if not pending:
                        break
                    s = states[i]
                    if i not in active and not s['pids'] and s['mem'] < 500 and s['util'] <= 5:
                        active[i] = start_job(i, s, pending.pop(0))
                        started = True
                        timer = time.monotonic()
                if not active and time.monotonic()-timer > 45:
                    raise RuntimeError('no eligible free card')
            # As soon as all issued processes own CUDA contexts the original supervisor
            # can safely cover idle cards and every subsequent exit, including crashes.
            if not pending and not supervisor():
                live = gpus()
                if all(state[0].pid in live[i]['pids'] for i,state in active.items()):
                    original('start')
            if pending or active:
                time.sleep(1.2)
    finally:
        try:
            for i, state in active.items():
                try:
                    end_job(i, state, 'cancelled')
                except Exception:
                    traceback.print_exc()
            for d, c in pending:
                if not (d/'exit.json').exists():
                    new(d/'exit.json',dict(at=stamp(), status='incomplete', reason='not dispatched', gpu_hours=0))
        finally:
            if cleanup:
                restore()
    if failed or not started:
        raise RuntimeError(f'failed or incomplete: {failed}')


def combine(specs):
    """Combine independent, ready batches into one GPU handoff, keeping each worker's limits."""
    if len(specs)==1:
        return specs[0]
    assert specs
    tasks=[]
    for spec in specs:
        assert set(spec)<=set(['batch','common','jobs','reserve_gib'])
        for j in spec['jobs']:
            c={**spec.get('common',{}),**j}
            assert c['action']!='timing'
            tasks.append(c)
    assert len(tasks)==len({j['label'] for j in tasks})
    return dict(batch='+'.join(s['batch'] for s in specs),jobs=tasks,
                reserve_gib=sum(s.get('reserve_gib',32) for s in specs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spec', type=Path, nargs='*')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--restore', action='store_true')
    a = ap.parse_args()
    with (ROOT / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def cancel(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, cancel)
        if a.restore:
            restore()
        elif a.check:
            verify()
            reservation_check()
            event('ready', root=str(ROOT), available=disk(), work=str(WORK), python=CODE)
        else:
            run(combine([read(spec) for spec in a.spec]))


if __name__ == '__main__':
    main()
