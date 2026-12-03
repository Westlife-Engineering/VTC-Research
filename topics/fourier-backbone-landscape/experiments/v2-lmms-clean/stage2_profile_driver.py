"""Run the two native ladders, validate paired results, then isolate each pressure probe."""
import csv
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from stage2_eval import ROOT, START, check_budget

PROF = ROOT/'logs/s2a-profile'
ENV = {**os.environ, 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
SCRIPT = ROOT/'src/profile_latency.py'
SUMMARY = ROOT/'src/profile_summary.py'
DEADLINE = START+12600-30

def execute(file, args, output):
    check_budget()
    with output.open('x') as log:
        p = subprocess.Popen([sys.executable, str(file), *map(str,args)], stdout=log,
                             stderr=subprocess.STDOUT, cwd=ROOT, env=ENV, start_new_session=True)
        try:
            while p.poll() is None:
                check_budget()
                try: p.wait(timeout=8)
                except subprocess.TimeoutExpired: pass
            return p.returncode
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try: p.wait(timeout=5)
                except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)

def profile(arm, cap=None):
    name = f'native-{arm}' if cap is None else f'pressure-{cap}-{arm}'
    out = PROF/f'{name}.jsonl'
    args = ['run','--input-dir',PROF/'input','--arm',arm,'--output',out,'--deadline-epoch',DEADLINE]
    if cap is not None: args += ['--upsample',cap]
    rc = execute(SCRIPT,args,PROF/f'{name}.log')
    if rc:
        events = [json.loads(s) for s in out.read_text().splitlines()] if out.exists() else []
        if cap and events and events[-1]['kind']=='oom':
            return False
        raise RuntimeError(f'{name} exited {rc}')
    return True

def summary(name):
    command = [PROF,'--output',PROF/name]
    if execute(SUMMARY,command,PROF/(name+'.log')):
        raise RuntimeError('paired profiling validation failed')
    with (PROF/name).open() as stream: return list(csv.DictReader(stream))

if __name__ == '__main__':
    assert (ROOT/'logs/s2a-diagnostics/summary.json').is_file()
    pids = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if pids.strip(): raise RuntimeError('GPU occupied: '+pids)
    PROF.mkdir()
    if execute(SCRIPT,['prepare','--output-dir',PROF/'input'],PROF/'prepare.log'):
        raise RuntimeError('Input selection failed')
    for arm in ('W0','W1'): profile(arm)
    paired = summary('regular.csv')
    assert paired and any(row['W0_status']==row['W1_status']=='complete' for row in paired)
    failed=set()
    for cap in (3072,4096):
        for arm in ('W0','W1'):
            if arm not in failed and not profile(arm,cap): failed.add(arm)
    summary('summary.csv')
