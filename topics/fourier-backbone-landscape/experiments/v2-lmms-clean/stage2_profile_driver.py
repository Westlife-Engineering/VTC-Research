"""Run and validate the paired single-page resolution ladders."""
import csv
import os
import signal
import subprocess
import sys
from pathlib import Path
from stage2_eval import ROOT, CODE, check_budget

PROF = ROOT/'logs/s2a-profile'
TABLES = CODE/'s2a-profile'
ENV = {**os.environ, 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
SCRIPT = CODE/'profile_latency.py'
SUMMARY = CODE/'profile_summary.py'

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

def profile(arm):
    name = f'native-{arm}'
    out = PROF/f'{name}.jsonl'
    args = ['run','--input-dir',PROF/'input','--arm',arm,'--output',out]
    rc = execute(SCRIPT,args,PROF/f'{name}.log')
    if rc:
        raise RuntimeError(f'{name} exited {rc}')

def summary(name):
    TABLES.mkdir(exist_ok=True)
    command = [PROF,'--output',TABLES/name,'--samples-output',PROF/(Path(name).stem+'-samples.csv')]
    if execute(SUMMARY,command,PROF/(name+'.log')):
        raise RuntimeError('paired profiling validation failed')
    with (TABLES/name).open() as stream: return list(csv.DictReader(stream))

if __name__ == '__main__':
    assert (CODE/'s2a-diagnostics/summary.json').is_file()
    pids = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if pids.strip(): raise RuntimeError('GPU occupied: '+pids)
    PROF.mkdir()
    if execute(SCRIPT,['prepare','--output-dir',PROF/'input'],PROF/'prepare.log'):
        raise RuntimeError('Input selection failed')
    for arm in ('W0','W1'): profile(arm)
    paired = summary('summary.csv')
    completed = {}
    for row in paired:
        states = (row["W0_status"], row["W1_status"])
        if states == ("saturated", "saturated"):
            continue
        if states != ("complete", "complete"):
            raise RuntimeError(f"Incomplete regular profile: {row}")
        completed.setdefault(row["nominal_visual_token_cap"], set()).add(int(row["output_tokens"]))
    if not completed or any(lengths != {1, 16, 64} for lengths in completed.values()):
        raise RuntimeError(f"Missing regular generation lengths: {completed}")
