"""Stage 2A offline data mounting and supervised native evaluation."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path('/root/autodl-tmp/vtc-lmms-clean')
SYSTEM = Path('/root/vtc-lmms-clean')
START = 1796251184
BASE = (1528307712, 22381309952)
TASKS = {'ocrbench': ('OCRBench', 'echo840/OCRBench', 'default', 'test', 1000),
         'docvqa_val': ('DocVQA', 'lmms-lab/DocVQA', 'DocVQA', 'validation', 5349)}

def check_budget():
    used = [int(line.split()[0]) for line in subprocess.check_output(
        ['du', '-sB1', SYSTEM, ROOT], text=True).splitlines()]
    if time.time() > START + 12600 - 30 or any(
            u - b > limit * 2**30 - 96 * 2**20
            for u, b, limit in zip(used, BASE, (1, 5))):
        raise RuntimeError(f'Budget stop: {used}')

def mount():
    for name, repo, config, split, count in TASKS.values():
        src = sorted((ROOT/'data'/name).rglob(f'{split}-*.parquet'))
        assert sum(pq.ParquetFile(f).metadata.num_rows for f in src) == count
        dest = ROOT/'datasets'/repo
        dest.mkdir(parents=True, exist_ok=True)
        for file in src:
            link = dest / file.name
            if not link.exists():
                link.symlink_to(file)
            assert link.resolve() == file
        card = f'---\nconfigs:\n- config_name: {config}\n  data_files:\n  - split: {split}\n    path: "{split}-*.parquet"\n---\n'
        path = dest/'README.md'
        if path.exists():
            assert path.read_text() == card
        else:
            path.write_text(card)
        print(name, len(src), count, flush=True)

def run(tag, task, arm, limit):
    log = ROOT/'logs'/tag
    if not (log/'end').exists():
        cmd = ['bash', 'src/run.sh', tag, task, arm, 'chat']
        if tag == 's2a-full-docvqa_val-W1':
            cmd += ['--verbosity', 'DEBUG']
        if limit: cmd += ['--limit', str(limit)]
        p = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
        try:
            while p.poll() is None:
                check_budget()
                try: p.wait(timeout=10)
                except subprocess.TimeoutExpired: pass
            if p.returncode: raise RuntimeError(tag)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
    results = list((log/'results').rglob('*results*.json'))
    assert len(results) == 1, tag
    result = json.loads(results[0].read_text())['results'][task]
    samples = list((log/'results').rglob('*samples*.jsonl'))
    assert len(samples) == 1 and sum(1 for _ in samples[0].open()) == (limit or TASKS[task][-1])
    print(tag, result, flush=True)

if __name__ == '__main__':
    mount()
    for phase, limit in [('smoke', 4), ('full', None)]:
        for task in TASKS:
            for arm in ['W0', 'W1']:
                check_budget()
                run(f's2a-{phase}-{task}-{arm}', task, arm, limit)
