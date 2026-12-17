"""Run the E006 CPU gates in clean processes before locking an inference revision."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import time

from common6 import DS, HERE, H5, R, ROOT, digest, hashfile, load, plan_check, put, require
from contract6 import FILES, LOCK, check, freeze, runtime_snapshot


def hashes(names):
    return {str(n):hashfile(HERE/n) for n in names}


def validate():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','requires CPU-only environment')
    base=plan_check()
    initial=hashes(FILES)
    test_paths=sorted(f.name for f in HERE.glob('test_*.py'))+['stats_e005_regression.py','checks6.py']
    tests=hashes(test_paths)
    stamp=digest([initial,tests])[:18]
    folder=R/'checks'/stamp/str(time.time_ns())
    folder.mkdir(parents=True)
    runtime=runtime_snapshot()
    commands=[
        [sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v'],
        [sys.executable,'-B',str(HERE/'stats_e005_regression.py'),'--historical-e005-root',str(H5)]]
    meta=dict(sources=initial,tests=tests,base=base,runtime=runtime,commands=commands,
              directory=str(folder),start=time.time())
    put(folder/'commands.json',meta)
    print('Checking',folder,flush=True)
    logs={}
    for i,cmd in enumerate(commands):
        file=folder/f'cpu-{i}.log'
        with file.open('xb') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        logs[file.name]=dict(status=result.returncode,sha=hashfile(file),end=time.time())
        put(folder/f'cpu-{i}.json',logs[file.name])
        print(file,result.returncode,flush=True)
        result.check_returncode()
    text=(folder/'cpu-0.log').read_text()
    units=int(re.search(r'^Ran (\d+) tests in ',text,re.M).group(1))
    old=[json.loads(line) for line in (folder/'cpu-1.log').read_text().splitlines() if line.startswith('{')]
    compared=sum(sum(row['verified_fields'].values()) for row in old)
    require(units>=46 and '\nOK\n' in text and compared==3759 and [v['dataset'] for v in old]==list(DS),
            'incomplete unit or numerical check')
    require(hashes(FILES)==initial and hashes(test_paths)==tests and base==plan_check()
            and runtime_snapshot()==runtime,'changed under test')
    accepted=dict(meta,logs=logs,units=units,old_fields=compared,end=time.time(),passed=True)
    put(folder/'passed.json',accepted)
    print('Verified',units,'tests and',compared,'matched values',flush=True)
    dest=R/'control/tests.json'
    if not dest.is_file():
        put(dest,accepted)
    else:
        require(load(dest)['sources']==initial,'save and review previous revision before changing lock')
    return accepted


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['tests','freeze','check'])
    args=ap.parse_args()
    if args.action=='tests':
        validate()
    elif args.action=='freeze':
        print('Frozen',freeze(),LOCK)
    else:
        print('Checked',check(),LOCK)

