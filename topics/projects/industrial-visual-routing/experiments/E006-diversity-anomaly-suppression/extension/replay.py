"""Post-E006 cross-card integrity check on dev. No calibration or test inputs."""
import os, sys, time, subprocess as sp, fcntl
from pathlib import Path
from common6 import R, load, put, require, digest, hashfile, run_dir, cohort, keyset
from fleet6 import devices, is_free
from contract6 import check, read_row, QWEN_NEW
from stage6 import read_index
ROOT=R/'extension/replay'
SELF=Path(__file__).resolve()

def worker(g, folder):
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    lock=(R/'extension'/f'g{g}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from worker6 import Session, torch, validate_replay
    stamp=check()
    dev=cohort('KSDD2','dev')[1]
    index=read_index('dev',stamp)
    st=devices()[g]
    require(st['uuid']==uid and is_free(st),'no longer idle')
    put(folder/'binding.json',dict(time=time.time(),state=st,stamp=stamp,script=hashfile(SELF),
            physical=g,pid=os.getpid(),parent=run_dir('dev').name,scope=keyset(dev[g::8])))
    process=Session(stamp)
    with torch.inference_mode():
        bank=process.load_bank('KSDD2','surface')
        for n in range(g,len(dev),8):
            s=dev[n]
            if (ROOT/'stop').exists(): break
            if n//8%4==0:
                state=devices()[g]
                require(state['uuid']==uid and state['pids']==[os.getpid()],'other compute')
            begin=time.time()
            orig=read_row(index[s['id']])
            out=process.score(s,bank,'dev')
            for a in QWEN_NEW: validate_replay(out['outputs'][a],orig['outputs'][a],a)
            for k in ('mapping','signals','signal_keys','neighbor_cosines','bank','library','direct'):
                require(digest(out[k])==digest(orig[k]),'trace '+k)
            put(folder/f'{n:04}.json',dict(index=n,id=s['id'],id_hash=index[s['id']]['sha'],time=begin,end=time.time(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                verified={a:digest(v) for a,v in out['outputs'].items()},
                signals=digest(out['signals']),timings=out['timings']))
            print('verified',g,n,time.time(),flush=True)
    print('exit',g,time.time(),flush=True)

def main():
    ROOT.mkdir(parents=True)
    slots={}
    def launch(g,st):
        folder=ROOT/str(g)
        folder.mkdir()
        uid=st['uuid']
        started=time.time()
        with (folder/'process.log').open('xb') as out:
            cmd=[sys.executable,'-B','-u',str(SELF),str(g),str(folder)]
            p=sp.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),stdout=out,stderr=sp.STDOUT)
        slots[g]=p
        put(folder/'start.json',dict(start=started,pid=p.pid,uuid=uid,physical=g,cmd=cmd,version=hashfile(SELF)))
        print('start',g,uid,p.pid,started,flush=True)
    while True:
        state=devices()
        with (ROOT/'observations.jsonl').open('a') as out:
            import json
            print(json.dumps(dict(time=time.time(),devices=state)),file=out)
        for g,st in state.items():
            if g not in slots and is_free(st) and not (ROOT/'stop').exists():launch(g,st)
            elif g in slots and slots[g] and slots[g].poll() is not None:
                rc=slots[g].returncode
                put(ROOT/str(g)/'end.json',dict(end=time.time(),code=rc))
                print('exit',g,rc,time.time(),flush=True)
                slots[g]=None
        if not any(slots.values()) and (len(slots)==8 or (ROOT/'stop').exists()):break
        time.sleep(1)
if __name__=='__main__':
    if len(sys.argv)==1: main()
    else: worker(int(sys.argv[1]),Path(sys.argv[2]))
