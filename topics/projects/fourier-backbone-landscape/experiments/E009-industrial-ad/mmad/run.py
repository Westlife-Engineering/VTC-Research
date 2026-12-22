"""E009 MMAD. Launch in this directory. Workers claim consecutive image blocks."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CFG = Path(os.environ.get('E009_MMAD_CFG', 'resolved.json'))
GROUPS = ['fourier','base']
CHUNK = 12


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def lines(p):
    with p.open() as f:
        return [json.loads(r) for r in f]


def dump(p, d):
    with p.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write('\n')


def resolve(root):
    old = json.loads(Path('../resolved.json').read_bytes())
    cfg = {k:old[k] for k in ('vanilla','fourier','upstream','precision','attention','batch','seed','replicates')}
    cfg.update(root=str(root), run_id=root.name, host='gpu41', tier=3, round=1, max_gpu=8,
               base='2e2b5bd0a32663b6896b92e909953d432af0bb07',
               e001='c44f9d0a329554699c62da10532c73555bbc0fcf',
               dataset_revision='13e5c0e403fb9c9a09babfab20027bc03736fb97',
               evaluator='49db95b39b49acd344c7b915d0b422b09d303102',
               head=str(root/'selector/visionselector-3b-head.safetensors'),
               revisions={k:old['revisions'][k] for k in ['vanilla','fourier','compressor']},
               model_lock=sha('../../E008-qwen25vl-3b-fourier-finetune/models.lock.json'),
               counts={'Anomaly Detection':8297,'Defect Classification':4688,'Defect Localization':4878},
               preprocess='RGB PIL bicubic direct 672x672', reference='random_templates[0] before query except Z',
               visual_rows={'Z-V':[576],'O-V':[576,576],
                            **{z+'-'+m:r for m in 'FDS' for z,r in
                               [('Z',[256]),('O',[576,256]),('C',[256,256])]}},
               projection='last', generation='greedy, EOS 151643 or 151645, max 8', tf32=False,
               parser='E001 parse_fixed plus parse_strict (single-letter) sensitivity',
               bootstrap='source x product x path status; resample image clusters within stratum',
               manifest_sha256=sha(root/'manifest.jsonl'), smoke_sha256=sha(root/'smoke.jsonl'))
    cfg['revisions']['selector']='ac2d08a1957b6154bd8bd77c273e55055d71d7d6'
    dump(CFG,cfg)
    dump(root/CFG,cfg)


def lock(cfg):
    root = Path(cfg['root'])
    files = [Path(p) for p in ['engine.py','run.py','selector.py','selector-lock.json','data.py',
                               'resolved.json','../spectral.py','../routing.py']]
    files += [root/'manifest.jsonl', root/'smoke.jsonl', Path(cfg['head'])]
    assert cfg['manifest_sha256']==sha(root/'manifest.jsonl') and cfg['smoke_sha256']==sha(root/'smoke.jsonl')
    files.append(CFG)
    if 'combined_counts' in cfg:
        files.extend([Path('diagnostic.py'), Path('extend.py')])
    folder = Path(cfg['head']).parent
    asset = json.loads((folder/'asset-check.json').read_bytes())
    smoke = json.loads((folder/'smoke-gpu7.json').read_bytes())
    assert smoke['head_file_sha256'] == asset['head_file_sha256'] == sha(cfg['head'])
    assert len(smoke['samples'])==2 and smoke['budget']==256
    assert sha(root/'data-lock.json')==json.loads((root/'data-receipt.json').read_bytes())['lock_sha256']
    files.extend([root/'data-lock.json',root/'data-receipt.json',folder/'asset-check.json',
                  folder/'smoke-gpu7.json', Path('selector_assets.py'), Path('selector_smoke.py'),
                  Path('verify.py'), Path.home()/'vtc-assets/baseline-sources/gpu41-official/S2Prune/s2prune/qwen.py'])
    return {str(p):sha(p) for p in files}


def device_list():
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'],text=True)
    return {int(i):[u,int(mem),int(util)] for i,u,name,mem,util in
            (r.split(', ') for r in raw.splitlines()) if name=='NVIDIA GeForce RTX 3090'}


def claim(folder, group, count):
    with (folder/(group+'.cursor')).open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        index=int(f.read() or 0)
        while index<count and (folder/f'{group}-{index:05}.jsonl').exists():
            index+=CHUNK
        f.seek(0)
        f.truncate()
        f.write(str(index+CHUNK))
        f.flush()
        return index


def worker(cfg, group, phase, folder, tag):
    begin=time.time()
    root=Path(cfg['root'])
    smoke=phase=='smoke'
    if not smoke:
        assert json.loads((root/'validated.json').read_bytes())['locks']==lock(cfg)
    import torch
    from engine import Host, ARMS
    rows=lines(root/('smoke.jsonl' if smoke else 'manifest.jsonl'))
    host=Host(cfg,group)
    print('model ready',time.time()-begin,flush=True)
    ready=time.time()
    count=images=0
    parts=[]
    while True:
        i=0 if smoke else claim(folder,group,len(rows))
        if i>=len(rows):
            break
        t=time.time()
        path=folder/f'{group}-{i:05}.jsonl'
        temp=path.with_suffix('.'+tag+'.partial')
        batch=rows if smoke else rows[i:i+CHUNK]
        with temp.open('x') as f:
            for row in batch:
                if group == 'fourier' and 'combined_counts' in cfg:
                    from diagnostic import observe
                    result = observe(host, row, smoke)
                else:
                    result = host.run_image(row,smoke=smoke)
                assert len(result)==len(row['questions'])*len(ARMS[group])
                for r in result:
                    assert r['rows']==cfg['visual_rows'][r['arm']]
                    r.update(run_id=cfg['run_id'],worker=tag)
                    f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                images+=1
                count+=len(result)
                f.flush()
        assert not path.exists()
        temp.rename(path)
        parts.append(i)
        print('block',i,'images',images,'requests',count,'seconds',round(time.time()-t,3),flush=True)
        if smoke:
            break
    dump(folder/(tag+'.receipt.json'),dict(tag=tag,group=group,begin=begin,ready=ready,end=time.time(),
         count=count,images=images,blocks=parts,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
         allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))


def launch(cfg, phase, devices, fcount, suffix):
    root=Path(cfg['root'])
    folder=root/suffix
    folder.mkdir(exist_ok=phase=='evaluate')
    assert devices and len(set(devices))==len(devices)<=8
    if phase=='evaluate':
        assert json.loads((root/'validated.json').read_bytes())['locks']==lock(cfg)
        for g in GROUPS:
            cursor=folder/(g+'.cursor')
            if cursor.exists():
                cursor.rename(cursor.with_suffix('.cursor-'+str(time.time_ns())))
    info=device_list()
    assert all(info[d][1]<100 and info[d][2]==0 for d in devices),info
    jobs={}
    def spawn(d,group):
        tag=f'{group}-gpu{d}-{time.time_ns()}'
        argv=[sys.executable,'-u','run.py','worker','--group',group,'--tag',tag,'--suffix',suffix,'--stage',phase]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=info[d][0],PYTHONDONTWRITEBYTECODE='1',
                 PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='42')
        dump(folder/(tag+'.command.json'),dict(command=argv,device=info[d],ts=time.time()))
        with (folder/(tag+'.log')).open('x') as log:
            jobs[d]=(subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT),group,tag)
        print('started',tag,flush=True)
    for i,d in enumerate(devices):
        spawn(d,'fourier' if i<fcount else 'base')
    total=sum(1 for _ in (root/'manifest.jsonl').open())
    failures=[]
    while jobs:
        for d,(p,g,tag) in list(jobs.items()):
            if p.poll() is None:
                continue
            print('finished',tag,p.returncode,flush=True)
            jobs.pop(d)
            if p.returncode:
                failures.append(tag)
            elif phase=='evaluate':
                other=GROUPS[1-GROUPS.index(g)]
                cursor=folder/(other+'.cursor')
                if cursor.exists() and int(cursor.read_text() or 0)<total-CHUNK:
                    if device_list()[d][1]<100:
                        spawn(d,other)
        time.sleep(1)
    assert not failures,failures


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['resolve','worker','smoke','evaluate'])
    p.add_argument('--root',type=Path)
    p.add_argument('--group',choices=GROUPS)
    p.add_argument('--stage')
    p.add_argument('--suffix',default='blocks')
    p.add_argument('--devices',type=int,nargs='+')
    p.add_argument('--fourier',type=int,default=3)
    p.add_argument('--tag')
    args=p.parse_args()
    assert socket.gethostname()=='gpu41' and __debug__
    if args.action=='resolve':
        resolve(args.root)
    else:
        cfg=json.loads(CFG.read_bytes())
        if args.action=='worker':
            worker(cfg,args.group,args.stage,Path(cfg['root'])/args.suffix,args.tag)
        else:
            assert args.action!='smoke' or args.suffix!='blocks'
            launch(cfg,args.action,args.devices,args.fourier,args.suffix)
