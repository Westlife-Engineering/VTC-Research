"""Parallel CPU verification of independent archived shards. Preserve the original assembly and lock."""
from pathlib import Path
from types import FunctionType
import importlib
import inspect
import multiprocessing as mp
import os
import sys
import time
from common6 import require,hashfile

PIN={
'P19':('spatial_coverage','wc','e7db27b3a5300bd1ee2012818dec46c86d422bd4af1cfe5057f42bfaac9ef40d',
       '5c9f0ffb2280464e8d9c6cd1d411c6c8ac29209109aba45d4341b5962402919e'),
'P25':('residual_scale','rs','4f66adafe7fc7f94b5b3962bb96681cfd3c4d864c99dca9615d83fa54e5e8736',
       '42ab77dc3a8d6bf4cb2878bfaedc4accf75994ac32a3bf9746cb6b88d0f8483e')}
CTX=None


def one(item):
    stage,validator,stamp,inventory,authorization,parents,phase=CTX
    key,job=item
    logs={}
    extra=(logs,) if stage=='P25' else ()
    done,records=validator.inspect_job(key,job,stamp,inventory,authorization,*extra)
    checked=[]
    for receipt,row,sample,held in records:
        expected=parents.get(sample,phase,held)
        values=validator.validate_payload(row,sample,held,job,expected,done['fingerprint'])
        checked.append((receipt,values,sample,held))
    require(done['images']==len(checked),'row count')
    return key,job,done,checked,logs


def ordered(stage,n,validator,jobs,stamp,inventory,authorization,parents,phase,logs):
    global CTX
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and CTX is None,'CPU audit')
    CTX=stage,validator,stamp,inventory,authorization,parents,phase
    begin=time.time()
    try:
        with mp.get_context('fork').Pool(min(n,len(jobs)))as pool:
            for i,((key,job),(tag,received,done,records,hashes))in enumerate(zip(
                 jobs.items(),pool.imap(one,jobs.items()),strict=True),1):
                require(key==tag and received==job,'signed order')
                for path,sha in hashes.items():
                    require(logs.setdefault(path,sha)==sha,'shard log collision')
                if i<=2 or i%10==0 or i==len(jobs):
                    print('checked',stage,phase,i,len(jobs),round(time.time()-begin,2),flush=True)
                yield i,key,job,done,records
    finally:
        CTX=None


def bind(stage,workers):
    """Only the outer scheduling changes. Exact original helpers verify every row."""
    directory,prefix,one_sha,two_sha=PIN[stage]
    path=Path(__file__).resolve().parent.parent/directory
    stem='extension.'+directory+'.'+prefix
    validator=importlib.import_module(stem+'_accept')
    control=importlib.import_module(stem+'_process')
    for obj,filename,ref in ((validator,prefix+'_accept.py',one_sha),(control,prefix+'_process.py',two_sha)):
        require(Path(obj.__file__).resolve()==path/filename and hashfile(path/filename)==ref,'sealed validator')
    require(validator.audit is control.audit,'audit entry')
    def stream(*args):
        return ordered(stage,workers,validator,*args)
    # Keep all preceding and following steps of the pinned validator in a private namespace.
    code=inspect.getsource(validator.audit)
    extra=', logs' if stage=='P25' else ''
    original="""    for i, (key, job) in enumerate(jobs.items(), 1):
        done, records = inspect_job(key, job, stamp, inventory, scope['authorization']%s)"""%extra
    changed="""    for i, key, job, done, records in stream(
            jobs, stamp, inventory, scope['authorization'], parents, phase, %s):"""%('logs'if stage=='P25'else '{}')
    block="""            expected = parents.get(sample, phase, held)
            values, replayed, equivalent, matches = validate_payload(
                row, sample, held, job, expected, done['fingerprint'])"""
    require(code.count(original)==1 and code.count(block)==1,'known audit shape')
    code=code.replace(original,changed).replace(block,'            values, replayed, equivalent, matches = row')
    namespace=dict(vars(validator),stream=stream)
    exec(compile(code,'<pinned row verification '+stage+'>','exec'),namespace)
    return FunctionType(control.main.__code__,dict(vars(control),audit=namespace['audit']))


if __name__=='__main__':
    stage=sys.argv.pop(1)
    workers=int(sys.argv.pop(1))
    require(1<=workers<=28 and stage in PIN and sys.argv[1]in ('accept','verify'),'parallel CPU validation')
    require(stage!='P19'or sys.argv[1]=='verify','P19 read-only')
    print('validator',stage,workers,hashfile(__file__),PIN[stage],flush=True)
    bind(stage,workers)()
