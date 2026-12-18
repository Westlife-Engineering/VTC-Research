"""One immutable query, one B1 LM call for each new configuration; anchors unscored."""
import hashlib
import os
from pathlib import Path
from time import time, perf_counter

import numpy as np
import torch

import cross_routes
import extra_routes
import features6
from common6 import (R, cohort, keyset, digest, hashfile, load, put, require, verify_entry)
from contract6 import (items_for, packet, read_row, recover, save_row, unpack)
from stage6 import read_index
from worker6 import Session, compare_inputs, trace_identity, trace_positions, validate_replay
from design import ADDED, AXES, MATCH, NEW, SHARED
from freeze import check, install, original


def distinct_rows(x,bank):
    """Within each reference find its first best patch, then stable-sort the images.

    Matching the original GEMM chunking matters even if only the argmin is used.
    The 576 × N transient matrix stays in VRAM; it is never written to disk.
    """
    require(len(bank)%576==0 and len(bank)//576>=12,'need 12 independent normal images')
    values=torch.cat([(1.-(x@b.T).clamp_(-1.,1.)) for b in bank.split(features6.BANK_BLOCK)],dim=1)
    best,idx=values.view(len(x),-1,576).min(dim=2)
    ids=best.argsort(dim=1,stable=True)[:,:12]
    return (ids*576+idx.gather(1,ids)).contiguous()


def choose(merger,blocks,bank,expected):
    x=features6.normalize(merger)
    gram=x@x.T
    a0,dist,idx=features6.stable_neighbors(x,bank.unit,k=1024)
    require(np.array_equal(a0.cpu().numpy(),unpack(expected['signals']['a0'])), 'A0 drift')
    unique=distinct_rows(x,bank.unit)
    require(torch.equal(unique[:,0],idx[:,0]), 'first neighbor mismatch')
    a16,ref=features6.patch_scores(blocks[16],bank.layers[16],True)
    a24,_=features6.patch_scores(blocks[24],bank.layers[24])
    for arm,values in (('AN16',a16),('A2_block_24',a24)):
        require(np.array_equal(values.cpu().numpy(),unpack(expected['signals'][expected['signal_keys'][arm]])),
                f'{arm} signal differs')
    kwargs=dict(x=x,bank=bank.unit,indices=idx,a0=a0,sim=gram,a16=a16,ref16=ref)
    one,d1=extra_routes.select(**kwargs,distinct=unique)
    fact,d2=cross_routes.select(**kwargs,a24=a24,specs={**NEW,**MATCH})
    for arm in set(one)&set(fact):
        require(np.array_equal(one[arm],fact[arm]),'single/factor endpoint mismatch')
    traces={**one,**fact}
    outputs={a:traces[a] for a in ADDED}
    diag={a:d1[a] if a in AXES else d2[a] for a in ADDED}
    for a,spec in NEW.items():
        item=diag[a]
        if spec['c']=='rank':
            require(item['max_step_candidate_mass_error']<=1.e-9,'per-step coverage scale changed')
    details=dict(top1024=hashlib.sha256(idx.to(torch.int32).cpu().numpy().tobytes()).hexdigest(),
                 distinct=features6.tensor_hash(unique), ref16=packet(ref.cpu().numpy()),
                 residual10=packet(cross_routes._residual_profile(x,bank.unit,idx,need_sim=False)[0]))
    return outputs,diag,{a:traces[a] for a in SHARED},details


class Extension(Session):
    def __init__(self,experiment):
        previous=install()
        require(check()==experiment,'wrong job manifest')
        self.experiment=experiment
        super().__init__(previous)
        self.indexes={}

    def infer(self,s,inp,arm,order):
        require(arm in ADDED,'unknown extension arm')
        self.selected=torch.as_tensor(order,dtype=torch.long,device=self.device)
        spec=self.specs.Arm(label=arm,mode='E6',k=192)
        f,info=self.engine.prefill(s,inp,spec,trace=True)
        result=self.engine.decode(f,s,trace=True)
        del f
        record=self.base.cpu(dict(**info,**result))
        verify_entry(record,192)
        require(record['selection_order']==order.tolist(),'entry does not match saved trajectory')
        return record

    def score_extra(self,s,bank,phase):
        start=perf_counter()
        tag=original(phase,s['source'])
        if tag not in self.indexes:
            self.indexes[tag]=read_index(tag,self.stamp)
        receipt=self.indexes[tag][s['id']]
        prior=read_row(receipt)
        historical=self.history.get(s)
        inp,mapping,blocks=self.vision(s,verify=phase=='smoke')
        compare_inputs(s,mapping,historical,bank)
        trace_positions(inp,historical)
        require(prior['mapping']==mapping and prior['library']==bank.signature and
                prior['group_id']==s['group_id'] and prior['image']==s['sha256'],'parent association')
        ready=perf_counter()
        orders,diag,anchors,details=choose(inp.visual_tokens,blocks,bank,prior)
        original_arms={**historical['arms'],**prior['outputs']}
        for a,order in anchors.items():
            require(order.tolist()==original_arms[a]['selection_order'],f'endpoint drift {a}')
        selection=perf_counter()
        timings={}
        rows={}
        for a in ADDED:
            then=perf_counter()
            rows[a]=self.infer(s,inp,a,orders[a])
            timings[a]=perf_counter()-then
        trace_identity(self.engine,inp,self.base,mapping)
        done=perf_counter()
        repeats={}
        if phase=='smoke':
            pilot=cohort('KSDD2','smoke')[1]
            if s['id'] in (pilot[0]['id'],pilot[8]['id']):
                p,m,b=self.vision(s,verify=True)
                require(m==mapping,'smoke input')
                other,again,aliases,d=choose(p.visual_tokens,b,bank,prior)
                require(details==d and diag==again,'diagnostic replay')
                for a in reversed(ADDED):
                    replayed=self.infer(s,p,a,other[a])
                    validate_replay(replayed,rows[a],a)
                    repeats[a]=digest(replayed)
                trace_identity(self.engine,p,self.base,mapping)
        return dict(outputs=rows,diagnostics=diag,features=details,anchor_order_hash=digest(
                    {a:v.tolist() for a,v in anchors.items()}),parent_row=receipt['sha'],
                    parent_run=prior['run'],mapping=mapping,bank=bank.hash,library=bank.signature,repeats=repeats,
                    timings=dict(input_checks_and_vision=ready-start,routes=selection-ready,
                    lm=done-selection,isolated=perf_counter()-done,by_arm=timings))

    @torch.inference_mode()
    def run(self,task):
        from stages import check_job
        job,fp=task['job'],task['fingerprint']
        require(digest(job)==fp and self.experiment==check(),'source or key mismatch')
        check_job(job,self.experiment)
        folder=Path(task['attempt'])
        ds,cat,phase=job['dataset'],job['category'],job['phase']
        samples=items_for(job)
        torch.cuda.reset_peak_memory_stats()
        start=time()
        bank=self.load_bank(ds,cat)
        load_seconds=time()-start
        records=[]
        for i,s in enumerate(samples):
            begin=time()
            rec=recover(folder,i,s,fp)
            if rec is None:
                result=self.score_extra(s,bank,phase)
                row=dict(fingerprint=fp,experiment=self.experiment,run=job['run'],start=begin,end=time(),
                         source=ds,category=cat,phase=phase,id=s['id'],split=s['split'],group_id=s['group_id'],
                         image=s['sha256'],physical=task['physical'],uuid=task['uuid'],**result)
                rec=save_row(folder,i,row,fp)
            records.append(rec)
            print('progress',task['key'],i+1,len(samples),rec['sha'][:12],time()-begin,time(),flush=True)
        torch.cuda.synchronize()
        check_job(job,self.experiment)
        require(self.experiment==check() and [r['id'] for r in records]==[s['id'] for s in samples],
                'incomplete or changed task')
        put(folder/'done.json',dict(key=task['key'],fingerprint=fp,rows=records,experiment=self.experiment,
            start=start,end=time(),load_seconds=load_seconds,run=job['run'],dataset=ds,phase=phase,
            category=cat,keys=keyset(samples),images=len(samples),physical=task['physical'],
            uuid=task['uuid'],pid=os.getpid(),bank=bank.signature,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
