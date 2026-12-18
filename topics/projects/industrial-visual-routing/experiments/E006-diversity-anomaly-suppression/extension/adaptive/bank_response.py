"""Measure how selectors affect the frozen Qwen response to each held-out normal image."""
import os
from pathlib import Path
from time import time

import numpy as np
import torch

import features6
import routes
from common6 import (cohort, digest, hashfile, keyset, load, put, require, run_dir, verify_entry)
from contract6 import packet, recover, save_row
from normal_support import LAYERS, MAP_ORDER
from response_plan import TAG, ARMS, NEW, OLD, check, install
from worker6 import Session, trace_identity, validate_replay


def drop(tensor,image,width):
    require(len(tensor)%width==0 and 0<=image<len(tensor)//width,'reference index')
    return torch.cat((tensor[:image*width],tensor[(image+1)*width:]),dim=0)


def route(merger,blocks,bank,i):
    """An entire normal image is unavailable to every selector, including AP and SETS."""
    unit=features6.normalize(merger)
    normal=drop(bank.unit,i,576)
    first=int(i==0)
    initial=bank.merger[first*576:(first+1)*576]
    a0,distances,indices=features6.stable_neighbors(unit,normal)
    gram=unit@unit.T
    layer={}
    for n in LAYERS:
        selected=drop(bank.layers[n],i,2304)
        level,ref=features6.patch_scores(blocks[n],selected,need_template=n==16)
        if n==16:
            anchor=ref
        layer[n]=level
        del selected
    orders=routes.select_e005(sim=gram,a0=a0,methods=OLD)
    result=routes.select_routes(sim=gram,a0=a0,unit_merger=unit,merger=merger,first_merger=initial,
        nn_indices=indices,nn_distances=distances,unit_bank=normal,layer_anomaly=layer,
        reference16=anchor,patches16=blocks[16].view(576,4,-1),config_ids=NEW)
    orders.update(result.orders)
    require(tuple(orders)==ARMS,'wrong selector count')
    raw={k:packet(v.cpu().numpy()) for k,v in zip(MAP_ORDER,(a0,*layer.values()),strict=True)}
    return orders,raw,first


class ReferenceSession(Session):
    def __init__(self,experiment):
        parent=install()
        require(check(parent)==experiment,'unexpected seal')
        super().__init__(parent)
        self.seal=experiment

    def readout(self,s,inp,a,order):
        require(a in ARMS,'wrong reference selector')
        self.selected=torch.as_tensor(order,dtype=torch.long,device=self.device)
        spec=self.specs.Arm(label=a,mode='E6',k=192)
        f,info=self.engine.prefill(s,inp,spec,trace=True)
        token=self.engine.decode(f,s,trace=True)
        del f
        out=self.base.cpu({**info,**token})
        verify_entry(out,192)
        require(out['selection_order']==order.tolist(),'changed selection order')
        return out

    def score_normal(self,s,bank,refs,i):
        inp,mapping,blocks=self.vision(s,verify=True)
        require(torch.equal(inp.visual_tokens,bank.merger[i*576:(i+1)*576]),'held-out embedding mismatch')
        require(all(torch.equal(features6.normalize(blocks[n]),
                                bank.layers[n][i*2304:(i+1)*2304]) for n in LAYERS),
                'held-out layer or patch order')
        start=time()
        orders,maps,first=route(inp.visual_tokens,blocks,bank,i)
        routed=time()
        outputs={a:self.readout(s,inp,a,orders[a]) for a in ARMS}
        trace_identity(self.engine,inp,self.base,mapping)
        finished=time()
        repeats={}
        if i==0:
            for a in reversed(ARMS):
                out=self.readout(s,inp,a,orders[a])
                validate_replay(out,outputs[a],a)
                repeats[a]=digest(out)
        trace_identity(self.engine,inp,self.base,mapping)
        return dict(mapping=mapping,library=bank.signature,excluded=i,template=refs[first]['id'],
                    membership=keyset(refs[:i]+refs[i+1:]),maps=maps,outputs=outputs,repeats=repeats,
                    routing_s=routed-start,readout_s=finished-routed,reverse_s=time()-finished)

    @torch.inference_mode()
    def run(self,task):
        job=task['job']
        path=run_dir(TAG)
        key=task['key']
        fp=task['fingerprint']
        require(job['experiment']==check(self.stamp)==self.seal and digest(job)==fp and
                load(path/'jobs.json')[key]==job and job['config']==hashfile(path/'config.json')
                and job['run']==path.name and job['folder']==str(path),'reference task mismatch')
        folder=Path(task['attempt'])
        ds,cat=job['dataset'],job['category']
        refs=cohort(ds,'cal')[0][cat]
        group=refs[job['start']:job['stop']]
        require(keyset(refs)==job['reference'] and keyset(group)==job['keys'],'changed membership')
        torch.cuda.reset_peak_memory_stats()
        begin=time()
        bank=self.load_bank(ds,cat)
        require(bank.signature==job['bank'],'reference library')
        rows=[]
        for offset,s in enumerate(group):
            start=time()
            i=job['start']+offset
            require(s['split']=='dev' and s['official']=='train' and not s['gold'],'normal image only')
            rec=recover(folder,offset,s,fp)
            if rec is None:
                result=self.score_normal(s,bank,refs,i)
                row=dict(fingerprint=fp,experiment=self.seal,run=path.name,source=ds,category=cat,
                         split=s['split'],id=s['id'],group_id=s['group_id'],image=s['sha256'],
                         physical=task['physical'],uuid=task['uuid'],start=start,end=time(),**result)
                rec=save_row(folder,offset,row,fp)
            rows.append(rec)
            print('normal',ds,cat,i,len(refs),round(time()-start,3),time(),flush=True)
        torch.cuda.synchronize()
        require(job['experiment']==check(self.stamp),'sources changed')
        put(folder/'done.json',dict(key=key,run=path.name,start=begin,end=time(),fingerprint=fp,
            experiment=self.seal,rows=rows,images=len(group),physical=task['physical'],uuid=task['uuid'],
            pid=os.getpid(),peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved()))
