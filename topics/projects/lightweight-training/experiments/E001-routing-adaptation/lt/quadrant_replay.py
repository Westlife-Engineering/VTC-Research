"""CPU-only on the training routing panel: protected quadrants and adaptive reference checks."""
from collections import Counter
import json
import os
from pathlib import Path
import time

import torch

from .host import Adapter, slot_info
from .learn import inputs
from .locks import digest
from .evidence import Comparison
from .paired_reference import POLICIES
from .quadrants import FEATURES
from .regions_compact import region_vectors
from .routes import Routes
from .routes_map_extract import load, panel, TRAIN


@torch.inference_mode()
def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))<=4
    print('dataset',digest(TRAIN))
    for module in ('quadrants','evidence','routes','paired_reference','quadrant_replay'):
        print(module,digest(Path(__file__).with_name(module+'.py')))
    t = time.monotonic()
    models={}
    for name in ('map',*FEATURES):
        torch.manual_seed(42)
        models[name]=Comparison(Adapter('m512'),name).eval()
    print('parameters', {key:sum(p.numel() for p in m.parameters() if p.requires_grad) for key,m in models.items()})
    seen=set()
    moved=Counter()
    for row in panel():
        if row['category'] in seen:
            continue
        seen.add(row['category'])
        q,qid,qsha=load(row['view_id'],row['image_sha256'])
        r,rid,rsha=load(row['support_view_ids'][0],row['support_sha256s'][0])
        pair=Routes(q,[r])
        f,anchor,sub=region_vectors(pair)
        print(row['group_id'],qid,qsha,rid,rsha)
        for k in (16,64):
            config=dict(action='eval',ref_k=[16],feature='map')
            standard=slot_info(inputs(pair,'wide',k,config))
            for policy in POLICIES:
                ref,query=slot_info(inputs(pair,'ref_'+policy,k,config))
                assert standard[-1]==query
                if policy=='pool':
                    assert standard[0]==ref
            base=inputs(pair,'quad',k,config)[1]
            moved[k,base['meta']['promoted']]+=1
            assert base['meta']['peaks']==anchor.tolist()
            assert len(set(base['idx'].tolist())-set(standard[-1]['idx']))==base['meta']['promoted']
            for feature,model in models.items():
                x=inputs(pair,'quad',k,dict(config,feature=feature))[1]
                assert torch.equal(base['z'],x['z']) and torch.equal(base['extra'],x['extra'][:,:8])
                assert torch.equal(x['z'],model(x['z'],x['extra']))
                if feature!='map':
                    assert int(x['extra'][:,8].sum())==4 and x['meta']['children']==sub.tolist()
                if feature=='v_peak':
                    delta=x['extra'][torch.searchsorted(x['idx'],anchor),9:]/(1280**.5)-f[:,1:]
                    assert delta.abs().max()<1e-6
    assert len(seen)==24
    print('passed',len(seen),'promoted',dict(moved),'seconds',time.monotonic()-t)


if __name__=='__main__':
    check()
