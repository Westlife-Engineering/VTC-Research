"""Read anonymous integer mass grids. Neither labels nor detector weights are needed."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import zlib

import numpy as np

from redistribution import joint
from signalops.pixels import sealed_predictions
from signalops.provenance import checked, digest, read, sha
from signalops.windows import AREAS, greedy, grid
from . import axes, peaks

METHODS = ('Q01','Q11','Q19','FLapEnergy','DPhaseLow','DLapLow','K16Near','K16xCross')
MAPS = ('Raw','Peak','Mean','Axes','Rows','Columns','Shift')
RULES = tuple(f'{n}_{s}' for n in MAPS for s in ('G','J'))
FIELDS = ('constant','axes_constant','rows_fraction','columns_fraction','residual_fraction')
FOCAL = {'Peak':('Raw','Mean'),'Axes':('Raw','Rows','Columns','Shift')}
PAIRS = [(f'{n}_{s}',f'{c}_{s}') for n,cs in FOCAL.items() for c in cs for s in ('G','J')]
PAIRS += [(f'{n}_J','Raw_G') for n in FOCAL]
assert len(PAIRS)==14 and len(set(PAIRS))==len(PAIRS)


def decode(uid,w,h,entry,buf):
    """Check all three archived areas against the same quota. Return unnormalized scores."""
    offset,length = entry['integrals']
    buf.seek(offset)
    stream = zlib.decompressobj()
    flat = np.frombuffer(stream.decompress(buf.read(length)),dtype='<i4')
    assert stream.eof and not stream.unused_data and not stream.unconsumed_tail
    assert [(x[0],x[1]) for x in entry['windows']]==list(AREAS)
    assert len({hot for _,hot in AREAS})==1 and AREAS[0]==(10,10)
    hi,equal,empty,error = map(int,flat[:4])
    quota = 10*w*h-1000*hi
    assert 0<=hi<hi+equal<=w*h and 0<quota<=1000*equal
    assert empty==int(equal==w*h)==int(entry['empty']) and not error
    scores = {}
    pos = 4
    for area,_,*expect in entry['windows']:
        x,_,side,_ = grid(w,h,area)
        end = pos+2*len(x)
        count = flat[pos:end].reshape(-1,2).astype(np.int64)
        assert count.shape==(len(x),2) and 1000*equal*side**2<2**62
        assert np.all((count>=0)&(count<=[hi,equal])) and np.all(count.sum(1)<=side**2)
        v = count[:,0]*(1000*equal)+count[:,1]*quota
        assert int(v.max())<=10*(w*h)**2
        assert greedy(uid,w,h,area,v,1000*equal*side**2)==expect
        scores[area]=v
        pos = end
    assert pos==len(flat)
    return scores[10],scores[5]


def solve(uid,w,h,primary,small):
    """A tie for the joint optimum requires >=3 possible endpoints of an optimal pair."""
    x,y,s,valid = grid(w,h,10)
    assert len(x)<2**16
    rc,diag = axes.scores(w,h,primary)
    maps = {'Raw':primary,**peaks.scores(w,h,small),**rc}
    assert tuple(maps)==MAPS
    index = []
    ties = []
    for v in maps.values():
        # This normalization only bounds integer pair totals. No density is compared across rules.
        result = joint.select(uid,w,h,v,max(1,int(v.max())))
        i,j = result._greedy_indices
        index.extend([result._greedy_indices,result._joint_indices])
        first = np.count_nonzero(valid & (v==v[i]))
        disjoint = (abs(x-x[i])>=s)|(abs(y-y[i])>=s)
        second = np.count_nonzero(disjoint & (v==v[j]))
        optimal = np.count_nonzero(result._totals==result.joint_total)
        assert first>0 and second>0 and optimal>=2
        ties.extend([max(first,second)>1,optimal>2])
    return np.array(index,dtype='<u2'),np.array(ties,dtype=bool),[diag[f] for f in FIELDS]


def verify_request(j,cert,req,protocol):
    """The manifest is public metadata. Full requests live only inside accepted attempts."""
    assert j['kind']==cert['kind']=='quality' and j['task']==cert['task']==digest(['quality',req])
    assert req['protocol']==protocol and digest(req)==cert['request']
    assert req['arm']==j['arm'] and req['methods']==j['methods'] and req['op']==j['op']
    assert len(req['reference'])==int(j['ref'])


def blind_packet(args):
    parent,j,accepted,protocol,blind,output = args
    import pandas as pd
    folder = parent/'tasks'/j['task']
    cert = read(checked(folder/'accepted.json',accepted))
    p = folder/cert['attempt']
    assert cert==read(p/'done.json') and cert['task']==j['task']
    for name in ('request.json','seal.json'):
        checked(p/name,cert['files'][name])
    req,rows = sealed_predictions(p)
    verify_request(j,cert,req,protocol)
    old_path,hash_ = blind
    original = pd.read_pickle(checked(old_path,hash_)).set_index(['method','uid'],verify_integrity=True)
    assert original.arm.eq(req['arm']).all() and len(original)==len(req['queries'])*len(req['methods'])
    rows = rows[len(req['support']):]
    ids = [r['uid'] for r in rows]
    w,h = req['native']
    x,y,side,_ = grid(w,h,10)
    files = []
    with (p/'grid.z').open('rb') as stream:
        for m in req['methods']:
            if m not in METHODS:
                continue
            data = []
            truth = original.loc[m].loc[ids]
            for r,g,t in zip(rows,truth.greedy,truth.joint,strict=True):
                uid = r['uid']
                entry = r['methods'][m]
                sample = solve(uid,w,h,*decode(uid,w,h,entry,stream))
                for expected,(i,k) in zip((g,t),sample[0][:2],strict=True):
                    assert (x[i],y[i],x[k],y[k],side)==expected
                data.append(sample)
            name = f"{j['cat']}-{j['arm']}-{m}.npz"
            indices,ties,diag = map(np.asarray,zip(*data))
            assert indices.shape==(len(ids),len(RULES),2) and ties.shape==indices.shape[:-1]
            assert diag.shape==(len(ids),len(FIELDS)) and np.isfinite(diag).all()
            np.savez_compressed(output/name,ids=ids,indices=indices,ties=ties,diag=diag,
                                arm=j['arm'],method=m,source=j['task'],size=(w,h))
            files.append((name,sha(output/name),len(ids)))
    return files


def blind(parent,stage,out,workers):
    quality = read(stage/'quality-accepted.json')
    blind = stage/'readout-blind'
    saved = read(blind/'receipt.json')
    assert saved['quality']==sha(stage/'quality-accepted.json')
    args = []
    for j in read(checked(stage/'quality-plan.json',quality['plan'])):
        if set(j['methods'])&set(METHODS):
            name = j['task']+'.pkl'
            args.append((parent,j,quality['tasks'][j['task']],quality['protocol'],
                         (blind/name,saved['files'][name]),out))
    with ProcessPoolExecutor(workers) as pool:
        info = [v for batch in pool.map(blind_packet,args) for v in batch]
    files = {x:y for x,y,_ in info}
    assert len(files)==len(info)==28*len(METHODS)
    n = sum(z for _,_,z in info)
    assert n==926*len(METHODS)*4
    return dict(files=files,raw=n,ordered_pairs=n*len(RULES),replayed_area_pairs=n*3,prior_pairs=n*2)
