"""Enumerate selections and seal their descriptions using only RGB-side evidence."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from aggregation.grids import verify_request
from redistribution import joint
from redistribution.space import guard
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, checked, digest, read, sha
from signalops.windows import grid, greedy
from .orbit import build as orderings
from . import peak

COUNTS = ('first','ordered','unordered','joint_pairs')


def sealed(pair,uid):
    orbit = orderings(pair)
    details = orbit.describe()
    primary = pair._greedy_indices
    x,y,s,_ = grid(pair.w,pair.h,10)
    alt = greedy(digest(['tie-diagnostic',uid]),pair.w,pair.h,10,pair._values,pair.denom)
    alternative = tuple(int(np.flatnonzero((x==u)&(y==v)).item()) for u,v in (alt[:2],alt[2:4]))
    assert alt[4]==s and orbit.contains(*primary) and orbit.contains(*alternative)
    counts = [int(details[k]) for k in COUNTS]
    assert 1<=counts[0]<=counts[1] and 1<=counts[2]<=counts[1]<=2*counts[2] and counts[3]>0
    assert len(details['fingerprint'])==64
    return orbit, (primary,pair._joint_indices,alternative), counts, details['fingerprint']


def packet(args):
    parent,j,fp,protocol,methods,out = args
    guard()
    folder = parent/'tasks'/j['task']
    cert = read(checked(folder/'accepted.json',fp))
    path = folder/cert['attempt']
    assert cert==read(path/'done.json')
    for name in ('request.json','seal.json'):
        checked(path/name,cert['files'][name])
    req,rows = sealed_predictions(path)
    verify_request(j,cert,req,protocol)
    queries = rows[len(req['support']):]
    ids = [q['uid'] for q in queries]
    assert ids==[q['uid'] for q in req['queries']]
    result = []
    with (path/'grid.z').open('rb') as stream:
        for m in methods:
            values,denoms,indices,ties,proofs = [],[],[],[],[]
            for q in queries:
                uid = q['uid']
                entry = q['methods'][m]
                pair = joint.decode(stream,uid,*req['native'],entry)
                _,idx,n,proof = sealed(pair,uid)
                assert (n[1]>1)==(max(entry['windows'][0][9:])>1)
                values.append(pair._values)
                denoms.append(pair.denom)
                indices.append(idx)
                ties.append(n)
                proofs.append(proof)
            name = f"{j['cat']}-{j['arm']}-{m}.npz"
            np.savez_compressed(out/name,method=m,arm=j['arm'],size=req['native'],ids=ids,
                values=np.asarray(values,dtype='<i8'),denoms=np.asarray(denoms,dtype='<i8'),indices=indices,
                counts=ties,proofs=proofs)
            result.append((name,sha(out/name),len(ids),j['arm'],m,j['cat'],digest(ids)))
            if m in peak.BASE:
                for alias,more in peak.blind_records(j,m,req,queries,stream,sealed).items():
                    name = f"{j['cat']}-{j['arm']}-{alias}.npz"
                    v,d,idx,n,proof = zip(*more)
                    np.savez_compressed(out/name,method=alias,arm=j['arm'],size=req['native'],ids=ids,
                        values=np.asarray(v,dtype='<i8'),denoms=np.asarray(d,dtype='<i8'),indices=idx,
                        counts=n,proofs=proof)
                    result.append((name,sha(out/name),len(ids),j['arm'],alias,j['cat'],digest(ids)))
    return result


def build(sources,out,workers):
    work = []
    methods = set()
    all_cells = set()
    for root,stage,own in sources:
        accepted = read(stage/'quality-accepted.json')
        jobs = read(checked(stage/'quality-plan.json',accepted['plan']))
        assert set(accepted['tasks'])=={j['task'] for j in jobs}
        assert not methods.intersection(own)
        methods.update(own)
        for j in jobs:
            active = [m for m in j['methods'] if m in own]
            if not active:
                continue
            work.append((root,j,accepted['tasks'][j['task']],accepted['protocol'],active,out))
            for m in active:
                key = (j['arm'],m,j['cat'])
                assert key not in all_cells
                all_cells.add(key)
    files,order = {},{}
    n = 0
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(packet,work):
            for name,fp,count,a,m,c,identity in block:
                assert name not in files and order.setdefault(c,identity)==identity
                files[name]=fp
                if m not in peak.METHODS:
                    all_cells.remove((a,m,c))
                n += count
    assert not all_cells and len(methods)==50 and len(order)==7
    assert len(files)==7*len(ARMS)*(len(methods)+4) and n==4*926*54
    return dict(files=files,maps=4*926*50,packets=len(work),methods=len(methods),cells=7*200,
                peak_maps=16*926,peak_cells=7*16)
