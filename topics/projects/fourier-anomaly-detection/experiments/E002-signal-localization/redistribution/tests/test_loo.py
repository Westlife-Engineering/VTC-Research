"""CPU-only integration checks. All RGB inputs and packet identities are synthetic."""
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from explore import worker as runtime
from redistribution import crossing, catalog, loo, worker
from signalops.provenance import canonical, digest, read, sha, write
from signalops.spectral import Spectral
from signalops.windows import image_score


@pytest.fixture(scope='module', autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _images(n):
    g = torch.Generator().manual_seed(777)
    return [Spectral(torch.rand((3,23,33),generator=g)) for _ in range(n)]


def test_dispatch_and_scope():
    q, *refs = _images(17)
    keys = ['context','bands','PACKS','METHODS','NORMAL','BASE']
    previous = {key:getattr(runtime,key) for key in keys}
    with worker.configured() as service:
        for op, names in catalog.PACKS.items():
            if op in crossing.PACKS:
                model = [crossing.prepare(x) for x in refs]
            else:
                model, _, _ = service.original.fit(op, refs if op in catalog.NORMAL else [], [], False)
            values, _, _ = service.responses(names,q,model)
            assert set(values) == set(names)
            for method in names:
                single, _, _ = service.responses([method],Spectral(q.rgb.clone()),model,audit=False)
                assert torch.equal(values[method], single[method])
                assert values[method].dtype == torch.float32
    assert all(getattr(runtime,k) is v for k,v in previous.items())


@pytest.fixture(scope='module')
def sample():
    bank = _images(16)
    inputs = bank + [bank[0], Spectral(torch.zeros(3,23,33)), bank[1], bank[2]]
    ids = [digest(i) for i in range(len(inputs))]
    scope = {'cell':dict(db='a2',width=33,height=23,bank=ids[:16],cal=ids[16:17],queries=ids[17:])}
    features = list(map(crossing.prepare,bank))
    data = {}
    for op,names in crossing.PACKS.items():
        folds, rows = [], []
        for i,(x,uid) in enumerate(zip(inputs,ids,strict=True)):
            refs = features[:i]+features[i+1:] if i<16 else features
            maps, diag = crossing.compute(names,x,refs)
            scores = {m:float(image_score(v)) for m,v in maps.items()}
            if i<16:
                values = {m:dict(mean=float(v.mean()),top=scores[m]) for m,v in maps.items()}
                folds.append(dict(uid=uid,train=ids[:i]+ids[i+1:16],values=values,diagnostics=diag))
            else:
                meta = dict(scores=scores) if i==16 else dict(methods={m:dict(score=v) for m,v in scores.items()})
                rows.append(dict(uid=uid,failed=False,effective=uid,meta=dict(diagnostics=diag),**meta))
        data[op] = folds,rows
    return scope,data


def _packets(path,sample,quality=False):
    scope, data = sample
    cfg = scope['cell']
    result, scored, tasks = {}, {}, {}
    for arm in loo.ARMS:
        for op,names in crossing.PACKS.items():
            folds,rows = data[op]
            def items(role):
                return [dict(uid=u,rgb=u,effective=u) for u in cfg[role]]
            req = dict(methods=names,protocol='synthetic',arm=arm,op=op,size=[33,23],native=[33,23],
                       reference=items('bank'),support=items('cal') if quality else [],
                       queries=items('queries') if quality else [])
            folder = path/arm/op
            key = (arm,'cell',op)
            result[key] = folder
            tasks[key] = digest(['quality',req])
            write(folder/'request.json',req)
            write(folder/'heldout.json',folds)
            files = {'heldout.json':sha(folder/'heldout.json')}
            if quality:
                (folder/'pred.jsonl').write_bytes(b''.join(canonical(row)+b'\n' for row in rows))
                for f in ('grid.z','matches.z'):
                    (folder/f).touch()
                files.update({f:sha(folder/f) for f in ('grid.z','matches.z','pred.jsonl')})
                for i,row in enumerate(rows[1:]):
                    for m,item in row['methods'].items():
                        scored[arm,row['uid'],m] = SimpleNamespace(category='cell',db='a2',score=item['score'],
                                                                  group=i//2,kind='tiny' if i==2 else 'normal')
            write(folder/'seal.json',dict(request=digest(req),reference=dict(uids=cfg['bank']),
                  support=len(req['support']),queries=len(req['queries']),methods=names,files=files))
    return result, scored, tasks


def test_holdout_audit(tmp_path,sample):
    packets,_,_ = _packets(tmp_path,sample)
    out = tmp_path/'summary'
    cert = loo.holdout_summary(packets,out,sample[0])
    assert cert['packets'] == 8 and cert['loo'] == 64
    frame = pd.read_csv(out/loo.COMPACT[0])
    assert (frame.references == 15).all()
    assert (frame.groups == 16).all()
    assert (frame.n_matches == 16*15*8).all()
    assert (frame.n_windows == 16*8).all()
    table = pd.read_csv(out/loo.COMPACT[2])
    folds = sample[1]['K16xCross'][0]
    expected = sum(x['values']['K16xRaw']['top'] for x in folds)/16
    assert table[table.method == 'K16xRaw'].mean_top.iloc[0] == pytest.approx(expected)
    packets.popitem()
    with pytest.raises(ValueError,match='missing'):
        loo.holdout_summary(packets,out,sample[0])


def test_macro_and_undefined_corr(tmp_path,sample):
    packets,scored,tasks = _packets(tmp_path,sample,True)
    out = tmp_path/'summary'
    cert = loo._summarize(packets,out,sample[0],scored,tasks)
    assert (cert['loo'],cert['query'],cert['cal']) == (64,12,4)
    support = pd.read_csv(out/loo.COMPACT[0])
    query = support[support.subset == 'query']
    assert (query.references == 16).all() and (query.images == 3).all() and (query.groups == 2).all()
    assert (query.n_zero_query_windows == 8).all()
    assert (query.zero_query_windows_fraction == .25).all()
    residuals = pd.read_csv(out/loo.COMPACT[1])
    normal = residuals[(residuals.subset == 'normal') & (residuals.method == 'K16xCross')]
    assert (normal.n_valid_corr == 1).all()
    expected = sample[1]['K16xCross'][1][2]['meta']['diagnostics']['K16xCross_z_match_corr']
    assert normal.z_match_corr.iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize('corruption', ['duplicate','self','distance','count','residual','seal'])
def test_reject_invalid_holdout(tmp_path,sample,corruption):
    packets,_,_ = _packets(tmp_path,sample)
    folder = packets['N','cell','K16xCross']
    folds = read(folder/'heldout.json')
    diag = folds[0]['diagnostics']
    if corruption == 'duplicate':
        folds[0] = folds[1]
    elif corruption == 'self':
        folds[0]['train'][0] = folds[0]['uid']
    elif corruption == 'distance':
        diag['match_mean'] *= 0.5
    elif corruption == 'count':
        diag['matches'] += 1
    elif corruption == 'residual':
        diag['K16xT_z_mean'] = 1
    elif corruption == 'seal':
        folds[0]['values']['K16xRaw']['top'] += 1
    write(folder/'heldout.json',folds)
    if corruption != 'seal':
        seal = read(folder/'seal.json')
        seal['files']['heldout.json'] = sha(folder/'heldout.json')
        write(folder/'seal.json',seal)
    with pytest.raises(ValueError):
        loo.holdout_summary(packets,tmp_path/'summary',sample[0])


def test_blind_worker_omits_held_reference(tmp_path,sample,monkeypatch):
    """Use the real runtime fold loop with synthetic frames and CPU device instrumentation."""
    scope, expected = sample
    uids = scope['cell']['bank']
    images = dict(zip(uids,_images(16),strict=True))
    request = dict(arm='L',protocol='synthetic',size=[33,23],native=[33,23],
                   op='K16xCross',methods=crossing.PACKS['K16xCross'],queries=[],support=[],
                   reference=[dict(uid=u,rgb=u,effective=u) for u in uids])
    write(tmp_path/'request.json',request)
    for name in ('memory_allocated','max_memory_allocated','reset_peak_memory_stats','max_memory_reserved'):
        monkeypatch.setattr(torch.cuda,name,lambda:0)
    monkeypatch.setattr(runtime,'decoded',lambda key:key['uid'])
    monkeypatch.setattr(runtime,'resize',lambda uid,size:uid)
    monkeypatch.setattr(runtime,'rgb_hash',lambda uid:uid)
    monkeypatch.setattr(runtime,'frame',images.__getitem__)
    monkeypatch.setattr(runtime,'tick',lambda:0)
    monkeypatch.setattr(runtime,'verify_maps',lambda maps,names,size:None)
    # Check the actual model rows, independently of the recorded training roster.
    compute = crossing.compute
    prepared = {u:crossing.prepare(x) for u,x in images.items()}
    seen = []
    def verify(names,query,model):
        uid, = [u for u,x in images.items() if x is query]
        train = [u for u in uids if u!=uid]
        assert len(model) == len(train) == 15
        for u,row in zip(train,model,strict=True):
            assert all(torch.equal(t,s) for t,s in zip(prepared[u],row,strict=True))
        seen.append(uid)
        return compute(names,query,model)
    monkeypatch.setattr(crossing,'compute',verify)
    loo.run_holdout(tmp_path,request)
    assert seen == uids
    assert loo.audit_packet(tmp_path) == (request, [], expected['K16xCross'][0])
    with pytest.raises(ValueError, match='already attempted'):
        loo.run_holdout(tmp_path,request)
    with pytest.raises(ValueError, match='reference-only'):
        loo.run_holdout(tmp_path,dict(request,queries=[dict(uid='outside')]))


def test_gather_matches_independent_holdout(tmp_path,sample,monkeypatch):
    from signalops import dispatch

    scope, _ = sample
    pre, _, _ = _packets(tmp_path/'before',sample)
    heldout = loo.holdout_summary(pre,tmp_path/'checks',scope)
    packets, scored, tasks = _packets(tmp_path/'after',sample,True)
    jobs = [dict(arm=a,cat=c,op=op,methods=crossing.PACKS[op],kind='quality',task=task)
            for (a,c,op),task in tasks.items()]
    monkeypatch.setattr(dispatch,'active',lambda j:packets[j['arm'],j['cat'],j['op']])
    images = pd.DataFrame([dict(arm=a,uid=u,method=m,area=10,hot=1,**vars(x))
                           for (a,u,m),x in scored.items()])
    result = loo.gather(jobs,scope,images,tmp_path/'summary')
    assert result['heldout'] == heldout['heldout']
    assert result['files']['crossing_loo.csv'] == heldout['files']['crossing_loo.csv']
    with pytest.raises(ValueError,match='duplicate'):
        loo.gather(jobs,scope,pd.concat([images,images.head(1)]),tmp_path/'summary')
    with pytest.raises(ValueError,match='ambiguous'):
        images.loc[0,'kind'] = 'tiny'
        loo.gather(jobs,scope,images,tmp_path/'summary')
