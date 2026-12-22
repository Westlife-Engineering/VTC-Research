"""Reconcile every shard, rebuild the per-image ledger, then reduce frozen scores."""
import csv
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from inputs import DATASETS, HERE, METHODS, cohort, dump, encode, geometry, p, records, roles
from run import accepted, paired, thresholds

RESULTS = HERE/'results'


def table(name, rows):
    with (RESULTS/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_bytes())


def check_selection(data):
    import numpy as np
    for m in ('AP','DINO','P61'):
        scores = np.asarray(data[m]['score_map'])
        assert scores.shape==(24,24) and np.isfinite(scores).all()
        if m != 'P61':
            assert sorted(np.argsort(-scores.ravel(),kind='stable')[:256]) == data[m]['selected']
    # Independent replay of the scaled P61 decision and the action actually delivered.
    v = data['P61']
    r = v['route']
    assert r['cp_pair']==[64,256] and r['prefix_position']==237 and r['swap_threshold']==5
    assert all(len(set(v[k]))==len(v[k])==256 for k in ('fr','fo','order'))
    divergence = 237-len(set(v['fr'][:237]) & set(v['fo'][:237]))
    assert r['prefix_divergence']==divergence
    positive = np.cumsum(np.sort(np.maximum(0, np.asarray(v['score_maps']['three']).ravel()))[::-1])
    assert r['cp31']==(positive[63]/positive[255] if positive[255] else 0)
    if r['pkb'] < 1.255:
        expected = ('L_FO','X_RO_2_FO') if r['ms']>=.75 else ('L_LR','X_RO_2_LR')
    elif r['cp31'] < .435696935861624:
        expected = ('B_A5_3','A5_side_3')
    elif divergence >= 5:
        expected = ('U_FO','X_OO_8_FO')
        assert v['order']==v['fo']
    else:
        expected = ('U_FR','X_OO_8_FR')
        assert v['order']==v['fr']
    assert expected==(r['branch'],r['action']) and sorted(v['order'])==v['selected']


def check_fourier(f,cfg):
    assert f['dct_grid']==[24,24] and f['dct_crop']==[[0,16],[0,16]] and f['dct_norm']=='ortho'
    assert f['original_grid']==[1,48,48] and f['grid']==[1,32,32]
    assert f['patch_commit']==cfg['revisions']['compressor']
    assert all(math.isfinite(x) and x>=0 for x in f['residual'])


def metadata(cfg, ds, role, s):
    w,h = s['size']
    return dict(run_id=cfg['run_id'], dataset=ds, split=role, id=s['id'], category=s['category'],
                group_id=s['group_id'], label=int(s['gold']), tiny=bool(s.get('micro')),
                size=s['size'], transform=dict(scale=[672/w,672/h],offset=[0,0],geometry=cfg['transform']),
                sha256=s['sha256'], pixel_sha=s['pixel_sha'], mask_sha=s['annotation_sha256'],
                image_path=s['image_path'], mask_path=s['mask_path'], **geometry(s))


def dispatch_info(folder):
    dispatch = read(folder/'dispatch.json')
    if not (folder/'shards.json').exists():
        return dispatch, [read(folder/f'{i}.json') for i in dispatch['ranks']]
    workers = []
    for part in read(folder/'shards.json'):
        path = Path(part['path'])
        if part['prefix']:
            # The initial processes were stopped to expand the fleet. Only actual
            # bank measurements and dispatch times survive, no allocator peaks.
            window = read(path.parent/'dispatch.json')
            banks = {}
            for line in path.with_suffix('.log').read_text().splitlines():
                if line.startswith('bank '):
                    _,cat,fragment = line.split(' ',2)
                    banks[cat] = json.loads(fragment.split(',"references":')[0]+'}')
            i=part['gpu']
            w=dict(start=window['start'],end=window['end'],gpu=i,rank=i,
                   name=window['gpus'][str(i)][1],banks=banks,n=len(part['ids']),
                   allocated=None,reserved=None,prefix=True)
            dispatch['start']=min(dispatch['start'],window['start'])
        else:
            w=read(path.with_suffix('.json'))
            assert w['n']==len(part['ids']) and w['gpu']==part['gpu']
        workers.append(w)
    return dispatch,workers


def resources(folder, ds, phase, rows, totals, out):
    dispatch, workers = dispatch_info(folder)
    info = dict(dataset=ds, phase=phase)
    for w in workers:
        name = 'Fourier' if w['rank']==0 else 'unpatched'
        banks = list(w['banks'].values())
        out.append(dict(info, scope='prefix_dispatch' if w.get('prefix') else 'worker', method=name, gpu=w['gpu'], gpu_count=1, model=w['name'],
            images=w['n'], seconds=w['end']-w['start'], images_s=w['n']/(w['end']-w['start']),
            peak_allocated=w['allocated'],peak_reserved=w['reserved'],
            bank_seconds=sum(b['seconds'] for b in banks),bank_bytes=sum(b['bytes'] for b in banks),
            bank_cache_hits=sum(b['dino']['cache_hit'] for b in banks),
            dino_bank_encode_s=sum(b['dino_seconds'] for b in banks),diag_s=None,dino_query_encode_s=None,
            shared_s=None,worker_seconds=None))
    for m in METHODS+['all']:
        subset = [w for w in workers if m=='all' or (m=='Fourier')==(w['rank']==0)]
        wall = max(w['end'] for w in subset)-min(w['start'] for w in subset)
        if m=='all':
            wall = dispatch['end']-dispatch['start']
        out.append(dict(info, scope='dispatch' if m=='all' else 'shared_window', method=m,
            gpu='|'.join(sorted({str(w['gpu']) for w in subset})),
            gpu_count=max(sum(bool(w.get('prefix'))==flag for w in subset) for flag in (True,False)),model=workers[0]['name'],
            images=len(rows), seconds=wall, images_s=len(rows)/wall,
            peak_allocated=None,peak_reserved=None,bank_seconds=None,bank_bytes=None,bank_cache_hits=None,
            dino_bank_encode_s=None,diag_s=totals['diagnostic'] if m=='Fourier' else None,
            dino_query_encode_s=totals['dino'] if m=='DINO' else None,
            shared_s=totals['shared'] if m=='all' else None,worker_seconds=totals.get(m)))


def reconcile(cfg, base, files, resources_out, routes, thresholds_out):
    count = Counter()
    for ds in DATASETS:
        groups = cohort(ds)
        assert roles(ds,groups)==cfg['datasets'][ds]['roles']
        cal = accepted(base,ds,'cal')
        cuts = read(cal/'thresholds.json')
        for c,arms in cuts.items():
            thresholds_out.extend(dict(dataset=ds,category=c,method=m,**x) for m,x in arms.items())
        assert read(cal/'accepted.json')['time'] < read(base/ds/'test/dispatch.json')['start']
        for s in groups['bank']:
            files['samples'].write(encode(metadata(cfg,ds,'bank',s))+'\n')
        banks = {}
        for phase in ('cal','test'):
            folder = accepted(base,ds,phase)
            current = {}
            for worker in dispatch_info(folder)[1]:
                for k,b in worker['banks'].items():
                    fingerprints=(b['qwen_sha256'],b['dino']['sha256'])
                    assert current.setdefault(k,fingerprints)==fingerprints, (ds,phase,k)
            if phase=='cal':
                banks=current
            assert banks==current
            values = defaultdict(lambda:defaultdict(list))
            totals = Counter()
            for s,data in paired(cfg,folder,ds,phase,groups[phase]):
                meta = metadata(cfg,ds,phase,s)
                files['samples'].write(encode(meta)+'\n')
                c=s['category']
                assert banks[c]==(data['P61']['bank_sha256'],data['DINO']['bank_sha256'])
                assert data['AP']['bank_sha256']==banks[c][0]
                check_selection(data)
                f=data['Fourier']
                check_fourier(f,cfg)
                totals.update(shared=data['Vanilla']['shared_seconds'],dino=data['DINO']['dino_seconds'],
                              diagnostic=f['diagnostic_seconds'])
                r=data['P61']['route']
                routes[(ds,phase,c,r['branch'],r['action'])]+=1
                for m in METHODS:
                    v=data[m]
                    assert v['answer_ids']==[9454,2753] and v['text_tokens']==37
                    t=cuts[c][m]['value']
                    is_alarm=v['score']>t
                    values[c][m].append(v['score'])
                    totals[m]+=v['seconds']
                    covered = None
                    if m in METHODS[2:] and meta['gt_count']:
                        covered=len(set(v['selected']).intersection(meta['gt_indices']))
                    decision=dict(run_id=cfg['run_id'],dataset=ds,split=phase,id=s['id'],method=m,
                                  score=v['score'],threshold=t,alarm=is_alarm,tokens=v['tokens'],
                                  yes=v['yes'],no=v['no'],failure=v['failure'],prompt_hash=v['prompt_hash'])
                    files['decisions'].write(encode(decision)+'\n')
                    joined={**meta, **decision, 'covered':covered, 'energy':v.get('energy'),
                            'energy_ac':v.get('energy_ac'),'rms':v.get('rms'),
                            'full':None if covered is None else covered==meta['gt_count'],
                            'omitted':None if covered is None else covered==0,
                            'fraction_covered':None if covered is None else covered/meta['gt_count']}
                    for k in ('gt_indices','image_path','mask_path','transform','sha256','mask_sha','pixel_sha'):
                        joined.pop(k)
                    files['joined'].write(encode(joined)+'\n')
                    count[phase]+=1
            if phase=='cal':
                assert thresholds(values)==cuts
            resources(folder,ds,phase,groups[phase],totals,resources_out)
            print('reconciled',ds,phase,len(groups[phase]),flush=True)
        for s,data in paired(cfg,accepted(base,ds,'smoke'),ds,'smoke',groups['cal'][:2]):
            v=data['Fourier']
            t=cuts[s['category']]['Fourier']['value']
            assert (v['score']>t)==(v['diagnostics_off']['score']>t)
    assert count=={'cal':59040,'test':23322}


def score(cfg):
    from contextlib import ExitStack
    base=Path(cfg['root'])
    RESULTS.mkdir(exist_ok=True)
    resources_out, cuts, routes = [], [], Counter()
    with ExitStack() as stack:
        files={k:stack.enter_context((base/f'{k}.jsonl.partial').open('x'))
               for k in ('samples','decisions','joined')}
        reconcile(cfg,base,files,resources_out,routes,cuts)
    for k in files:
        target=base/f'{k}.jsonl'
        assert not target.exists()
        os.rename(base/f'{k}.jsonl.partial',target)
    table('resource_usage.csv',resources_out)
    table('calibration.csv',cuts)
    table('branches.csv',[dict(dataset=d,split=s,category=c,branch=b,action=a,n=n)
                          for (d,s,c,b,a),n in sorted(routes.items())])
    subprocess.run([cfg['analysis'],'-B','analysis.py','--input',base/'joined.jsonl',
                    '--out-dir',RESULTS],check=True)
