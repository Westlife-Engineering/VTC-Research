"""Read back immutable visual tensors, endpoints, batches and branch-specific training exposure."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import engine as e
from engine import check, read, lines, digest
from full import branch
from lt.host import Host
from lt.learn import model_hash
from verify import distribution, verify_cache
from extensions import OLD_HASH


def cached_features(root):
    check(read(root/'dispatch.json')['passed'] and read(root/'cpu-verified.json')==verify_cache(root),
          'unaccepted feature run')
    host=SimpleNamespace(cache_dir=e.ROOT/'cache/vision-448', device='cpu', side=448, taps=(16,), hits=0)
    hist=sha256()
    shapes=Counter()
    for shard in sorted(root.glob('worker-*')):
        for row in lines(shard/'cache.jsonl'):
            f=Host.features(host,None,row['view_id'],row['sha256'],must_hit=True)
            check(tuple(f['hw'])==(16,16) and f['h16'].shape==(256,4,1280) and f['z'].shape==(256,3584),
                  'cache shape')
            for key in ('h16','z'):
                check(f[key].dtype==torch.bfloat16 and e.tensor_hash(f[key])==row[key], 'tensor mismatch')
                shapes[key]+=f[key].numel()*f[key].element_size()
                hist.update(bytes.fromhex(row[key]))
    return dict(cache=str(root),verified=host.hits,bytes=dict(shapes),sha256=hist.hexdigest())


def inspect_fit(rows, path, spec):
    fit=read(path/'fit.json')
    n=384 if spec['type'] in ('t1','t4') else 96
    size=n*8
    sequence=read(path/'stream.json')
    history=list(lines(path/'steps.jsonl'))
    check([s['step'] for s in history]==list(range(1,n+1)) and len(sequence)==size and
          fit['steps']==n and digest(path/'stream.json')==fit['train_stream'],'training length')
    check(all(s['grad']>0 and (s['head_grad'] is None or s['head_grad']>0) for s in history),'gradient')
    check(all(fit[k]==spec[k] for k in ('mode','k','position','which')) and
          fit['only_head']==(spec['type']=='t2'),'branch mismatch')
    check(('cue_supervision' in spec)==('cue_supervision' in fit),'unrecorded cue supervision')
    agg=sha256()
    prefix=sha256()
    k=spec['k']
    aux={}
    if 'cue_supervision' in spec:
        from cue_supervision import inspect
        aux['cue_supervision']=inspect(spec,fit,path)
    if 'loc_menu' in spec:
        import locmenus
        rows, menu = locmenus.transform(rows[:size],spec['loc_menu'])
        check(size==768 and menu==read(path/'loc_menu.json') and menu['menu_changes']==size
              and menu['letter_changes']==(0 if spec['loc_menu']=='fixed_letter' else size),'loc menu replay')
        aux['loc_menu']={k:menu[k] for k in ('mode','mapping_sha256','menu_changes','letter_changes')}
    for i,(row,item,x) in enumerate(zip(rows[:size],sequence,lines(path/'inputs.jsonl'),strict=True)):
        ids=[row['refs'][ord(c)-65][1] for c in spec['which']]
        check(item==dict(group=row['group_id'],router=ids,llm=row['support_view_ids'],
              qids=[row['questions'][f]['question_id'] for f in e.SINGLES]),'training stream')
        check(x['i']==i and x['step']==1+i//8 and len(x['ce'])==len(x['lengths'])==3 and
              len(x['idx'])==k and sorted(set(x['idx']))==x['idx'] and 0<=x['idx'][0]<=x['idx'][-1]<256,
              'training layout')
        if 'loc_menu' in spec:
            expected=[[e.sha(q['prompt']),q['answer']] for q in (row['questions'][f] for f in e.SINGLES)]
            check(x['prompts']==expected,'actual training prompt or target drift')
        agg.update(bytes(x['idx']))
        agg.update(bytes.fromhex(x['raw']))
        if i==767:
            prefix=agg.copy()
    init=branch(spec,'cpu')
    if fit['only_head']:
        init.adapter.requires_grad_(False)
    check(e.weights(init)==fit['initial'] and e.weights(init.adapter)==fit['adapter_in'] and
          sum(v.numel() for v in init.parameters() if v.requires_grad)==fit['trainable'],'fresh initialization')
    refs=fit['checkpoints']
    check([d['step'] for d in refs]==([0,48,96] if n==96 else [0,96,192,288,384]),'fixed steps')
    for rec in refs:
        check(Path(rec['path']).parent==path and digest(rec['path'])==rec['sha256'],'checkpoint reference')
    final=refs[-1]
    e.load(init,final)
    check(model_hash(init.adapter)==fit['adapter_out'] and
          (fit['adapter_in']==fit['adapter_out'])==fit['only_head'],'frozen adapter')
    if 'type_loss' in spec:
        import type_study
        aux['type_loss']=type_study.inspect(rows,path,spec,fit)
    return dict(branch=spec['name'],kind=spec['type'],seed=spec['seed'],k=k,mode=spec['mode'],**aux,
                head=spec.get('head'),inputs=spec.get('input_mode'),position=fit['position'],
                trainable=fit['trainable'],objects=size,steps=n,wall_s=fit['wall_s'],
                per_step_s=distribution([s['seconds'] for s in history]),mem=fit['mem'],
                components_s={name:sum(s['components'][name] for s in history) for name in history[0]['components']},
                first16_ce=float(np.mean([s['mean_ce'] for s in history[:16]])),
                last16_ce=float(np.mean([s['mean_ce'] for s in history[-16:]])),
                mean_ce=fit['mean_ce'],history_sha=digest(path/'steps.jsonl'),stream_sha=fit['train_stream'],
                layout_sha=agg.hexdigest(),prefix_sha=prefix.hexdigest(),
                adapter_in=fit['adapter_in'],adapter_out=fit['adapter_out'],weights=final['weights'],
                ckpt_sha=final['sha256'],historical_match=fit['adapter_out']==OLD_HASH if spec['name']=='t1-s42' else None)


def audit(roots):
    rows=e.panel(e.TRAIN)
    results={}
    prefixes={}
    for root in roots:
        for path in sorted(root.glob('worker-*')):
            cfg=read(path/'resolved.json')
            if cfg['job'].get('action')!='train':
                continue
            check(read(path/'dispatch.json')['accepted'] and read(path/'done.json')['cache_writes']==0,
                  'unaccepted or uncached worker')
            for spec in cfg['job']['runs']:
                name=spec['name']
                check(name not in results,'duplicate training branch')
                entry=inspect_fit(rows,path/name,spec)
                key=(spec['k'],spec['mode'],spec['which'],spec.get('router_head',{}).get('sha256'))
                if 'route_options' in spec:
                    key=(*key,json.dumps(spec['route_options'],sort_keys=True))
                check(prefixes.setdefault(key,entry['prefix_sha'])==entry['prefix_sha'],'layout drift between fits')
                results[name]=dict(entry,worker=str(path),gpu=cfg['gpu'])
                print(name,round(entry['wall_s'],2),entry['historical_match'],flush=True)
    check(results,'empty data')
    return dict(fits=results,n=len(results),sources=list(map(str,roots)),audit=digest(__file__))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('attempts',type=Path,nargs='+')
    parser.add_argument('--features',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    summary=([cached_features(p) for p in args.attempts] if args.features else audit(args.attempts))
    e.write(args.out,summary)
    if args.features:
        print(summary)
