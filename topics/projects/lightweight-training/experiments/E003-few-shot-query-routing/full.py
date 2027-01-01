"""Formal checks, frozen feature construction and independent training branches."""
from contextlib import nullcontext
from pathlib import Path

import torch

import engine as e
from engine import check, event, log, write, sync


def inventory(splits):
    targets = {}
    for split in splits:
        for seed in ((42,) if split==e.TRAIN else (42,2027)):
            for row in e.panel(split, seed, four=split!=e.TRAIN):
                for uri,vid,h in [(row['image'],row['view_id'],row['image_sha256']), *row['refs']]:
                    check(targets.setdefault(vid,(uri,h))==(uri,h),'view collision')
    return [(uri,vid,h) for vid,(uri,h) in sorted(targets.items())]


@torch.no_grad()
def cache(host,job,out):
    all_files = inventory(job['splits'])
    rank,n = job['rank'],job['workers']
    items = all_files[rank::n]
    check(0 <= rank < n and len(items)>0, 'shard')
    write(out/'ids.json', [v for _,v,_ in items])
    t0 = sync()
    torch.cuda.reset_peak_memory_stats()
    seen = 0
    with (out/'cache.jsonl').open('x') as f:
        for uri,vid,h in items:
            start = sync()
            hits = host.hits
            feat = host.features(uri,vid,h)
            end = sync()
            check(feat['h16'].shape==(256,4,1280) and feat['z'].shape==(256,3584), 'cache shape')
            log(f,view_id=vid,sha256=h,h16=e.tensor_hash(feat['h16']),z=e.tensor_hash(feat['z']),
                hit=host.hits>hits,seconds=end-start)
            seen += 1
            if seen%100 == 0:
                f.flush()
                event('cache', count=seen, n=len(items), elapsed=sync()-t0)
    return dict(count=seen,total=len(all_files),rank=rank,n=n,wall_cache=sync()-t0,memory=e.memory())


def parent(spec):
    """Only the matched specialist continuation may use a T4 parent. Always require the fixed last step."""
    path = Path(spec['parent'])
    seed=spec.get('seed')
    if spec.get('type')=='t4c':
        k,mode,which=spec['k'],spec['mode'],spec['which']
        check(k in (16,64) and (mode,which) in (('wide','A'),('wide','AB'),('r2','AB'))
              and spec.get('position')=='p0' and not spec.get('head'), 'specialist path')
        parent_type='t4'
        expected=f't4-k{k}-{mode}_{which.lower()}-s{seed}'
    else:
        k,mode,which=256,'full',''
        parent_type='t1'
        expected=f't1-s{seed}'
    check(path.name==expected and spec.get('type') in ('t2','t3','t4c'), 'unexpected parent')
    result = e.read(path/'fit.json')
    job=e.read(path.parent/'resolved.json')['job']
    original,=[s for s in job['runs'] if s['name']==expected]
    check(job['action']=='train' and original['type']==parent_type and original['seed']==seed and
          e.read(path.parent/'done.json') and e.read(path.parent/'dispatch.json')['accepted'] and
          e.read(path.parent.parent/'dispatch.json')['passed'] and result['steps']==384 and
          result['mode']==mode and result['k']==k and result['which']==which and result['position']=='p0'
          and result['trainable']==3674112 and result['checkpoints'][-1]['step']==384, 'formal parent')
    check(result['checkpoints'][-1]['sha256']==spec['parent_sha256'], 'parent hash')
    return result['checkpoints'][-1]


def branch(spec, device):
    net = e.Branch(spec['seed'],head=spec.get('head'),input_mode=spec.get('input_mode'))
    if spec.get('parent'):
        e.load(net,parent(spec),adapter_only=True)
    if spec['type']=='t2':
        check(spec.get('head') and spec.get('parent'),'T2 settings')
    check((spec['type'] in ('t1','t4')) == ('parent' not in spec), 'training type')
    return net.to(device)


def train(host, job, out):
    runs = job['runs']
    full_rows = e.panel(e.TRAIN)
    high = max(3072 if s['type'] in ('t1','t4') else 768 for s in runs)
    rows = full_rows[:high]
    n = max([1]+[ord(c)-64 for s in runs for c in s.get('which','AB')])
    bank = e.Bank(host,rows,n,only_a=all(s['mode']=='full' for s in runs))
    write(out/'bank.json',dict(**bank.summary,references=bank.log))
    summaries = {}
    for s in runs:
        # Each branch begins at its own pinned initialization, with a fresh optimizer.
        net = branch(s,host.device)
        target = 3072 if s['type'] in ('t1','t4') else 768
        check(s['k'] in (16,64,256) and s['seed'] in (42,43,44), 'budget/seed')
        if s['type']=='t1':
            check(s['mode']=='full' and s['k']==256 and not s.get('head'),'T1 formula')
        rhead = None
        if s.get('router_head'):
            check(s['mode']=='r3_'+s['router_head']['mode'] and s['router_head']['step']==192,
                  'mismatched R3 training control')
            import r3_train
            rhead = r3_train.load_head(s['router_head'],host.device)
        aux = None
        if 'type_loss' in s:
            import type_losses
            check(s['type']=='t3' and s['mode'] in ('wide','r2') and s['which']=='AB'
                  and s['type_loss'] in type_losses.MODES and s['k'] in (16,64)
                  and not s.get('head') and s['position']=='p0','type study config')
            aux = type_losses.TypeLoss(s['type_loss'],full_rows,s['seed'],host.device)
        train_rows, menu = rows[:target], None
        if 'loc_menu' in s:
            import locmenus
            check(s['type']=='t3' and target==768 and s['k']==16 and s['mode']=='wide'
                  and s['which']=='AB' and not s.get('head') and s['position']=='p0'
                  and rhead is None and aux is None and s['loc_menu'] in ('fixed_letter','cross_letter'),
                  'location training control')
            train_rows, menu = locmenus.transform(train_rows,s['loc_menu'])
        path = out/s['name']
        ctx = e.pos.differentiable_rope(host.lm) if net.kind=='p4' else nullcontext()
        with ctx:
            summary = e.fit(host,train_rows,bank,path,net,mode=s['mode'],which=s.get('which','AB'),
                            k=s['k'],position=s.get('position','p0'),only_head=s['type']=='t2',
                            must_hit=True,head=rhead,type_loss=aux,audit_prompts=menu is not None,
                            cue_supervision=s.get('cue_supervision'))
        if menu is not None:
            write(path/'loc_menu.json',menu)
        check(summary['steps']==target//8,'wrong updates')
        summaries[s['name']] = summary
        del net, rhead, aux
    return dict(fits=summaries, bank=bank.summary)


def main(host, job, out):
    if job['action']=='p4_check':
        import p4_check
        e.panel('train64')
        result = p4_check.run(host, e.data.load_rows(e.MAN/'train64.jsonl')[:2], out/'p4_check')
        return dict(p4=result['success'],cases=len(result['cases']),mem=e.memory())
    if job['action']=='cache':
        return cache(host,job,out)
    if job['action']=='train':
        return train(host,job,out)
    if job['action'] in ('r3','r4'):
        import r3_train
        family=job['action']
        rows = e.panel(e.TRAIN)
        bank = e.Bank(host,rows,2)
        (out/family).mkdir()
        r = r3_train.train(host,rows,bank,out/family,family=family)
        return {family:bool(r),'memory':e.memory(),'bank':bank.summary}
    raise ValueError(job['action'])


if __name__ == '__main__':
    e.run(main)
