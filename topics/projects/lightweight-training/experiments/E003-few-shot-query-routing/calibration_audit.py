"""R5 CPU replay, keeping the GPU ranking authoritative for all quality claims."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import direction_signal as ds
import engine as e
import matrix
import normal_calibration as cal
import quality
import r3_audit
import routing
from run_record import store


MODES={'r5_replay':'wide','r5':'r5','r5_rank':'r5_rank','r5_shuffle':'r5_shuffle'}
BASE='k16.t3_wide_p0'


def arms(fits):
    model=matrix.fitted(fits,'t3-k16-wide_p0-s42')
    return [matrix.arm(16,name,model,mode,'AB',position='p0') for name,mode in MODES.items()]


def validate(panel):
    e.check((panel.split,panel.seed,panel.batch,panel.reorder)==('dev1',42,3,False),'wrong condition')
    wide,real,rank,shuffle=names=['k16.'+s for s in MODES]
    e.check(all(panel.specs[n]['model']==panel.specs[BASE]['model'] and
                panel.specs[n]['k']==16 and panel.specs[n]['which']=='AB'
                and panel.specs[n].get('position','p0')=='p0'
                and panel.specs[n]['mode']==mode
                for n,mode in zip(names,MODES.values(),strict=True)),'R5 conditions')
    replay=quality.stability(panel,BASE,wide)
    e.check(all(v==0 for k,v in replay.items() if k not in ('n','layouts')),'Wide anchor drift')
    scores=ds.gpu_maps(panel,set(names))
    return replay,scores


def verify_scores(wide,penalty,real,rank,shuffle,ids,indices):
    for scores,idx in zip((wide,real,rank,shuffle),indices,strict=True):
        e.check(scores.shape==(256,) and torch.isfinite(scores).all() and
                routing.select(scores,16).tolist()==idx,'selection drift')
    e.check(torch.equal(wide-penalty,real),'incorrect calibrated score')
    replay=cal.controls(wide,penalty,ids,16)
    e.check(torch.equal(replay.rank,rank) and torch.equal(replay.shuffle,shuffle),'stratified control drift')
    ranks=wide.argsort(descending=True,stable=True).argsort()
    bands=[torch.bincount(ranks[idx]//16,minlength=16) for idx in indices[1:]]
    e.check(all(torch.equal(x,bands[0]) for x in bands[1:]),'rank quota mismatch')
    return ranks


@torch.no_grad()
def audit(roots,out,report):
    names=['k16.'+s for s in MODES]
    wide,real,rank,shuffle=names
    panel=quality.collect(roots,[BASE,*names])
    replay,maps=validate(panel)
    sw=defaultdict(list)
    cache_source={}
    cache=r3_audit.SealedCache(cache_source)
    refs={}
    for row in panel.rows:
        r3_audit.check_quota()
        g=row['group_id']
        item=panel.layout[real][g]
        idx=[panel.layout[n][g]['idx'] for n in names]
        ids=item['router_support_ids']
        d,r,t,h=[torch.from_numpy(maps[n,g]) for n in names]
        p=torch.tensor(item['normal_penalty'],dtype=torch.float32)
        e.check(e.tensor_hash(p)==item['normal_penalty_sha'],'penalty digest')
        ranks=verify_scores(d,p,r,t,h,ids,idx)
        for _,vid,sha in row['refs'][:2]:
            if (vid,sha) not in refs:
                refs[vid,sha]=routing.prepare(cache.fetch(vid,sha),relations=False)
        q=routing.prepare(cache.fetch(row['view_id'],row['image_sha256']),relations=False)
        data=cal.details(q,[refs[vid,sha] for _,vid,sha in row['refs'][:2]])
        r5=set(idx[1])
        rec=dict(wide_swaps=len(set(idx[0])-r5),rank_swaps=len(set(idx[2])-r5),
                 shuffle_swaps=len(set(idx[3])-r5),from_below_64=int((ranks[idx[1]]>=64).sum()),
                 cpu_swaps=len(set(routing.select(data.corrected,16).tolist())-r5),
                 cpu_score_max_abs=float((data.corrected-r).abs().max()),
                 cpu_wide_max_abs=float((data.wide-d).abs().max()),
                 cpu_penalty_max_abs=float((data.penalty-p).abs().max()),
                 wide_h=float(p[idx[0]].mean()),calibrated_h=float(p[idx[1]].mean()))
        for key in ('all',row['visibility']):
            sw[key].append(rec)
    out.mkdir(parents=True,exist_ok=False)
    table=[]
    for scope,items in sw.items():
        table.append(dict(stratum=scope,objects=len(items),**{k:float(
            (np.max if k.endswith('_abs') else np.mean if k.endswith('_h') else np.sum)([x[k] for x in items]))
            for k in items[0]}))
    quality.csv_table(out/'calibration.csv',table)
    store(out/'receipt.json',dict(split=panel.split,batch=panel.batch,seed=panel.seed,sources=panel.sources,cache=cache_source,anchor=replay,
        code={Path(m.__file__).name:e.digest(m.__file__) for m in (cal,routing,quality,r3_audit,ds)},
        audit_code=e.digest(__file__),outputs={'calibration.csv':e.digest(out/'calibration.csv')}))
    pairs=[(BASE,real),(BASE,rank),(BASE,shuffle),(rank,real),(shuffle,real)]
    quality.report(panel,report,pairs=pairs,controls=[(BASE,wide)],coverage=pairs)
    print(replay,table[0])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('report',type=Path)
    cli.add_argument('roots',nargs='+',type=Path)
    args=cli.parse_args()
    audit(args.roots,args.out,args.report)
