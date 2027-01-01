"""Post-hoc dev1 direction information in selected locations and exact router scores."""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import engine as e
import formal_stats as fs
import quality
import utilization
from diagnostics import _QUADRANTS as QUADRANTS
from engine import check, digest


def votes(values, k, idx):
    values = np.asarray(values, dtype=np.float64)
    check(values.shape == (256,) and np.isfinite(values).all() and k in (16, 64), 'invalid scores')
    order = np.argsort(-values, kind='stable')
    top = order[:k]
    check(sorted(top) == list(idx), 'ranking differs from sealed indices')
    quad = (top // 128)*2 + ((top % 16)//8)
    tally = np.bincount(quad, minlength=4)
    excess = np.bincount(quad, weights=values[top]-values[order[k]], minlength=4)
    return {'maximum': (int(quad[0]), bool(values[top[0]] == values[top[1]])),
            'count': (int(tally.argmax()), int((tally == tally.max()).sum()) > 1),
            'excess': (int(excess.argmax()), int((excess == excess.max()).sum()) > 1)}


def gpu_maps(panel, wanted):
    found = {}
    for source in panel.sources:
        if not wanted.intersection(source['arms']):
            continue
        path = Path(source['path'])/'layouts.jsonl.gz'
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                x = json.loads(line)
                a = x['arm']
                if a in wanted:
                    g = x['group_id']
                    item = panel.layout[a][g]
                    scores = torch.tensor(x['scores'], dtype=torch.float32)
                    check((a,g) not in found and e.tensor_hash(scores) == item['score_sha']
                          and x['idx'] == item['idx'], 'score integrity')
                    found[a,g] = scores.numpy()
        check(digest(path) == source['files'][path.name], 'layout source changed')
    check(len(found) == len(wanted)*192, 'router score inventory')
    return found


def summarize(panel, evidence):
    check(panel.split == 'dev1' and panel.seed == 42 and not panel.reorder and panel.batch == 3, 'dev1 conditions')
    rows = panel.rows
    vis = np.array([r['visibility'] == 'visible' for r in rows])
    normal = np.array([r['visibility'] == 'normal' for r in rows])
    gids = np.array([r['group_id'] for r in rows])
    check(vis.sum()==96 and tuple(QUADRANTS)==('upper-left','upper-right','lower-left','lower-right'), 'label convention')
    target = np.array([QUADRANTS.index(r['loc']) for r in rows if r['visibility']=='visible'])
    table, overlap = [], []
    for k in (16,64):
        rescued = {}
        for route in ('wide','r2'):
            base = f'k{k}.{route}_ab'
            out = []
            for r in rows:
                g = r['group_id']
                if r['visibility']=='visible':
                    out.append(votes(evidence[base,g],k,panel.layout[base][g]['idx']))
            for stage, name in [('t1',base),('t3',f'k{k}.t3_{route}_p0'),('t4',f'k{k}.t4_{route}_ab')]:
                if name != base:
                    utilization._check_layouts(panel,utilization.Pair(base,name), {base:k,name:k})
                vals = fs._observations(rows,panel.pred[name],k,normal,gids,None)[0].metrics
                gate = (vals['visible_recall'] & vals['visible_type'])[vis]
                without = vals['visible_loc_without_none'][vis]
                raw = vals['visible_loc'][vis]
                for rule in out[0]:
                    pred = np.array([z[rule][0] for z in out])
                    ok = pred == target
                    rescued[route,stage,rule] = ~without & ok
                    table.append(dict(arm=name, rule=rule, n=len(ok), correct=int(ok.sum()),
                        ties=sum(z[rule][1] for z in out), raw=int(raw.sum()), without_none=int(without.sum()),
                        rescued=int((~without & ok).sum()), lost=int((without & ~ok).sum()),
                        eligible=int(gate.sum()), raw_joint=int((gate & raw).sum()),
                        eligible_rescued=int((gate & ~raw & ok).sum()),eligible_lost=int((gate & raw & ~ok).sum()),
                        eligible_specific_rescued=int((gate & ~without & ok).sum()),
                        eligible_specific_lost=int((gate & without & ~ok).sum())))
        for stage in ('t1','t3','t4'):
            for rule in ('maximum','count','excess'):
                common = rescued['wide',stage,rule] & rescued['r2',stage,rule]
                any_count = rescued['wide',stage,'count'] | rescued['r2',stage,'count']
                overlap.append(dict(k=k,stage=stage,rule=rule,both_specific_rescued=int(common.sum()),
                                    both_not_by_count=int((common & ~any_count).sum())))
    return table,overlap


def main():
    p = argparse.ArgumentParser()
    p.add_argument('receipt',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU only')
    bases = {f'k{k}.{m}_ab' for k in (16,64) for m in ('wide','r2')}
    names = bases | {f'k{k}.{t}' for k in (16,64) for m in ('wide','r2')
                     for t in (f't3_{m}_p0',f't4_{m}_ab')}
    panel,parents=utilization.collect_receipts([args.receipt],names,'dev1')
    table,overlap=summarize(panel,gpu_maps(panel,bases))
    args.out.mkdir()
    quality.csv_table(args.out/'votes.csv',table)
    quality.csv_table(args.out/'overlap.csv',overlap)
    e.write(args.out/'receipt.json',dict(command=['CUDA_VISIBLE_DEVICES=','bash','with-e001.sh','-m','direction_signal',*sys.argv[1:]],
            split='dev1',seed=panel.seed,reorder=panel.reorder,batch=panel.batch,
            sources=panel.sources,parents=parents,code={Path(m.__file__).name:digest(m.__file__) for m in
            (sys.modules[__name__],quality,fs,utilization)},outputs={f.name:digest(f) for f in args.out.glob('*.csv')}))


if __name__ == '__main__':
    main()
