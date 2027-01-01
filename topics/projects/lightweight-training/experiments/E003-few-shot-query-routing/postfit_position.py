"""Separate a deployed position intervention from the effect retained in its trained adapter."""
import argparse
from pathlib import Path

import numpy as np

from engine import check,digest,write
import position_audit as pa
import quality as q
import robustness as rb


STYLES=('shift','scale','p2','p3','p4')


def triplets():
    for k in (16,64):
        for mode in ('wide','r2'):
            stem=f'k{k}.t3_{mode}_'
            for style in STYLES:
                yield stem+'p0',stem+style+'_off',stem+style


def arms(specs):
    result=[]
    for _,off,on in triplets():
        item=specs[on]
        style=on.split('_')[-1]
        fixed=style in ('scale','shift')
        check(item['name']==on and item['which']=='AB' and item['model']['seed']==42 and
              item['model']['weights']['step']==96 and item.get('position')==(style if fixed else 'p0')
              and item['model'].get('head')==(None if fixed else style) and
              item['mode'] in ('wide','r2') and not item.get('controls'),'unexpected parent')
        stripped=dict(item,name=off,position='p0')
        if not fixed:
            stripped.update(controls=dict(output_mode='zero'))
        result.append(stripped)
    return result


def decompose(x,y,z):
    """Counts in all eight possible outcomes. Examples remain paired through the path."""
    states=np.asarray([x,y,z])
    check(states.ndim==2 and np.isin(states,[0,1]).all(),'binary paired outcomes')
    codes=np.array([4,2,1])@states.astype(int)
    hist=np.bincount(codes,minlength=8)
    return dict(n=len(x),**{f'state_{i:03b}':int(value) for i,value in enumerate(hist)},
                off_minus_base=int(hist[2]+hist[3]-hist[4]-hist[5]),
                on_minus_off=int(hist[1]+hist[5]-hist[2]-hist[6]),
                on_minus_base=int(hist[1]+hist[3]-hist[4]-hist[6]),
                reversals=int(hist[2]+hist[5]))


def verify(panel):
    check((panel.split,panel.seed,panel.reorder,panel.batch)==('dev1',42,False,3),'condition')
    check(all(item==panel.specs[item['name']] for item in arms(panel.specs)),'off spec mismatch')
    measures=[]
    trajectories=[]
    strata=np.array([row['visibility'] for row in panel.rows])
    cuts=panel.result(draws=0)['thresholds']
    outcomes={n:rb._outcomes(panel,n,cuts[n]).metrics for n in panel.pred}
    for base,off,on in triplets():
        check(panel.specs[base]['model']['weights']['step']==96 and
              panel.specs[base]['model']['seed']==42 and panel.specs[base]['position']=='p0'
              and panel.specs[base]['mode']==panel.specs[off]['mode'],'wrong P0')
        measures.append(pa.audit(panel,off,on,True))
        for g,b in panel.layout[base].items():
            u=panel.layout[off][g]
            check(all(b[f]==u[f] for f in ('raw','idx','score_sha','a_sha256','router_support_ids',
                  'llm_support_ids','grid_coords')) and u['adapted']==u['final'],'restored P0 layout')
            if panel.specs[on]['model'].get('head')=='p4':
                check(np.count_nonzero(u['offsets'])==0,'residual rotation')
        pa.sensitivity(panel.pred[base],panel.pred[off])
        for metric in ('visible_joint','normal_fpr','invisible_fpr','visible_type','visible_loc','visible_recall'):
            mask=strata==rb.fs._METRICS[metric]
            values=decompose(*(outcomes[n][metric][mask] for n in (base,off,on)))
            check(values['on_minus_base']==values['off_minus_base']+values['on_minus_off'],'path identity')
            trajectories.append(dict(base=base,off=off,other=on,metric=metric,**values))
    return measures,trajectories


def run(roots,out,report):
    panel=q.collect(roots,{n for group in triplets() for n in group})
    measures,paths=verify(panel)
    out.mkdir(exist_ok=False,parents=True)
    q.csv_table(out/'position.csv',measures)
    q.csv_table(out/'trajectory.csv',paths)
    pairs=[pair for a,b,c in triplets() for pair in ((a,b),(b,c),(a,c))]
    q.report(panel,report,pairs=pairs)
    write(out/'receipt.json',dict(sources=panel.sources,split=panel.split,seed=panel.seed,reorder=panel.reorder,
          batch=panel.batch,bit_order=['p0','fitted_off','fitted_on'],
          code={Path(f).name:digest(f) for f in (__file__,pa.__file__,q.__file__,rb.__file__,rb.fs.__file__)},
          report=digest(report/'receipt.json'),outputs={p.name:digest(p) for p in out.glob('*.csv')}))
    print(len(panel.pred),'arms',len(paths),'paths checked')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('report',type=Path)
    cli.add_argument('roots',type=Path,nargs='+')
    args=cli.parse_args()
    run(args.roots,args.out,args.report)
