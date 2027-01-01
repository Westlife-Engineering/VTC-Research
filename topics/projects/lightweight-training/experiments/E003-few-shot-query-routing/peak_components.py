"""Split a fitted P5 intervention into a shared vector and four zero-mean offsets."""
import argparse
from pathlib import Path

import torch

import engine as e
import peak_direction
import quality
import position_audit
from run_record import store


COMPONENTS=('common','centered','centered_opposite')


def arms(fits):
    return [dict(arm,name=arm['name']+'_'+rule,controls=dict(output_mode=rule))
            for arm in peak_direction.arms(fits,controls=False) if arm['name'].endswith('_peak')
            for rule in COMPONENTS]


def geometry(vectors):
    e.check(vectors.ndim==2 and len(vectors)==4 and vectors.isfinite().all(),'four direction vectors')
    rows=vectors.float()*(.1*torch.rsqrt(vectors.float().square().mean(1,keepdim=True)+.003**2))
    mean=rows.mean(0,keepdim=True)
    residual=rows-mean
    energy=rows.square().mean()
    e.check(energy>0 and torch.allclose(energy,mean.square().mean()+residual.square().mean()),
            'zero head or energy mismatch')
    def rms(x):
        return x.square().mean(-1).sqrt().tolist()
    return dict(original=rms(rows),common=rms(mean)*4,centered=rms(residual),
                fraction=float(mean.square().mean()/energy))


def check_group(panel,name):
    source=panel.specs[name]
    model=source['model']
    e.check(model['seed']==42 and model['head']=='p5' and model['input_mode']=='peak' and
            source['which']=='AB' and source['mode'] in ('wide','r2') and
            not source.get('controls') and model['weights']['step']==96,'unexpected peak configuration')
    net=e.Branch(head='p5',input_mode='peak')
    e.load(net,model['weights'])
    norms=geometry(net.head.vectors.detach())
    summary=[]
    for rule in ('original','zero',*COMPONENTS):
        arm=name if rule=='original' else name+'_'+rule
        if rule!='original':
            e.check(panel.specs[arm]==dict(source,name=arm,controls=dict(output_mode=rule)),
                    'unmatched decomposition endpoint')
        ratios=[0.]*4 if rule=='zero' else norms['centered' if rule=='centered_opposite' else rule]
        observed=panel.layout[arm]
        for g,item in observed.items():
            anchor=panel.layout[name][g]
            e.check(all(anchor[k]==item[k] for k in ('hint_direction','idx','raw','adapted','score_sha',
                    'grid_coords','a_sha256','router_support_ids')) and
                    abs(item['hint_rel']-ratios[item['hint_direction']])<1e-6,'vector magnitude or layout drift')
        summary.append(dict(arm=arm,rule=rule,common_energy_fraction=norms['fraction'],
            **{f'relative_rms_{i}':x for i,x in enumerate(ratios)},
            realized=sum(d['hint_rel'] for d in observed.values())/len(observed)))
    return summary


def run(roots,out,report):
    peaks=[f'k{k}.{stage}_{mode}_p5_peak' for k in (16,64)
           for stage,mode in [('t2','wide'),('t2','r2'),('t3','wide')]]
    names=[tag+ext for tag in peaks for ext in ('','_zero',*('_'+rule for rule in COMPONENTS))]
    panel=quality.collect(roots,names)
    e.check((panel.split,panel.seed,panel.reorder,panel.batch)==('dev1',42,False,3),'condition')
    pairs,groups,summary,audits=[],{},{},[]
    for name in peaks:
        summary[name]=check_group(panel,name)
        a,b,c,d=name+'_zero',name+'_centered',name+'_common',name
        groups[name+'_decomposition']=[a,b,c,d]
        pairs.extend([(a,b),(a,c),(a,d),(b,d),(c,d),(b+'_opposite',b)])
        for arm in (b,c,d,b+'_opposite'):
            audits.append(position_audit.audit(panel,a,arm,True))
    quality.report(panel,report,pairs=pairs,groups=groups)
    out.mkdir(exist_ok=False,parents=True)
    quality.csv_table(out/'components.csv',[r for data in summary.values() for r in data])
    quality.csv_table(out/'position.csv',audits)
    store(out/'receipt.json',dict(split=panel.split,seed=panel.seed,batch=panel.batch,reorder=panel.reorder,
        sources=panel.sources,report=e.digest(report/'receipt.json'),
        analysis={Path(f).name:e.digest(f) for f in (__file__,e.pos.__file__,quality.__file__,position_audit.__file__)},
        outputs={f.name:e.digest(f) for f in out.glob('*.csv')}))
    print(len(names),'conditions,',len(groups),'direction interactions verified')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('report',type=Path)
    cli.add_argument('roots',nargs='+',type=Path)
    args=cli.parse_args()
    run(args.roots,args.out,args.report)
