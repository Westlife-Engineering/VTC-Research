"""Reuse only the four learned direction vectors on a separately fitted K16 Adapter."""
import argparse
from pathlib import Path

import engine as e
from gpu_guard import check, gate
import quality as q
import position_audit

RECEIVERS={'t3_wide':'t3_wide_p0','t3_r2':'t3_r2_p0','t4_wide':'t4_wide_ab'}
RULES=('zero','normal','common','centered','centered_opposite')


def endpoint(record):
    path=Path(record['path']).parent
    job=e.read(path.parent/'resolved.json')['job']
    trained,=[s for s in job['runs'] if s['name']==path.name]
    fit=e.read(path/'fit.json')
    check(job['action']=='train' and e.read(path.parent/'dispatch.json')['accepted'] and
          e.read(path.parent.parent/'dispatch.json')['passed'] and fit['checkpoints'][-1]==record
          and record['step']==fit['steps'] and fit['k']==16 and fit['which']=='AB'
          and fit['position']=='p0','unverified K16 endpoint')
    return trained,fit


def attach(net,model):
    """Hash both endpoints and the composed parameter set before evaluation."""
    donor,source=endpoint(model['weights'])
    recipient=model['adapter_from']
    target,fit=endpoint(recipient)
    stage=model['recipient']
    kind,route=stage.split('_')
    check(stage in RECEIVERS and model['seed']==donor['seed']==target['seed']
          and (donor['type'],donor['mode'],donor['head'],donor['input_mode'])==('t2','wide','p5','peak')
          and net.kind=='p5' and model['input_mode']=='peak' and source['steps']==96
          and source['adapter_in']==source['adapter_out'] and not target.get('head')
          and (target['type'],target['mode'])==(kind,route)
          and target['name']==f"{kind}-k16-{route}_{'p0' if kind=='t3' else 'ab'}-s{model['seed']}"
          and fit['steps']==(96 if kind=='t3' else 384),'unexpected transplant endpoints')
    if kind=='t3':
        check(donor['parent_sha256']==target['parent_sha256'],'different T1')
    check(e.weights(net)==model['weights']['weights'],'incorrect source')
    h=e.weights(net.head)
    e.load(net,recipient,adapter_only=True)
    combined=e.weights(net)
    check(e.weights(net.head)==h and e.weights(net.adapter)==fit['adapter_out']
          and combined!=model['weights']['weights'],'transplant drift')
    return combined


def name(stage,rule):
    return 'k16.transfer_'+stage+'_'+rule


def arms(specs,stages=tuple(RECEIVERS),*,replay=True):
    donor=specs['k16.t2_wide_p5_peak']['model']
    output=[]
    for stage in stages:
        base=specs['k16.'+RECEIVERS[stage]]
        check(base['mode']==stage.split('_')[1] and base['which']=='AB' and base['k']==16
              and base['model']['seed']==donor['seed'],'different route')
        if replay and stage=='t4_wide':
            output.append(dict(base,name=name(stage,'replay')))
        model=dict(donor,adapter_from=base['model']['weights'],recipient=stage)
        net=e.Branch(donor['seed'],head='p5',input_mode='peak')
        e.load(net,model['weights'])
        model['composite']=attach(net,model)
        for rule in RULES:
            output.append(dict(base,name=name(stage,rule),model=model,
                               controls={} if rule=='normal' else dict(output_mode=rule)))
    return output


def probe_arms(specs,stages=('t1','t3','t4'),*,flips_only=True):
    """Enumerate directions without consulting labels, reusing earlier deployments where available."""
    check(stages and set(stages)<={'t1','t3','t4'} and len(set(stages))==len(stages),'probe endpoints')
    donor=specs['k16.t2_wide_p5_peak']
    others=[stage+'_wide' for stage in stages if stage!='t1']
    sources={'t1':donor}
    if others:
        for item in arms(specs,others,replay=False):
            if not item['controls']:
                sources[item['model']['recipient'][:2]]=item
    out=[]
    for stage in stages:
        base=sources[stage]
        prefix=donor['name'] if stage=='t1' else name(stage+'_wide','normal').removesuffix('_normal')
        rules=('centered_lr','centered_ud')
        if not flips_only:
            rules=('zero','centered','centered_opposite')+rules
        out.extend(dict(base,name=prefix+'_'+r,controls=dict(output_mode=r)) for r in rules)
    return out


def direction_checks(panel):
    """Check the K16 R2 deployment family's own recipient, including the null writing path."""
    base='k16.t3_r2_p0'
    names=[name('t3_r2',r) for r in ('zero','centered','centered_opposite')]
    check(set([base,*names])<=set(panel.pred),'incomplete R2 direction experiment')
    model=panel.specs[names[0]]['model']
    check(model['recipient']=='t3_r2' and model['adapter_from']==panel.specs[base]['model']['weights']
          and model['seed']==panel.specs[base]['model']['seed'],'wrong R2 endpoint')
    rows=[]
    for rule,arm in zip(('zero','centered','centered_opposite'),names,strict=True):
        check(panel.specs[arm]==dict(panel.specs[base],name=arm,model=model,controls=dict(output_mode=rule)),
              'R2 intervention differs from the frozen branch')
        rows.append(position_audit.audit(panel,base,arm,True))
    for gid,row in panel.layout[names[1]].items():
        control=panel.layout[names[2]][gid]
        check(row['hint_direction']==control['hint_direction'] and row['hint_rel']>0 and
              abs(row['hint_rel']-control['hint_rel'])<=1e-6,'opposite changes peak or hint strength')
    return rows


def direction_contrasts(available):
    base='k16.t3_r2_p0'
    zero,center,opposite=[name('t3_r2',r) for r in ('zero','centered','centered_opposite')]
    pairs=[(base,zero),(base,center),(base,opposite),(zero,center),(opposite,center)]
    extra=['k16.t2_r2_p5_peak_centered','k16.t3_r2_p5_peak']
    pairs.extend((source,center) for source in extra)
    chosen=set(available)
    return dict(pairs=[p for p in pairs if set(p)<=chosen],groups={},controls=[],coverage=[])


def contrasts(available):
    pairs,groups=[],{}
    for stage,anchor in RECEIVERS.items():
        base='k16.'+anchor
        zero,full,common,centered,opposite=[name(stage,r) for r in RULES]
        if not {base,zero,full,common,centered,opposite}<=set(available):
            continue
        pairs.extend((base,alt) for alt in (zero,full,common,centered,opposite))
        pairs.extend(((zero,full),(zero,centered),(zero,common),(centered,full),
                      (common,full),(opposite,centered)))
        groups['k16.transfer_'+stage]=[zero,centered,common,full]
        replay=name(stage,'replay')
        if replay in available:
            pairs.append((base,replay))
        joint=f'k16.{stage}_p5_peak'
        if joint in available:
            pairs.append((joint,full))
            pairs.append((joint,centered))
    return dict(pairs=pairs,groups=groups,controls=[],coverage=[])


def audit(roots,out,report):
    gate()
    stages=list(RECEIVERS)
    selected={name(s,r) for s in stages for r in RULES}
    selected.update('k16.'+n for n in RECEIVERS.values())
    selected.update([name('t4_wide','replay'),'k16.t3_wide_p5_peak'])
    panel=q.collect(roots,selected)
    check((panel.split,panel.seed,panel.reorder,panel.batch)==('dev1',42,False,3),'expected main dev1')
    rows=[]
    for stage in stages:
        ref='k16.'+RECEIVERS[stage]
        if stage=='t4_wide':
            # This early source predates per-question input hashes outside the visibility task.
            replay=name(stage,'replay')
            st=q.stability(panel,ref,replay)
            check(all(st[k]==0 for k in ('idx_changes','raw_changes','adapted_changes',
                  'logits_sha256_changes')),'earlier T4 replay')
            ref=replay
        for rule in RULES:
            partner=name(stage,rule)
            cfg=panel.specs[partner]['model']
            check(cfg['adapter_from']==panel.specs[ref]['model']['weights'] and cfg['recipient']==stage,
                  'wrong recipient')
            rows.append(position_audit.audit(panel,ref,partner,True))
    check(len(rows)==15,'missing controls')
    q.report(panel,report,**contrasts(panel.pred))
    out.mkdir(exist_ok=False,parents=True)
    q.csv_table(out/'position.csv',rows)
    e.write(out/'receipt.json',dict(split=panel.split,seed=panel.seed,batch=panel.batch,reorder=False,
            sources=panel.sources,report=e.digest(report/'receipt.json'),
            code={p.name:e.digest(p) for p in map(Path,(__file__,position_audit.__file__,q.__file__))},
            outputs={'position.csv':e.digest(out/'position.csv')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('report',type=Path)
    parser.add_argument('attempts',type=Path,nargs='+')
    args=parser.parse_args()
    audit(args.attempts,args.out,args.report)
