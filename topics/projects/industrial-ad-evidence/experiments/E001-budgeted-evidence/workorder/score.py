"""MG01. Paired measurements. All text outputs were sealed before class or hit evaluation."""
import csv,re
import numpy as np
from common import parent_file,save
from contrast.score import P
from F01.lock import load
from F01.dual import auc
from scorecard import parents,read,table,metric,dump_metrics

def main():
    chain=parents()
    gold=np.array(read(chain[7])['values']).reshape(5,2,2,4)
    notes=read(chain[8],'notes.json')
    answers=read(chain[9],'answers.json')
    assert [r['id'] for r in answers]==[r['id'] for r in notes] and len(notes)==24
    assert all(not r['blocked'] and r['words']<=12 for r in notes)
    with parent_file(chain[6],'cases.csv').open() as f:
        cases={r['id']:r for r in csv.DictReader(f)}
    ids=[r['id'] for r in notes]
    idx=np.array([ids.index(r['other']) for r in notes])
    product=np.array([r['product'] for r in notes])
    y=np.array([('AK','HS').index(cases[k]['code']) for k in ids])
    hit=np.array([int(cases[k][('first','second')[int(cases[k]['b20'])]]) for k in ids],bool)
    assert (y[idx]!=y).all() and (product[idx]==product).all() and (idx[idx]==np.arange(24)).all()
    products=sorted(set(product))
    assert len(products)==3 and all(((product==p)&(y==c)).sum()==4 for p in products for c in (0,1))
    old={}
    for p in products:
        f=load(chain[10+P.index(p)%2],p+'.npz')
        old.update(zip(f['ids'],f['answer']))
    old=np.stack([old[k] for k in ids]).astype(float)
    m=((old[...,0]-old[...,1])*[1,-1,1,-1]).mean(3)
    response=np.array([r['answer'] for r in answers]).reshape(24,2,2,3,4)
    fact=np.array([r['fact'] for r in answers])
    guess=((fact[:,:,0]-fact[:,:,1])*[1,-1]).mean(1)
    f_ok=fact[:,:,2]==(32+(y[:,None]^np.array([0,1])))
    text=[r['note'] for r in notes]
    def match(expr): return np.array([bool(re.search(expr,v,re.I)) for v in text])
    pit=match(r'\b(?:pits?|round|circular|dots?|holes?|spots?)\b')
    scratch=match(r'\b(?:scratch(?:es)?|linear|elongated|lines?|streaks?)\b')
    words=np.stack([match(r'\bpits?\b'),match(r'\bscratch(?:es)?\b')],1)
    literal=words[np.arange(24),y]
    same=pit^scratch
    match_type=(scratch==y)&same
    fact_fields=dict(literal=literal,any_word=words.any(1),shape_single=same,shape_right=match_type,
                     shape_both=pit&scratch,shape_none=~(pit|scratch),read_both=f_ok.all(1),
                     read_only_one=f_ok.sum(1)==1,read_mean=guess*(1-2*y)>0,read_tie=guess==0)
    def typed(direction):
        ans=gold[(direction<0).astype(int)].copy()
        ans[direction==0]=[0,0,-1,0]
        return ans
    arms=dict(gold=gold[y],none=gold[np.full(24,4)],visual=response[:,:,:,0],hot=response[:,:,:,1],
              note=response[:,:,:,2],other=response[idx,:,:,2],normalized_note=typed(guess),**{
                  a:typed(m[:,i,0]) for i,a in enumerate(['prior_full','prior_hot','prior_grid','prior_other'])})
    truth=y[:,None,None]==np.arange(2)[None,:,None]
    yesno=np.where(truth,9454,2753)
    detail=[]; summary=[]; facts=[]; reports=[]
    groups=[('all',np.ones(24,bool)),('pit',y==0),('scratch',y==1),('hit',hit),('miss',~hit),
            ('shape',match_type),('read',fact_fields['read_mean']),*[(p,product==p) for p in products]]
    for name,g in groups:
        if g.any(): facts.append(dict(group=name,n=g.sum(),**{k:v[g].sum() for k,v in fact_fields.items()}))
    for arm,z in arms.items():
        value=z[...,0]-z[...,1]
        pos=z[...,2]==9454
        correct=z[...,2]==yesno
        valid=np.isin(z[...,2],[9454,2753])
        strict=value*np.where(truth,1,-1)>0
        paired=correct.all(1)
        fixed=correct.all(2)
        gap=(value[:,0]-value[:,1]).mean(1)
        aligned=gap*(1-2*y)
        for j,k in enumerate(ids):
            detail.append(dict(id=k,arm=arm,product=product[j],code=y[j],hit=hit[j],
                          correct=correct[j].sum(),all4=correct[j].all(),gap=aligned[j],
                          **{name:v[j] for name,v in fact_fields.items()}))
        for name,g in groups:
            if not g.any(): continue
            macro=[]
            for p in products:
                a=g&(product==p)&(y==0); b=g&(product==p)&(y==1)
                if a.any() and b.any(): macro.append(auc(gap[a],gap[b]))
            r=dict(group=name,arm=arm,n=g.sum(),valid=valid[g].sum(),yes=pos[g].sum(),right=correct[g].sum(),
                all4=correct[g].all((1,2)).sum(),strict4=strict[g].all((1,2)).sum(),
                both_pit_first=paired[g,0].sum(),both_scratch_first=paired[g,1].sum(),
                pit_order=fixed[g,0].sum(),scratch_order=fixed[g,1].sum(),
                same_output=(pos[g]==pos[g,:1,:1]).all((1,2)).sum(),
                reverse_both=((pos[g,0]!=pos[g,1]).all(1)&valid[g].all((1,2))).sum(),
                direction=(aligned[g]>0).sum(),ties=(aligned[g]==0).sum(),avg_gap=aligned[g].mean(),
                consistent_flip=((pos[g,0]==pos[g,0,:1]).all(1)&(pos[g,1]==pos[g,1,:1]).all(1)&(pos[g,0,0]!=pos[g,1,0])).sum(),
                macro=np.mean(macro) if macro else '',products=len(macro))
            summary.append(r)
            if name=='all':
                for k in ('all4','direction'):
                    reports.append(metric('workorder','dev-paired',arm,k,r[k],'items','score.csv'))
    cost=[]
    for title,x in [('fact',fact),('visual',response[:,:,:,0]),('hot',response[:,:,:,1]),('note',response[:,:,:,2])]:
        a=x[...,3]
        cost.append(dict(arm=title,n=a.size,shortest=a.min(),longest=a.max(),total=a.sum()))
    table('score.csv',summary);table('fact.csv',facts);table('budget.csv',cost);table('detail.csv',detail)
    save('summary.json',dict(inputs=chain,n=24,notes=len(set(text)),products=products,hit=int(hit.sum())))
    dump_metrics(reports)

if __name__=='__main__':
    main()
