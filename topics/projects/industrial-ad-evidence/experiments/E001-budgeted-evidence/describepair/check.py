"""Within-pair, independent text readout. Margins never replace the generated response."""
from common import save
from describepair.score import locked,ARMS,member,GROUPS
from multitask.vqa import parse
from scorecard import parents,read,table

def main():
    data,pairs,notes=locked()
    run=parents()[5]
    v=read(run,'responses.json')
    assert read(run)['inputs'][4]==parents()[4] and len(v)==len(pairs)*16
    z,diag,switch=grade(data,pairs,v,[*ARMS,'gold','blank'])
    table('by_pair.csv',z);table('total.csv',diag);table('change.csv',switch)
    save('summary.json',dict(inputs=parents(),pairs=len(pairs),overall=diag[:4]))

def grade(data,pairs,v,arms):
    lookup={(r['arm'],r['i'],r['first']):r for r in v}
    assert len(lookup)==len(v)
    z=[];diag=[];switch=[]
    for a,b in pairs:
        for arm in arms:
            vals=[]
            for i in (a,b):
                row=[]
                for f in (a,b):
                    t=lookup[arm,i,f]
                    assert (t['a'],t['b'])==(a,b)
                    y=parse(t['raw'],2)
                    w='A' if f==i else 'B'
                    m=(t['scores'][0]-t['scores'][1])*(1 if i==f else -1)
                    row.append((y==w,y is not None,y=='A',m))
                vals.append(row)
            u=vals[0]+vals[1]
            m=[(x[0][3]+x[1][3])/2 for x in vals]
            h=[sum(x[0] for x in v)==2 for v in vals]
            t=sum(m)
            row=dict(arm=arm,source=data[a]['source'],a=a,b=b,hit=sum(x[0] for x in u),
               valid=sum(x[1] for x in u),A=sum(x[2] for x in u),two=sum(h),both=int(all(h)),
               none=int(not any(h)),opposite=int(all(x[1] and not x[0] for x in u)),delta=t,
               win=int(t>0),tie=int(t==0),lose=int(t<0),positive=sum(x>0 for x in m),
               double=int(min(m)>0),ma=m[0],mb=m[1])
            if arm=='blank':
                assert row['tie']==1 and row['hit']<=2 and row['both']==0
            z.append(row)
    for src in GROUPS:
        for arm in arms:
            g=[r for r in z if r['arm']==arm and member(src,r['source'])]
            diag.append(dict(source=src,arm=arm,n=len(g),**{k:sum(r[k] for r in g)
                  for k in g[0] if k not in ('source','arm','a','b','ma','mb','delta')},
                  mean_delta=sum(r['delta'] for r in g)/len(g)))
        u=[r for r in z if r['arm']=='full' and member(src,r['source'])]
        v=[r for r in z if r['arm']=='mean' and member(src,r['source'])]
        assert [(r['a'],r['b']) for r in u]==[(r['a'],r['b']) for r in v]
        for key in ('both','win','double'):
            switch.append(dict(source=src,n=len(u),metric=key,**{f'{i}_{j}':sum(x[key]==i and y[key]==j for x,y in zip(u,v))
                for i in [0,1] for j in [0,1]}))
    return z,diag,switch
if __name__=='__main__':main()
