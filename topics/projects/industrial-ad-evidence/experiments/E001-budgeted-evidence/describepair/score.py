"""Score generated records after their run is closed. MF01 answers are read retrospectively."""
from collections import Counter
from fractions import Fraction
from common import save,read_jsonl,parent_file,sha
from describepair.overlap import fixed,VIEW,filt,dice,test_pair,summarize
from multitask.release import SOURCES
from multitask.grade import collect
from scorecard import parents,read,table

ARMS=('full','mean')
GROUPS=('all','other',*SOURCES)

def member(group,src):
    return group=='all' or group==src or (group=='other' and src!='GoodsAD')

def locked():
    d,pairs=fixed()
    run=parents()[4]
    records=parent_file(run,'records.jsonl')
    h=read(run)
    assert h['digest']==sha(records.read_bytes()) and h['native_first_trajectory']
    assert all(r['describe_stem']==h['question'] for r in d.values())
    note={z['index']:z for z in read_jsonl(records)}
    assert set(note)=={i for pair in pairs for i in pair} and len(note)==h['n']==86
    assert all(note[i]['id']==d[i]['id'] for i in note)
    return d,pairs,note

def choice(note,f,row):
    y=[dice(f(note),f(t)) for t in row['choices']]
    v=y[row['truth']]
    m=max(y); ties=y.count(m)
    return dict(share=float(Fraction(int(v==m),ties)),strict=int(v==m and ties==1),
        blank=int(not m),hit=int(v>0))

def main():
    d,pairs,notes=locked()
    audit=read(parents()[5])
    assert audit['inputs']==parents()[6:9]
    mf,model=collect(audit['inputs'])
    assert model=='3B' and len(mf)==144
    closed={row['id']:(r,dict(v)['describe']) for row,r,v in mf if row['status']=='abnormal'}
    z=[];qc=[];ex=[]
    for i,j in pairs:
        a,b=d[i],d[j]
        for arm in ARMS:
            x,y=[notes[u][arm]['raw'] for u in (i,j)]
            for view in VIEW:
                f=filt(view,[a,b])
                row=dict(a=i,b=j,source=a['source'],category=a['category'],arm=arm,view=view)
                u,v,w,t=f(x),f(y),f(a['describe']),f(b['describe'])
                z.append(dict(**row,**test_pair(u,v,w,t)))
                if view=='nondir':
                    ex.append(dict(**row,x=x,y=y,gold_a=a['describe'],gold_b=b['describe'],
                        self_a=sorted(u&w),self_b=sorted(v&t),cross_a=sorted(u&t),cross_b=sorted(v&w)))
                    for idx,r,q,other in ((i,a,x,y),(j,b,y,x)):
                        data,resp=closed[r['id']]
                        assert data['arms'][arm]['content']==notes[idx][arm]['vis']
                        qc.append(dict(index=idx,arm=arm,source=a['source'],words=len(q.split()),
                            cap=int(notes[idx][arm]['stop']=='cap'),mf=resp[arm]['hit'],ref=resp['reference']['hit'],
                            **choice(q,f,r),**{'swap_'+k:v for k,v in choice(other,f,r).items()}))
    agg=[];diag=[];switch=[]
    for src in GROUPS:
        for view in VIEW:
            arm_groups=[]
            for arm in ARMS:
                gg=[r for r in z if member(src,r['source']) and r['view']==view and r['arm']==arm]
                arm_groups.append(gg)
                agg.append(dict(source=src,view=view,arm=arm,**summarize(gg)))
            uv=list(zip(*arm_groups,strict=True))
            assert all((u['a'],u['b'])==(v['a'],v['b']) for u,v in uv)
            ns=Counter((u['sign'],v['sign']) for u,v in uv)
            switch.append(dict(source=src,view=view,n=len(uv),**{f'{a}_{b}':ns[a,b] for a in (1,0,-1) for b in (1,0,-1)}))
        for arm in ARMS:
            g=[r for r in qc if member(src,r['source']) and r['arm']==arm]
            diag.append(dict(source=src,arm=arm,n=len(g),**{k:sum(r[k] for r in g)
                for k in g[0] if k not in ('index','arm','source')}))
    table('rows.csv',z);table('notes.csv',qc);table('examples.csv',ex)
    table('dual.csv',agg);table('switch.csv',switch);table('choice.csv',diag)
    save('summary.json',dict(inputs=parents(),n=len(notes),pairs=len(pairs),vis_matches=2*len(notes),
         matched=[r for r in agg if r['source']=='all' and r['view']=='nondir']))
if __name__=='__main__':main()
