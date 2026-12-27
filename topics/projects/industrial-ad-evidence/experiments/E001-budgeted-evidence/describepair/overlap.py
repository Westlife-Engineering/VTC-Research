"""Exact lexical matches. These task labels are privileged, not visual predictions."""
from collections import Counter
from fractions import Fraction
from common import save
from scorecard import parents,read,table
from describepair.inventory import raw
from multitask.release import SOURCES

STOP=set("""a an the by for on in to of off with over than through out and or is are there this these that those from into about as be may would could it its it's s was been has have at image object objects product defect defects anomaly anomalies appears appear looks looking like visible seen showing shows show appearance picture photo surface area part section portion""".split())
POS=set("""bottom left right top lower upper corner corners middle center centre central centrally side sides quadrant half near edge edges outer inner located location positioned along front back above below towards around across approximately""".split())
COLOR=set("""red orange yellow green blue purple violet brown white black gray grey pink silver golden gold dark light darker lighter discolored discolouration discoloration transparent translucent color coloured colored colour brownish reddish bluish whitish bright""".split())
SHAPE=set("""vertical horizontal diagonal round circular curved straight long short narrow wide thin thick large small tiny square rectangular irregular uneven jagged rough smooth flat raised line lines spot spots strip strips streak streaks patch patches dots dot shapes shape texture pattern""".split())
VIEW=('all','nondir','novel','visual','pos')
TASK=('class','loc','reason')

def tok(s):
    return set(raw(s).split())-STOP

def dice(x,y):
    return Fraction(2*len(x&y),max(len(x)+len(y),1))

def filt(k,both):
    drop=set()
    keep=None
    if k in ('nondir','novel'):drop|=POS
    if k=='novel':
        for r in both:
            for t in TASK: drop|=tok(r[t])
    if k=='visual': keep=COLOR|SHAPE
    if k=='pos': keep=POS
    def apply(t):
        z=tok(t)-drop
        return z if keep is None else z&keep
    return apply

def test_pair(x,y,a,b):
    m=(dice(x,a),dice(x,b),dice(y,a),dice(y,b))
    v=m[0]+m[3]-m[1]-m[2]
    return dict(delta=float(v),sign=(v>0)-(v<0),support=len(x&a)+len(y&b),cross=len(x&b)+len(y&a),
        both=int(m[0]>m[1] and m[3]>m[2]),nmatch=int(bool(x&a))+int(bool(y&b)),
        exclusive=len((x&a)-b)+len((y&b)-a),same=int(x==y),distinct=int(a!=b),
        wina=int(m[0]>m[1]),winb=int(m[3]>m[2]))

def summarize(z):
    return dict(n=len(z),win=sum(v['sign']>0 for v in z),tie=sum(v['sign']==0 for v in z),
        lose=sum(v['sign']<0 for v in z),both=sum(v['both'] for v in z),same=sum(v['same'] for v in z),
        distinct=sum(v['distinct'] for v in z),nmatch=sum(v['nmatch'] for v in z),
        exact=sum(v['exclusive'] for v in z),delta=sum(v['delta'] for v in z)/len(z))

def fixed():
    u=parents()[2]
    d={r['index']:r for r in read(u,'items.json')}
    pairs=read(u)['pairs']
    assert len(d)==96 and len(pairs)==43 and len({x for ij in pairs for x in ij})==86
    return d,pairs

def note(r,k):
    return ' '.join(r[t] for t in TASK) if k=='joint' else r[k]

def main():
    d,pairs=fixed()
    rec=[];four=[];pair=[]
    for src in ['all',*SOURCES]:
        rows=[r for r in d.values() if src=='all' or r['source']==src]
        z=[tok(r['describe']) for r in rows]
        rec.append(dict(source=src,n=len(z),words=sum(map(len,z)),pos=sum(bool(t&POS) for t in z),
            attr=sum(bool(t&(COLOR|SHAPE)) for t in z),col=sum(bool(t&COLOR) for t in z),
            geom=sum(bool(t&SHAPE) for t in z),novel=sum(bool(filt('novel',[r])(r['describe'])) for r in rows),
            **{k:sum(bool(t&tok(r[k])) for r,t in zip(rows,z)) for k in TASK}))
        for k in (*TASK,'joint','describe_stem','describe'):
            for view in ('all','nondir'):
                share=Fraction(0);strict=hit=ties=blank=0
                for r in rows:
                    f=filt(view,[r]);x=f(note(r,k));scores=[dice(x,f(t)) for t in r['choices']]
                    m=max(scores);c=scores.count(m);wins=scores[r['truth']]==m
                    share+=Fraction(int(wins),c);strict+=wins and c==1
                    hit+=wins;ties+=c>1;blank+=not m
                four.append(dict(source=src,n=len(rows),task=k,view=view,strict=strict,share=float(share),
                            hit=hit,ties=ties,blank=blank))
                p=[]
                for i,j in pairs:
                    a,b=d[i],d[j]
                    if src!='all' and a['source']!=src: continue
                    f=filt(view,[a,b])
                    p.append(test_pair(f(note(a,k)),f(note(b,k)),f(a['describe']),f(b['describe'])))
                pair.append(dict(source=src,task=k,view=view,**summarize(p)))
    table('common.csv',rec);table('four.csv',four);table('pair.csv',pair)
    save('summary.json',dict(inputs=parents(),samples=len(d),pairs=len(pairs),common=rec[0]))
if __name__=='__main__':main()
