"""Counterbalance images and labels. No raw question text needed for this layer."""
import re
from statistics import mean

def parse(s,n,relax=False):
    assert n in (1,2)
    sep=r'[\s,.;/\-]*' if relax else r'\s*,\s*'
    form='([AB])'+(sep+'([AB])' if n==2 else '')
    z=re.fullmatch(r'\s*'+form+r'\s*\.?\s*',s)
    return ''.join(z.groups()) if z else ''

def gaps(x):
    a,b=x['scores'][:2]
    return a-b

def signed(c,j):
    return (-1 if j else 1)*gaps(c[j])

def target(k,j):
    return ''.join('AB'[(x=='Y')^j] for x in k)

def inspect(answers,dual):
    keys=('XY','YX') if dual else ('X','Y')
    n=2 if dual else 1
    mat=[[parse(answers[k][j]['raw'],n) for j in range(2)] for k in keys]
    out=[a for row in mat for a in row]
    gold=[target(k,j) for k in keys for j in range(2)]
    h=[int(a==b) for a,b in zip(out,gold)]
    first=[int(a[:1]==b[:1]) for a,b in zip(out,gold)]
    byorder=[h[0]*h[2],h[1]*h[3]]
    def loose(k,j):return parse(answers[k][j]['raw'],n,True)
    valid=sum(bool(a) for a in out)
    tie=sum(mat[0][j]==mat[1][j] and bool(mat[0][j]) for j in range(2))
    bias=[];ev=[];strict=[]
    for j in range(2):
        p,q=(signed(answers[k],j) for k in keys)
        ev.append((p-q)/2)
        bias.append((p+q)/2)
        strict.append(int(p>0 and q<0))
    return dict(n=4,correct=sum(h),valid=valid,invalid=4-valid,
        repeat=sum((a in ('AA','BB')) for a in out),
        proper=sum(len(set(a))==n for a in out),one_letter=sum(bool(parse(answers[k][j]['raw'],1))
            for k in keys for j in range(2)) if dual else 0,
        loose=sum(loose(k,j)==target(k,j) for k in keys for j in range(2)),
        loose_four=int(all(loose(k,j)==target(k,j) for k in keys for j in range(2))),
        first=sum(first),eq_first=sum(bool(mat[0][j]) and mat[0][j][:1]==mat[1][j][:1] for j in range(2)),
        first_four=int(all(first)),same=tie,both=sum(byorder),xy=int(all(h[:2])),yx=int(all(h[2:])),
        four=int(all(h)),all_wrong=int(valid==4 and all(target(''.join('Y' if t=='X' else 'X' for t in k),j)==mat[i][j]
            for i,k in enumerate(keys) for j in range(2))),
        assignment=sum(h) if dual else sum(byorder),trials=4 if dual else 2,
        sep=sum(x>0 for x in ev),sep_both=int(min(ev)>0),tied=sum(x==0 for x in ev),
        sep_mean=int(sum(ev)>0),tie_mean=int(sum(ev)==0),positive=sum(strict),strict_all=int(all(strict)),
        evidence=mean(ev),weak=min(ev),bias=mean(map(abs,bias)),label_offset=abs(bias[0]-bias[1])/2,
        shared_preference=abs(mean(bias)),AB_first=sum(answers[k][j]['tokens'][0] in (32,33) for k in keys for j in range(2)),
        limit=sum(answers[k][j]['stop']=='cap' for k in keys for j in range(2)))

def attribution(answers):
    result=[]
    for j in range(2):
        xx,xy,yx,yy=[signed(answers[k],j) for k in ('XX','XY','YX','YY')]
        a=(xx+xy-yx-yy)/4
        b=(-xx+xy-yx+yy)/4
        sep=(xy-yx)/2
        assert a+b==sep
        letters={k:parse(answers[k][j]['raw'],2) for k in ('XX','XY','YX','YY')}
        def changes(pairs):
            x=[(letters[k][0],letters[t][0]) for k,t in pairs if letters[k] and letters[t]]
            return len(x),sum(i!=j for i,j in x)
        n1,v1=changes([('XX','YX'),('XY','YY')])
        n2,v2=changes([('XX','XY'),('YX','YY')])
        result.append(dict(first=a,second=b,sep=sep,interaction=(xx-xy-yx+yy)/4,
            first_valid=n1,first_flip=v1,second_valid=n2,second_flip=v2,
            both_first=int(xx>yx and xy>yy),both_second=int(xy>xx and yy>yx),
            duplicate_same=int(letters['XX']==letters['YY'] and bool(letters['XX']))))
    return dict(**{k:mean(v[k] for v in result) for k in ('first','second','sep','interaction')},
       **{k:sum(v[k] for v in result) for k in ('first_valid','first_flip','second_valid','second_flip',
         'both_first','both_second','duplicate_same')},
       first_both=int(min(d['first'] for d in result)>0),second_both=int(min(d['second'] for d in result)>0))
