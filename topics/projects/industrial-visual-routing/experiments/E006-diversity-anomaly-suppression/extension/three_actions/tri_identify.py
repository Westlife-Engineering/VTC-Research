"""P29 exact equivalence of endpoint assignments across all gate/side/trial states.

A nontrivial H contains less than half of the 16,399 inputs. In a three-arm
assignment the most common arm is therefore the one outside H. The union
of the other two arms identifies H. Only the arm order within H needs
canonicalization. A two-arm assignment uses one signed P28 bitset up to
complement. H=all, coincident arms and limiting thresholds are included.
"""
from collections import defaultdict
import numpy as np
import tri_data as t

require=t.require
m=t.cp.masks
KEYS=tuple(t.keyname(i,j)for i,j in t.KEYS)
N,L=m.N,t.COUNT
PREFIX=('partial-three','partial-two','all','all-skip-U','all-skip-B','all-skip-either')
C=256
NULL=255
# High 24 bits are (1) ordered arms for three (L, sorted inside), (2) null and
# two sorted arms, or (3) two nulls and a static arm. Low bits bind identities.
UNIT=np.int64(1<<31)
SHIFT=1<<26
require(len(t.CHOICES)<NULL and N<65536 and 2*L<65536,'coding limits')


def first(items):
    seen=set()
    flags=[]
    for name in items:
        flags.append(name is not None and name not in seen)
        seen.add(name)
    return np.asarray(flags,bool)


def interiors():
    """Pick one symbolic trial for each orientation-invariant type."""
    rows=t.IDS.tolist()
    actual=first((a,min(u,b),max(u,b))if a!=b!=u else None for a,u,b in rows)
    two=first((a,u)if a==b else None for a,u,b in rows)
    either=first((min(u,b),max(u,b))if b!=u else None for a,u,b in rows)
    subset={(a,u)for a,u,b in rows if a==b}
    typ=np.asarray([int((b,u)in subset)+2*int((u,b)in subset)for a,u,b in rows])
    # State zero, side 0 maps all of H to U; side 1 maps H to B.
    h=first((a,k)if a!=k else None for pos in (1,2)for a,u,b in rows for k in [(a,u,b)[pos]])
    all_h=first(row[j]for j in (1,2)for row in rows)
    require(all(a!=u for a,u,b in rows)and len(subset)==two.sum()
           and not np.any(actual&two) and all_h.sum()==len(t.CHOICES),'distinct families')
    return actual,two,either,typ,h,all_h


def masks():
    bank=m.read(t.cp.cr.check())
    candidates={}
    original=bank['original']
    require(len(set(original.tolist()))==len(t.NAMES),'unique H support')
    for key in KEYS:
        k=t.cp.KEYS.index(key)
        ids,used=t.cp.support(k,bank)
        g=t.NAMES.index(key.split('-')[0])
        total=used[0,0]
        require(ids[0,0]==original[g]and ((2*total<N)if g!=len(t.NAMES)-1 else total==N)
            and np.all(used.sum(0)==total)and np.all(used[:,1:-1]>0),'majority '+key)
        candidates[key]=(g,ids,used)
    return candidates


def earliest_labels(blocks):
    total=np.concatenate([v.ravel()for v in blocks])
    flags=np.zeros(len(total),bool)
    ids,loc=np.unique(total,return_index=True)
    flags[loc]=True
    return ids,flags


def census():
    candidates=masks()
    actual,two,either,typ,h,all_h=interiors()
    subsets=[[],[]]
    labels=[]
    for g,ids,used in candidates.values():
        full=g==len(t.NAMES)-1
        subsets[full].append(ids[:,1:-1])
        if not full:
            labels.append(ids[:,1:-1].astype(np.int64)+g*SHIFT)
    partial,pseen=earliest_labels(subsets[0])
    universal,useen=earliest_labels(subsets[1])
    union,tseen=earliest_labels(labels)
    triggers=np.unique([ids[0,0]for g,ids,used in candidates.values()if used[0,0]!=N])
    require(not np.isin(partial,triggers).any()and not np.isin(universal,triggers).any()
         and not np.isin(universal,triggers^1).any(),'strict subsets disjoint from H-only routes')
    require(np.array_equal(np.sort(universal^1),universal),'all-side complement')
    # A common U bitset can occur even when all of H is the entire dataset.
    shadow=set(np.intersect1d(universal,partial).tolist())
    data={}
    pos=[0,0]
    by_group=np.zeros(4,np.int64)
    for key,(g,ids,used) in candidates.items():
        n=ids.shape[1]
        full=used[0,0]==N
        i=int(full)
        a,b=pos[i],pos[i]+2*(n-2)
        pos[i]=b
        selected=(useen if full else pseen)[a:b].reshape(2,-1)
        z=np.zeros((len(PREFIX),2,n),bool)
        if full:
            match=np.isin(ids[:,1:-1],list(shadow))
            opp=np.isin(ids[:,1:-1]^1,list(shadow))
            for j in range(4):
                z[j+2,:,1:-1]=selected&~(match&bool(j&1))&~(opp&bool(j&2))
                by_group[j]+=z[j+2].sum()
        else:
            z[0,:,1:-1]=tseen[a:b].reshape(2,-1)
            z[1,:,1:-1]=selected
        data[key]=(g,ids,used,z)
    expected=dict(static=int(all_h.sum()),H=int(h.sum())*len(triggers),
         partial_two=int(two.sum())*len(partial),partial_three=int(actual.sum())*len(union),
         all_two=int(by_group@np.bincount(typ[either],minlength=4)),
         majority_pairs=int(two.sum()),majority_triples=int(actual.sum()),universal_pairs=int(either.sum()),
         H_pairs=int(h.sum()),partial_masks=len(partial),triple_support=len(union),
         universal_masks=len(universal),overlap=len(shadow))
    expected['all']=sum(expected[k]for k in ('static','H','partial_two','partial_three','all_two'))
    require(pos==[len(pseen),len(useen)] and by_group[0]==len(universal)
            and by_group[1]==by_group[2]==len(universal)-len(shadow),'identified support')
    return data,(actual,two,either,typ,h,all_h),expected


def dedup(key,lookup,cuts,cols):
    """Number of distinct W states contributed by each span and per-line domain.

    Only for properties of W. A comparison with a simplified arm is a
    property of the nominal rule as well, so that count uses explicit codes.
    """
    actual,two,either,typ,h,all_h=cols
    g,ids,used,ok=lookup
    universal=used[0,0]==N
    take=np.where(either,typ+2,-1)if universal else np.where(actual,0,np.where(two,1,-1))
    on=np.tile(take>=0,2)
    chosen=np.tile(np.maximum(take,0),2)
    j=(all_h if universal else h)&key.endswith('-'+t.CODES[0])
    side=np.repeat(np.arange(2),L)
    prefix=np.zeros((*ok.shape[:2],ok.shape[2]+1),np.int32)
    np.cumsum(ok,axis=2,out=prefix[:,:,1:])
    domain=prefix[chosen,side,-1]*on+j
    line,_,lo,hi=cuts.T
    matrix=prefix[chosen[line],side[line],hi+1]-prefix[chosen[line],side[line],lo]
    counts=matrix*on[line]+(j[line]&(lo==0))
    require(np.all((counts>=0)&(counts<=hi-lo+1))and np.all(domain>=0),'representative cuts')
    return domain,counts


def codes(lookup,lines,states):
    """Canonical integer identity including endpoints and all coincident-arm cases."""
    g,ids,used,_=lookup
    side,row=np.divmod(lines.astype(np.int64),L)
    l,u,b=t.IDS[row].astype(np.int64).T
    h=used[0,0]
    umask=ids[side,states].astype(np.int64)
    bmask=ids[1-side,states].astype(np.int64)
    active_u=used[side,states]
    active_b=h-active_u
    lo=np.minimum(u,b)
    hi=np.maximum(u,b)
    # Normalizing the pair bitset to the smaller numeric ID works
    # whether each side occurs in H or outside it.
    def pair(x,y,ymask):
        lower=np.minimum(x,y)
        upper=np.maximum(x,y)
        mask=ymask^(x<y).astype(np.int64)
        return ((NULL*C+lower)*C+upper)*UNIT+mask
    def fixed(x):
        return ((NULL*C+NULL)*C+x)*UNIT
    if h==N:
        A=np.where((u==b)|(active_u==h),fixed(u),
           np.where(active_b==h,fixed(b),pair(b,u,umask)))
        multi=np.zeros(len(A),bool)
    else:
        hmask=ids[0,0]
        multi=(u!=b)&(l!=b)&(active_u>0)&(active_b>0)
        tri=((l*C+lo)*C+hi)*UNIT+g*SHIFT+np.where(u<b,umask,bmask)
        collapse=np.where((active_u==h)|(u==b),pair(l,u,hmask),
             np.where(active_b==h,np.where(l==b,fixed(l),pair(l,b,hmask)),pair(l,u,umask)))
        A=np.where(multi,tri,collapse)
    return A,multi
