"""P28. Exact equality of activation masks over all 16,399 calibration and test images."""
from argparse import ArgumentParser
from hashlib import sha256
import time
import numpy as np
import cp_run as cr
from cp_run import (cc,cd,cm,DS,ROOT,OUT,TAG,PAIRS,NAMES,s,p,load,run_dir,hashfile,
                    require,install,checked_csv,csv_rows)
ORDER=tuple((ph,d) for ph in ('cal','test') for d in DS)
DIMS=(len(NAMES),len(cm.NAMES))
N=16399
DEST=ROOT/'masks'
REVERSE=np.array([PAIRS.index((b,a))for a,b in PAIRS],np.int32)
LEFT=np.arange(len(PAIRS),dtype=np.int32)
CHOOSE=np.minimum(LEFT,REVERSE)
INVERT=(LEFT>REVERSE).astype(np.int32)
require(np.array_equal(REVERSE[REVERSE],LEFT)and np.all(REVERSE!=LEFT),'direction reversal')


def route(row,mask):
    """Pair identity for nonconstant routes. Reverse order flips the low bit of mask."""
    return CHOOSE[row].astype(np.int64)*(1<<26)+(mask^INVERT[row])


def basis():
    root=run_dir(TAG)
    header=load(root/'inputs.json')
    stamp=cr.check()
    require(header['stamp']==stamp and header['run']==root.name and
            header['indicators']==hashfile(root/'inputs.npz')and
            all(hashfile(OUT/(k+'.csv'))==v['sha256'] for k,v in header['tables'].items()),'sealed inputs')
    with np.load(root/'inputs.npz',allow_pickle=False)as raw:
        h=np.concatenate([raw[f'{a}-{d}-trigger']for a,d in ORDER],1)
        x=np.vstack([raw[f'{a}-{d}-values']for a,d in ORDER])
    require(h.shape==(DIMS[0],N)and x.shape==(N,DIMS[1]) and h[-1].all(),'full image order')
    sizes=np.array([int(k['axis'])for k in csv_rows(OUT/'inventory.csv')],np.int32).reshape(DIMS)
    require(int(sizes.sum())*2*len(PAIRS)==cr.TOTAL,'axes')
    return stamp,h,x,sizes


def packed(h,q):
    """Two sides share the same axis including +inf. XOR-prefix ties enter as one block."""
    ids=np.flatnonzero(h)
    size=len(h)
    z,pos,n=np.unique(q[ids],return_inverse=True,return_counts=True)
    t=np.zeros((len(z)+1,(size+7)//8),np.uint8)
    np.bitwise_xor.at(t,(pos+1,ids>>3),(1<<(ids&7)).astype(np.uint8))
    # Cumulative XOR on a byte matrix constructs every prefix, preserving exact image membership.
    np.bitwise_xor.accumulate(t,axis=0,out=t)
    total=np.packbits(h,bitorder='little')
    require(np.array_equal(total,t[-1]),'final support')
    both=np.stack((total^t,t))
    counts=np.r_[0,np.cumsum(n)]
    return np.r_[z,np.inf],both,np.stack((len(ids)-counts,counts)).astype(np.int32)


def normalize(raw,size):
    """Canonicalize complements by the first image. Padding bits are never part of the mask."""
    bits=raw[...,0]&1
    canon=raw^(bits[...,None]*np.uint8(255))
    if size%8:
        canon[...,-1]&=(1<<(size%8))-1
    return canon,bits


def identify(buf,bits):
    """Hashes only sort rows. Every equal-hash neighbor is compared bit for bit."""
    key=np.frombuffer(b''.join(sha256(v).digest()for v in buf),dtype='V32')
    order=np.argsort(key,kind='stable')
    same=key[order[1:]]==key[order[:-1]]
    match=np.flatnonzero(same)
    for start in range(0,len(match),5000):
        j=match[start:start+5000]
        require(np.array_equal(buf[order[j]],buf[order[j+1]]),'hash collision')
    idx=np.empty(len(buf),np.int32)
    idx[order]=np.cumsum(np.r_[True,~same],dtype=np.int32)-1
    ids=idx*2+bits.astype(np.int32)
    require(ids.max()<1<<26,'mask id')
    return ids,len(match)


def main(verify):
    install()
    before=time.time()
    stamp,h,x,sizes=basis()
    starts=np.r_[0,np.cumsum(2*sizes.ravel())]
    raw=np.empty((starts[-1],(N+7)//8),np.uint8)
    bits=np.empty(len(raw),np.uint8)
    used=np.empty(len(raw),np.int32)
    items=[]
    for k,(i,j) in enumerate(np.ndindex(DIMS)):
        z,table,amount=packed(h[i],x[:,j])
        m=int(sizes[i,j])
        require(len(z)==m,'axis size')
        ref,flag=normalize(table,N)
        a,b=starts[k:k+2]
        raw[a:b]=ref.reshape(-1,raw.shape[1])
        bits[a:b]=flag.ravel()
        used[a:b]=amount.ravel()
        for step in (0,1,m//2,m-2,m-1):
            direct=h[i]&(x[:,j]>=z[step])
            require(np.array_equal(table[0,step],np.packbits(direct,bitorder='little'))and
                    int(amount[0,step])==direct.sum() and
                    np.array_equal(table[1,step],np.packbits(h[i]&~direct,bitorder='little')),'gate recipe')
        items.append(dict(key=cr.name(i,j),offset=a,length=m,trigger=int(h[i].sum()),
                     axis_sha256=sha256(z.astype('<f8',copy=False).tobytes()).hexdigest()))
        if k%100==0:
            print(k,b,round(time.time()-before,1),flush=True)
    ids,duplicate=identify(raw,bits)
    del raw,bits
    original=ids[starts[:-1]].reshape(DIMS)
    require(np.all(original==original[:,0,None]) and
            np.all(ids[used==0]==(original[-1,0]^1)) and np.all(ids[used==N]==original[-1,0]),
            'common gates')
    distinct=len(np.unique(ids))
    split=len(ids)-duplicate
    counts=dict(named=len(ids),distinct=distinct,up_to_complement=split,shared_pairs=distinct-split,
                constant=int(np.isin(used,[0,N]).sum()),h_routes=len(np.unique(original)))
    for k,v in enumerate(items):
        a,b=starts[k:k+2]
        active=ids[a:b]
        v.update(arm0=int(active[0]),distinct=len(np.unique(active)),unordered=len(np.unique(active>>1)),
                 equal_any_H=int(np.isin(active,original[:,0]).sum()),constant=int(np.isin(used[a:b],[0,N]).sum()))
    receipt=checked_csv(OUT/'masks.csv',items,verify)
    data=dict(id=ids,used=used,sizes=sizes,offset=starts,original=original[:,0])
    key=p.compress(DEST/'ids.npz',data,verify)
    require(stamp==cr.check(),'stable inputs')
    s.rs.fixed(DEST/'accepted.json',dict(stamp=stamp,order=[list(v)for v in ORDER],code=hashfile(__file__),
             csv=receipt,inputs=hashfile(run_dir(TAG)/'inputs.json'),stats=counts,ids=key),verify)
    print('mask totals',counts,round(time.time()-before,1),flush=True)


def read(stamp):
    rec=load(DEST/'accepted.json')
    require(rec['stamp']==stamp and rec['code']==hashfile(__file__) and
            rec['ids']==hashfile(DEST/'ids.npz') and rec['csv']['sha256']==hashfile(OUT/'masks.csv') and
            rec['inputs']==hashfile(run_dir(TAG)/'inputs.json'),'route ids')
    with np.load(DEST/'ids.npz',allow_pickle=False)as f:
        return {k:f[k]for k in f.files}


if __name__=='__main__':
    args=ArgumentParser()
    args.add_argument('--verify',action='store_true')
    main(args.parse_args().verify)
