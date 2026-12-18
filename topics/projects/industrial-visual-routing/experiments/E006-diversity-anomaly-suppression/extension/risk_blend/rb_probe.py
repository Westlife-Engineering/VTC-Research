"""Test visual scores and exact transitions before sealing."""
import numpy as np
import rb_data as x
import rb_compact as storage
import io

def overlap_rows(view,f,g,a,b,stamp):
    path,h,axis,other=x.overlap.header(g,stamp)
    z,native,_=view[0]
    x.require(np.array_equal(z,axis)and all(np.array_equal(native[d],other[d])for d in x.DS),'axes')
    _,piece=x.overlap.piece(path,h,a,b)
    idx=np.arange(b-a)
    with piece:
        old={k:piece[k]for k in piece.files}
    out=x.overlap.core.prior_comparison(f,old,idx,idx,z,native)
    x.require(out==len(f['line']) and old.keys()==f.keys() and
            all(np.array_equal(v,old[k])if not k.endswith('_rank') else
            np.allclose(v,old[k],atol=x.TOL,rtol=0)for k,v in f.items()),'P27 overlap '+g)
    return out


def smoke():
    data,rows=x.evidence()
    x.require(x.block is not x.source and len(x.source.__globals__['ARMS'])==550 and
         all(x.roster()[i]['arm']==f'HF{h+1:05d}'for i,h in enumerate(x.DIRECTIONS[:1])),'inputs')
    print('ready',len(rows),'floors',sum(r['floor']for r in rows),flush=True)
    stamp=x.overlap.check()
    slots=[0,len(x.Z),len(x.Z)+len(x.CODES),30,138,x.SIGNALS.index(('blend','MS0296','CP30',1.)),len(x.SIGNALS)-1]
    for n,j in enumerate(slots):
        view,axes,r=x.project(data,j)
        a,b=x.CHUNKS[0 if n in (0,3,4,5) else -1]
        f,stats=x.block(view,a,b,True)
        g=x.summary.compact(f,b-a,len(axes['joint']))
        compact,_=storage.compact(f,axes,view[0][2],b-a)
        output=io.BytesIO()
        np.savez_compressed(output,**compact)
        if not n:
            overlap_rows(view,f,r['risk'],a,b,stamp)
        for d in x.DS:
            vals=np.r_[axes['cal-'+d],axes['test-'+d]]
            x.require(np.array_equal(np.unique(vals),axes[d][:-1])and
                   np.isposinf(axes[d][-1])and np.isfinite(vals).all(),'complete axis')
        x.require(int(g['counts'][:,2].sum())==stats['raw'],'smoke sum')
        print(n,r['name'],r['kind'],r['alpha'],r['shared'],stats['raw'],stats[x.summary.MAIN],len(output.getvalue()),flush=True)


if __name__=='__main__':
    x.install()
    smoke()
