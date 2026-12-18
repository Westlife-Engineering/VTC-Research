"""AP for paired high/low/centre choices, with whole tied scores."""
import numpy as np

# Indices in the triplet are centre, plus and minus. Keys are (at high, at low).
ROUTES=dict(center=(0,0),static_plus=(1,1),static_minus=(2,2),forward=(1,2),
            reverse=(2,1),high_plus=(1,0),high_minus=(2,0),low_plus=(0,1),low_minus=(0,2))


def ap(y,x):
    """Compute many discrete APs. Compare using exact floating-point equality."""
    y=np.asarray(y)
    x=np.asarray(x)
    if x.ndim!=2 or y.shape!=(x.shape[1],) or y.dtype!=bool or not 0<sum(y)<len(y) or not np.isfinite(x).all():
        raise ValueError('invalid product')
    size=len(x)
    order,inv=np.unique(-x,return_inverse=True)
    count=len(order)
    codes=inv.reshape(x.shape)+count*np.arange(size)[:,None]
    groups=np.bincount(codes.ravel(),minlength=count*size).reshape(size,count)
    hits=np.bincount(codes[:,y].ravel(),minlength=count*size).reshape(size,count)
    precision=hits.cumsum(1)/np.maximum(1,groups.cumsum(1))
    return (precision*hits).sum(1)/y.sum()


def curves(y,x,masks,validate=None):
    if x.shape!=(len(y),3) or masks.dtype!=bool or masks.ndim!=2 or masks.shape[1]!=len(y):
        raise ValueError('invalid design')
    out={}
    for name,(h,l) in ROUTES.items():
        batch=np.where(masks if h!=l else masks[:1],x[:,h],x[:,l])
        val=ap(y,batch)
        out[name]=np.broadcast_to(val,len(masks))
        if validate:
            for j in sorted({0,len(val)//2,len(val)-1}):
                if abs(validate(y,batch[j])-val[j])>1.e-12:
                    raise ValueError('independent AP mismatch')
    return out


def differences(values):
    return np.column_stack([values[k+'_plus']-values[k+'_minus'] for k in ('high','low')])
