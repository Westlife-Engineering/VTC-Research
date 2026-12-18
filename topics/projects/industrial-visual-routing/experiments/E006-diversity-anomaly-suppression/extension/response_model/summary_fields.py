"""Normal and query summaries at exactly the chosen sites. No query answers or labels."""
import functools
import numpy as np

from common6 import cohort, hashfile, keyset, load, require, run_dir
from contract6 import read_row
import appearance
from cache_maps import open_column, ORDERS
from profiles import FORMULA, HOST, normal_response, reference
from response_plan import TAG

INDEX=np.array([ORDERS.index(a) for a in FORMULA])
COLS=tuple(FORMULA)
RANK=(1,3,6,12,24,48,96,192)
BLOCK=48


@functools.lru_cache(maxsize=1)
def response_index():
    folder=run_dir(TAG)
    path=folder/'index.json'
    require(hashfile(path)==load(folder/'accepted.json')['index_sha256'],'normal answer index')
    return load(path)


def normal_orders(ds,cat,items):
    table=response_index()
    values=np.empty((len(items),len(COLS),192),np.int16)
    for i,item in enumerate(items):
        row=read_row(table[ds+'/'+cat+'/'+str(i)])
        require(row['id']==item['id'] and row['image']==item['sha256'] and row['excluded']==i
                and row['group_id']==item['group_id'] and row['category']==cat and row['source']==ds,
                'wrong reference assignment')
        values[i]=np.stack([row['outputs'][a]['selection_order'] for a in COLS])
    return values


def records(phase,ds):
    library,q=cohort(ds,phase)
    x=open_column(ds,phase,'input')
    o=open_column(ds,phase,'order')
    img=appearance.read(ds,phase)
    refs=appearance.read(ds,'refs')
    expected=appearance.inputs(ds,'refs')
    i=0
    for cat in sorted(library):
        bank=library[cat]
        n=len(bank)
        require(keyset(expected[i:i+n])==keyset(bank),'mismatched reference order')
        use=[j for j,v in enumerate(q) if v['category']==cat]
        require(not {q[j]['group_id'] for j in use}&{s['group_id'] for s in bank},
                'query overlaps normal group')
        u=normal_orders(ds,cat,bank)
        maps=np.concatenate((reference(ds,cat),x[use,:4]))
        pixels=np.concatenate((refs[i:i+n],img[use]))
        orders=np.concatenate((u,o[np.ix_(use,INDEX)]))
        require(len(use)>0 and len(maps)==len(pixels)==len(orders)==len(use)+n,'product size')
        i+=n
        yield cat,use,maps,pixels,orders,normal_response(ds,cat)
    require(i==len(expected)==len(refs),'reference coverage')


def mask_of(orders):
    require(orders.ndim==3 and orders.shape[2]==192 and orders.dtype.kind in 'iu'
            and orders.min()>=0 and orders.max()<576,'selector range')
    mask=np.zeros(orders.shape[:2]+(576,),dtype=np.float64)
    np.put_along_axis(mask,orders,1.,axis=-1)
    require((mask.sum(-1)==192).all(),'selector repeated sites')
    return mask


def local(mask):
    grid=mask.reshape(*mask.shape[:2],24,24)
    pad=np.pad(grid,((0,0),(0,0),(1,1),(1,1)))
    a,b,c,d=pad[:,:,1:-1,:-2],pad[:,:,1:-1,2:],pad[:,:,2:,1:-1],pad[:,:,:-2,1:-1]
    linked=a+b+c+d
    edge=grid.sum(3)
    column=grid.sum(2)
    pair=(grid*linked).sum((2,3))
    bins=grid.reshape(*grid.shape[:2],6,4,6,4).sum((3,5))
    order=np.argsort(1.-mask,axis=2,kind='stable')[:,:,:192]
    gaps=np.diff(order,axis=-1)
    aux=[pair,(grid*(linked==0)).sum((2,3)),(grid*(linked==4)).sum((2,3)),
         (grid*a).sum((2,3)),(grid*c).sum((2,3)),(bins==0).sum((2,3)),bins.std((2,3)),
         (bins>=12).sum((2,3)),(edge==0).sum(-1),(column==0).sum(-1),edge.std(-1),column.std(-1),
         order.mean(-1),order.std(-1),order[:,:,0],order[:,:,-1],gaps.max(-1),
         gaps.std(-1),(gaps>=4).sum(-1),(gaps>=10).sum(-1)]
    return np.stack(aux,axis=-1),bins.reshape(*mask.shape[:2],36),order


def pool(mask,order,source):
    """Average, standard deviation, early and late in the original LM order."""
    size=mask.shape[2]
    n,k,_=mask.shape
    full=mask@source/192.
    std=np.sqrt(np.maximum(0.,mask@np.square(source)/192.-np.square(full)))
    parts=[full,std]
    for block in (order[:,:,:24],order[:,:,-24:]):
        small=np.zeros((n,k,size))
        np.put_along_axis(small,block,1.,axis=-1)
        parts.append(small@source/24.)
    return np.concatenate(parts,axis=2)


def tails(mask,fields):
    # All rankings are within one image and one layer, independent of order tie handling by selectors.
    ranked=np.argsort(-fields,axis=2,kind='stable')
    block=[]
    for k in RANK:
        ids=ranked[:,:,:k]
        top=np.take_along_axis(mask[:,:,None,:],ids[:,None],axis=-1)
        block.append(top.mean(-1))
    return np.concatenate(block,axis=-1)


def compute(maps,pixels,orders):
    n=len(maps)
    require(maps.shape==(n,4,576) and pixels.shape==(n,576,len(appearance.DIM))
            and len(orders)==n and np.isfinite(maps).all() and np.isfinite(pixels).all(),'summaries')
    mask=mask_of(orders)
    shape,grid,order=local(mask)
    x=maps.astype(np.float64)
    u=pixels.astype(np.float64)
    a=x.transpose(0,2,1)
    mean=x.mean(1)[:,:,None]
    scale=np.maximum(1.e-8,x.std(2))
    z=(x-x.mean(2,keepdims=True))/scale[:,:,None]
    aligned=z.mean(1)
    anomaly=np.concatenate([a,mean,z.transpose(0,2,1),aligned[:,:,None],
                            z.min(1)[:,:,None],z.max(1)[:,:,None]],axis=2)
    select=dict(shape=shape,grid=grid,color=pool(mask,order,u),
                anomaly=pool(mask,order,anomaly),tail=tails(mask,np.concatenate([x,aligned[:,None]],axis=1)))
    scene=dict(bright=np.column_stack([u.mean(1),u.std(1)]),
               scene=u.reshape(n,4,6,4,6,-1).mean((2,4)).reshape(n,-1),
               field=np.quantile(x,[.1,.25,.5,.75,.9],axis=2,method='linear').transpose(1,2,0).reshape(n,-1),
               coverage=shape.mean(1))
    return select,scene


def summarize(maps,pixels,orders):
    parts=[compute(maps[i:i+BLOCK],pixels[i:i+BLOCK],orders[i:i+BLOCK])
           for i in range(0,len(maps),BLOCK)]
    def join(j):
        return {k:np.concatenate([p[j][k] for p in parts]) for k in parts[0][j]}
    return join(0),join(1)
