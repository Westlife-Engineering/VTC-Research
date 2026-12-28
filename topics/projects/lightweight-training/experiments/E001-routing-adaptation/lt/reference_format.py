"""R3. One physical support and one fixed ordered tensor, possibly split into two prompts slots."""
from .routes import route

KINDS = ('fine','coarse','tile','repeat')
ROUTES = ('wide','global')


def parse(name):
    prefix, base, kind, count = name.split('_')
    if prefix!='format' or base not in ROUTES or kind not in KINDS or count not in ('1','2'):
        raise ValueError('invalid reference formatting test')
    return base,kind,int(count)


def inputs(pair, name, k, cfg):
    if pair.hw!=(16,16) or len(pair.refs)!=1 or k!=64 or cfg['ref_k']!=[16] or cfg['slots']!=[0]:
        raise ValueError('expected one physical support, 16 support tokens and K64')
    if cfg['action']!='eval' or cfg.get('mass_base') or cfg.get('resolution'):
        raise ValueError('isolated evaluation only')
    base, kind, count = parse(name)
    query = pair.route(base,k)
    fine = route('pool',pair.refs[0],[],16)
    anchor = fine['idx']
    if kind=='fine':
        z,sources = fine['z'],fine['sources']
    else:
        coarse = route('pool',pair.refs[0],[],8)
        order = ([4*(i//8)+i%4 for i in range(16)] if kind=='coarse' else list(range(8))*2)
        z,sources = coarse['z'][order],[coarse['sources'][j] for j in order]
        if kind=='repeat':
            anchor = coarse['idx'][order]
    out = []
    for j in range(count):
        sl = slice(j*16//count,(j+1)*16//count)
        meta = dict(name=name, hw=list(pair.hw),k=16//count, diagnostic=True,
                    physical_support=0,slot=j, slots=count,kind=kind)
        out.append(dict(idx=anchor[sl],z=z[sl],sources=sources[sl],meta=meta))
    return out+[query]
