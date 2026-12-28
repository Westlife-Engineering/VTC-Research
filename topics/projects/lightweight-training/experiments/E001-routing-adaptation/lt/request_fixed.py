"""T12p only. Independent checks outside the timed region, including the forced suffix."""
import math

import torch

from .request_paths import EOS
from .score_io import check


def prefix(ids):
    """Include the first end marker. Without one the full sequence is an answer."""
    n = next((i+1 for i,x in enumerate(ids) if x in EOS), len(ids))
    return ids[:n]


def scores(vec, target, other):
    top = vec.topk(2).values
    return dict(id=target, top=float(vec[target]), alternate=float(vec[other]),
                margin=float(top[0]-top[1]))


def check_positions(host,question,layout,pos):
    """Native full image placeholders, then delete all unselected anchor positions in one mask."""
    from PIL import Image
    from .host import template
    check(host.side==448 and len(layout)==2,'controlled geometry')
    dummy = Image.new('RGB',(448,448))
    raw = template(host.proc,question['prompt'],1)
    batch = host.proc(text=[raw],images=[dummy,dummy],return_tensors='pt')
    ids,grid = batch.input_ids,batch.image_grid_thw
    check(grid.tolist()==[[1,32,32],[1,32,32]] and bool(batch.attention_mask.all()),'native grid')
    original,_ = host.model.get_rope_index(ids,grid,attention_mask=batch.attention_mask)
    keep = ids[0]!=151655
    for image,slot in zip(torch.where(~keep)[0].reshape(2,256),layout,strict=True):
        keep[image[slot['idx']]] = True
    check(torch.equal(original[:,0,keep],pos.cpu()), 'compressed M-RoPE differs from native template')


def verify(host, packed, generation, question, layout):
    """Compare online KV, new KV with explicit cache offsets, and no KV on each online prefix."""
    x,pos,opts,vis = packed
    first,ids,_,_,_,_,online = generation
    length = len(prefix(ids))
    check(len(ids)==8 and pos.shape==(3,len(x)), 'unexpected controlled pilot')
    check_positions(host,question,layout,pos)
    offsets = torch.arange(len(x)+7,device=x.device)
    coords = torch.cat([pos,pos[:,-1:]+torch.arange(1,8,device=x.device)],dim=1)
    cache = None
    history, steps = [], []
    for i,target in enumerate(ids):
        if i==0:
            inputs = dict(inputs_embeds=x[None])
            extended = x
        else:
            inputs = dict(input_ids=torch.tensor([[history[-1]]],device=x.device))
            tokens = torch.tensor(ids[:i],device=x.device)
            extended = torch.cat([x,host.model.get_input_embeddings()(tokens)])
        stop = len(x)+i
        start = stop-1 if i else 0
        out = host.lm(**inputs,position_ids=coords[:,None,start:stop],cache_position=offsets[start:stop],
                      past_key_values=cache,use_cache=True,return_dict=True)
        cache = out.past_key_values
        check(len(cache.key_cache)==len(cache.value_cache)==28 and all(
              k.shape==v.shape==(1,4,stop,128) for k,v in zip(cache.key_cache,cache.value_cache,strict=True)),
              'controlled KV geometry')
        kv = host.model.lm_head(out.last_hidden_state[0,-1:])[0].float()
        dense = host.logits([(extended,coords[:,:stop],opts,vis)])[0]
        check(bool(torch.isfinite(kv).all() & torch.isfinite(dense).all()), 'non-finite pilot')
        actual,direct = int(kv.argmax()),int(dense.argmax())
        history.append(actual)
        error = float((kv-dense).abs().max())
        check(target==actual, 'new KV decoded a different sequence')
        if not i:
            check(torch.equal(first,kv) and error<=.25, 'prefill drift')
        if i<length:
            check(target==direct, 'dense disagreement within answer or first EOS')
        steps.append(dict(kv=scores(kv,actual,direct),dense=scores(dense,direct,actual),
                          max_absolute=error,cache_length=stop))
    check(all(torch.equal(a,b) for a,b in zip(cache.key_cache+cache.value_cache,
          online.key_cache+online.value_cache,strict=True)), 'final KV content')
    return dict(steps=steps,cache_exact=True,natural=length)


def audit(x):
    """Rebuild drift counts from the recorded online IDs and independent replay."""
    note = x['decode_audit']
    n = len(prefix(x['ids']))
    steps = note['steps']
    check(x['stop']=='fixed' and note['cache_exact'] is True and n==note['natural']
          and len(steps)==len(x['ids'])==8 and x['pilot_delta']==steps[0]['max_absolute']<=.25,
          'pilot evidence')
    drift = 0
    for i,step in enumerate(steps):
        kv,dense,error = step['kv'],step['dense'],step['max_absolute']
        check(step['cache_length']==x['input_length']+i and kv['id']==x['ids'][i]
              and math.isfinite(error) and error>=0, 'KV replay')
        for a,b in ((kv,dense),(dense,kv)):
            check(all(math.isfinite(a[k]) for k in ('top','alternate','margin'))
                  and 0<=a['id'] and a['margin']>=0 and abs(a['top']-b['alternate'])<=error
                  and ((a['top']==a['alternate']) if a['id']==b['id']
                       else (a['top']-a['alternate']>=a['margin'])), 'pilot logits')
        if dense['id']!=kv['id']:
            check(i>=n,'natural prefix disagreement')
            drift += 1
    return n,drift
