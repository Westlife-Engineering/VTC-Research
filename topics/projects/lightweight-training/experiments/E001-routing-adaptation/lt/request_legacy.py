"""Real-IAD 32-image banks, and the legacy single-image prompt on the E001 host."""
import copy
import time

import torch

from .host import Text
from .locks import ROOT, digest
from .request_protocol import read
from .score_io import check
from .timing import observation
from .worker import dump, note, put


def alternate(host, side):
    """Share frozen weights, never mutable geometry or prompt state across resolutions."""
    if side == host.side:
        return host
    check((host.side,side)==(672,448), 'unexpected resolution change')
    other = copy.copy(host)
    other.side, other.n = side,(side//28)**2
    other.text = Text(host.proc,host.model,side)
    other.grid = torch.tensor([[1,side//14,side//14]])
    perm,_ = host.vi.get_window_index(other.grid)
    check(sorted(perm.tolist())==list(range(other.n)), 'invalid grid')
    other.inverse = perm.argsort().to(host.device)
    return other


def single(host, slot, question):
    """One query and the original question without normal-image text or placeholders."""
    turns = [dict(role='user',content=[dict(type='image'),dict(type='text',text=question['prompt'])])]
    raw = host.proc.apply_chat_template(turns,tokenize=False,add_generation_prompt=True,add_vision_id=False)
    encode = host.text.tok.encode
    bare = encode(raw,add_special_tokens=False)
    image_id = host.model.config.image_token_id
    check(bare.count(image_id)==1, 'single prompt')
    options = []
    for letter in question['letters']:
        full = encode(raw+letter, add_special_tokens=False)
        check(full[:-1]==bare,'answer suffix')
        options.append(full[-1])
    check(len(options)==len(set(options)),'duplicate choice')
    pre = bare.index(image_id)
    ids = torch.tensor([bare[:pre]+[image_id]*host.n+bare[pre+1:]])
    pos,_ = host.model.get_rope_index(ids,host.grid,attention_mask=torch.ones_like(ids))
    pos = pos[:,0].to(host.device)
    x = host.model.get_input_embeddings()(ids[0].to(host.device))
    z,idx = slot['z'],slot['idx']
    x = torch.cat([x[:pre],z,x[pre+host.n:]])
    p = torch.cat([pos[:,:pre],pos.index_select(1,pre+idx),pos[:,pre+host.n:]],1)
    return x,p,options,[(pre,pre+len(z))]


def prefetch(bank, category, route, stream):
    """Stage only the four unconditional fields. Leave conditional window3 on the CPU."""
    from dataclasses import replace
    from .timing_bank import P61, R69, TimingBank
    check(route in (P61,R69),'unknown bank route')
    p61, short, cut = bank.products[category]
    source = p61.bank.raw if route==P61 else short
    with torch.cuda.stream(stream):
        payload = {k:v.to(bank.device,non_blocking=True) for k,v in source.items() if k!='window3'}
    check(len(payload)==4 and all(t.is_pinned() for t in source.values()), 'invalid source library')
    if route==P61:
        # The original _upload is identity for already-local tensors. No class or module patches.
        p61 = copy.copy(p61)
        p61.bank = replace(p61.bank, raw=dict(payload,window3=source['window3']))
    else:
        short = payload
    scoped = TimingBank(bank.device,{category:(p61,short,cut)},bank.receipt)
    return scoped, payload


def bind(records):
    record, = [r for r in records if r['label']=='T13b' and r['status']=='passed']
    path = ROOT/'runs'/record['run_id']
    receipt = path/'bank_build.json'
    check(record['action']=='prepare' and record['evidence'][0]['sha256']==digest(path/'evidence.json')
          and digest(receipt)==read(path/'evidence.json')['bank_build.json']['sha256'], 'bank build receipt')
    return dict(bank_parent=record['run_id'],bank_cache_sha256=read(receipt)['cache_sha256'],
                bank_receipt_sha256=digest(receipt))


def build(host, rows, c, out, start):
    from .timing_bank import build as build_bank
    from .request_protocol import validate
    validate(c)
    gpu = read(out/'request.json')['gpu']
    check(gpu in range(2,8) and c['suite']=='bank_build','unexpected preparation scope')
    # Only category names are needed from the locked design manifests. No query is opened.
    categories = sorted({r['category'] for r in rows})
    check(len(categories)==24, 'product coverage')
    with (out/'device.jsonl').open('x') as log:
        completed = 0
        def stop():
            nonlocal completed
            dump(log,observation(gpu,completed))
            log.flush()
            note(products_done=completed,elapsed=time.monotonic()-start)
            if time.monotonic()-start>c['soft_limit']-45:
                raise TimeoutError('bank build time reserve')
            completed += 1
        receipt = build_bank(categories,host.device,out/'loo',stop=stop)
        dump(log,observation(gpu,completed))
    put(out,'bank_build.json',receipt)
    return dict(complete=True,processed=completed,cache_sha256=receipt['cache_sha256'])


def prepare(host, rows, c, out):
    from .timing_bank import prepare as prepare_bank
    from .routes_r69 import _upstream
    parent = ROOT/'runs'/c['bank_parent']
    check(parent.name in c['parents'] and digest(parent/'bank_build.json')==c['bank_receipt_sha256']
          and read(parent/'bank_build.json')['cache_sha256']==c['bank_cache_sha256'], 'bank drift')
    _upstream()[0].native()
    categories = sorted({r['category'] for r in rows})
    check(len(categories)==24, 'missing product')
    bank = prepare_bank(categories,host.device,parent/'loo',expected_sha256=c['bank_cache_sha256'])
    put(out,'bank_loaded.json',bank.receipt)
    return bank

def current_product(bank, category):
    """T24 only. Stage one product before *all* arms and charge that operation separately."""
    from dataclasses import replace
    from .timing_bank import TimingBank, _dependencies
    router = _dependencies()[2]
    p61,short,cut = bank.products[category]
    raw = p61.bank.raw
    meta = bank.receipt['products'][category]
    check(raw['merger'] is short['merger'] and set(raw)-set(short)=={'window3'}
          and len(raw)==5 and len(short)==4 and all(x.is_pinned() for x in (*raw.values(),*short.values())),
          'unshared normal store')
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    begin = time.perf_counter_ns()
    cached = {k:t.to(bank.device,non_blocking=True) for k,t in raw.items()}
    typical = {k:cached[k] if k=='merger' else t.to(bank.device,non_blocking=True) for k,t in short.items()}
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns()-begin
    delta = torch.cuda.memory_allocated()-before
    # The original router still calls _upload. Each call must return the same device storage.
    for source,target in ((raw,cached),(short,typical)):
        for k,value in target.items():
            check(source[k].dtype==value.dtype and source[k].shape==value.shape and value.device==bank.device
                  and router._upload(value,bank.device).data_ptr()==value.data_ptr(), 'bank copy on a hit')
    tensors = [*cached.values(),*(v for k,v in typical.items() if k!='merger')]
    size = sum(t.nbytes for t in tensors)
    check(len({t.data_ptr() for t in tensors})==8 and size==meta['unique_tensor_bytes'] and delta>=size,
          'product allocation mismatch')
    local = copy.copy(p61)
    local.bank = replace(p61.bank,raw=cached)
    active = TimingBank(bank.device,{category:(local,typical,cut)},bank.receipt)
    active.resident_category = category
    return active, dict(transfer_bytes=size,elapsed_ns=elapsed,allocated_bytes=delta)
