"""Inference paths shared by the wall-clock and separately instrumented suites."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from PIL import Image
import torch

from .host import make_slots, slot_info, tensor_hash
from .learn import frozen_init, model_hash
from .request_protocol import FIT, fixed_length, read
from .request_transport import inspect_query, read_query, verify_query
from .routes import Routes, route
from .score_io import check

EOS = (151645, 151643)


class StageClock:
    """GPU-stream intervals include host bubbles. No intermediate synchronizations added."""
    def __init__(self):
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(18)]
        for e in self.events:
            e.record()
        self.labels = []
        self.times = []

    def mark(self, name):
        self.times.append(perf_counter_ns())
        self.events[len(self.labels)].record()
        self.labels.append(name)

    @contextmanager
    def hooks(self, host, adapter):
        self.times.clear()
        self.labels.clear()
        def before_encoder(*_):
            self.mark('query_prep' if len(self.labels)==1 else 'reference_prep')
        with ExitStack() as stack:
            stack.callback(host.vi.register_forward_pre_hook(before_encoder).remove)
            if adapter is not None:
                stack.callback(adapter.register_forward_pre_hook(lambda *_: self.mark('pack_pre')).remove)
                stack.callback(adapter.register_forward_hook(lambda *_: self.mark('adapter')).remove)
            yield

    def read(self):
        ls = self.labels
        check(ls[0]=='start' and ls[-1]=='decoded' and len(ls)==len(set(ls)), 'stage labels')
        torch.cuda.synchronize()
        events = self.events[:len(ls)]
        stream = [a.elapsed_time(b) for a,b in zip(events,events[1:])]
        wall = [(b-a)/1e6 for a,b in zip(self.times,self.times[1:])]
        span = events[0].elapsed_time(events[-1])
        check(min(wall)>0 and min(stream)>=0 and abs(sum(stream)-span)<.004+2e-6*span, 'clock closure')
        return dict(stream=dict(zip(ls[1:],stream)), host=dict(zip(ls[1:],wall)), span_ms=span)


def load_models(host, c):
    models, desc = {}, {}
    for a in c['timing_arms']:
        key = a['key']
        if key in models:
            continue
        if key=='none':
            models[key], desc[key] = None, dict(parameters=0)
            continue
        model = frozen_init(dict(a,action='eval'), host).eval().requires_grad_(False)
        models[key] = model
        desc[key] = dict(parameters=sum(p.numel() for p in model.parameters()), arch=model.name,
                         init_sha256=a['init_sha256'], weights=model_hash(model))
    return models, desc


def gates(c):
    from .routes_r69 import _upstream
    result = {}
    if c.get('gate') or c.get('p61_sha256'):
        _upstream()[0].native()  # JIT or dynamic loading does not belong to a warm request
    if c.get('gate'):
        result['r69-1s'] = read(c['gate'])
    if c.get('p61_sha256'):
        from .p61_timing import prepare
        result['p61-1s'] = prepare(read(Path(c['source_dir'])/'configs'/FIT))
    return result


def encode(host, rgb):
    return host.visual(rgb.resize((host.side, host.side), Image.Resampling.BICUBIC))


def select_slots(host, arm, query, reference, calibration, category):
    name, k = arm['route'], arm['k']
    pair = Routes(query,[] if reference is None else [reference])
    kr = 'full' if arm['kr']==pair.n else arm['kr']
    if name=='r69-1s':
        pair.gate = calibration[name]
    if name not in ('p61-1s','P61-160510','R69-MAD'):
        # A single-image prompt can still consult a normal image while selecting tokens.
        return make_slots(pair,name,k,[kr]) if kr else [pair.route(name,k)]
    support = [route('pool',reference,[],kr)] if kr else []
    if name=='p61-1s':
        from .p61_timing import select
        order, meta = select(pair,k,calibration[name])
    else:
        order, meta = calibration['bank'].select(query,category,name,k)
    keep = sorted(order)
    check(len(keep)==len(set(keep))==k and 0<=keep[0]<=keep[-1]<pair.n, 'invalid route')
    return support + [dict(z=query['z'][keep], idx=torch.tensor(keep,device=host.device,dtype=torch.long),
                          sources=[[i] for i in keep],meta=dict(meta,name=name,hw=list(pair.hw),k=k))]


def decode_position(pos, count):
    """Compressed cache index is independent of the original 3-axis text coordinate."""
    return pos[:, -1:, None]+count


def greedy(host, packed, limit, fixed, clock=None):
    """Fresh dynamic KV on every request. Return a host-visible ID at each step."""
    x, pos = packed[:2]
    out = host.lm(inputs_embeds=x[None], position_ids=pos[:,None], use_cache=True, return_dict=True)
    past = out.past_key_values
    if clock:
        clock.mark('prefill')
    first = host.model.lm_head(out.last_hidden_state[0,-1:])[0].float()
    token = first.argmax()
    ids = [int(token)]
    first_ns = perf_counter_ns()
    if clock:
        clock.mark('head_id')
    while len(ids)<limit and (fixed or ids[-1] not in EOS):
        emb = host.model.get_input_embeddings()(token.view(1,1))
        out = host.lm(inputs_embeds=emb, position_ids=decode_position(pos,len(ids)),
                      past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        token = host.model.lm_head(out.last_hidden_state[0,-1:])[0].float().argmax()
        ids.append(int(token))
    torch.cuda.synchronize()
    last_ns = perf_counter_ns()
    if clock:
        clock.mark('decode')
    response = host.text.tok.decode(ids, skip_special_tokens=True)
    end_ns = perf_counter_ns()
    if clock:
        clock.mark('decoded')
    return first, ids, response, first_ns, last_ns, end_ns, past


def verify_greedy(host, packed, ids, first):
    """Pilot-only independent dense recomputation without KV, outside both timers."""
    x, pos, opts, vis = packed
    baseline = host.logits([packed])[0]
    check(int(baseline.argmax())==ids[0], 'non-KV and KV disagree at first ID')
    maxdiff = float((baseline-first).abs().max())
    check(maxdiff<=.25, 'prefill drift')
    for i, target in enumerate(ids[1:],1):
        z = torch.tensor(ids[:i],device=x.device)
        extended = torch.cat([x,host.model.get_input_embeddings()(z)])
        coords = torch.cat([pos,pos[:,-1:]+torch.arange(1,i+1,device=x.device)],dim=1)
        logits = host.logits([(extended,coords,opts,vis)])[0]
        if int(logits.argmax())!=target:
            values, choices = logits.topk(2)
            raise ValueError(f'decode drift at {i}: cached {target} vs direct {choices.tolist()}, '
                             f'top logits {values.tolist()}, cached-ID direct logit {float(logits[target])}')
    return maxdiff


def finish(arm, slots, packed, generation, prompt, limit, fixed):
    first,ids,text,_,_,_,cache = generation
    x,pos,opts,vis = packed
    expected = len(x)+len(ids)-1
    check(len(cache.key_cache)==len(cache.value_cache)==28 and all(
        k.shape==v.shape==(1,4,expected,128) for k,v in zip(cache.key_cache,cache.value_cache,strict=True)),
        'physical KV length')
    budget = [count for count in (arm['kr'],arm['k']) if count]
    check(len(slots)==len(vis)==len(budget) and [len(s['idx']) for s in slots]==budget
          and [end-start for start,end in vis]==budget
          and pos.shape==(3,len(x)) and bool((pos[:,-1]==pos[0,-1]).all()), 'actual visual budget or position')
    check(torch.isfinite(first).all().item() and 1<=len(ids)<=limit, 'bad logits or length')
    code = prompt['letters'][opts.index(ids[0])] if ids[0] in opts else ''
    stop = 'fixed' if fixed else ('eos' if ids[-1] in EOS else 'limit')
    check((fixed and len(ids)==limit) or (not fixed and not set(ids[:-1]).intersection(EOS)
          and (stop=='eos' or len(ids)==limit)), 'invalid stop')
    info = slot_info(slots)
    return dict(ids=ids, option_ids=opts, options=first[opts].tolist(), text=text, generated=len(ids), stop=stop, pred=code,
                invalid=not code, text_ok=text.strip()==prompt['answer'], positions=tensor_hash(pos),
                layout=info, packed_sha256=tensor_hash(x), input_length=len(x), kv_length=expected,
                kq=arm['k'], kr=arm['kr'], branch=info[-1]['meta'].get('branch','single'))


def upload(source, device):
    return {k:v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k,v in source.items()}


def run_one(host, arm, model, rgb, row, calibration, bank, c, clock=None, trace=None):
    """All per-request data movement, vision, selection, packing and decoding are timed."""
    host.text.encode.cache_clear()
    host.taps = tuple(arm['taps'])
    question = row['questions'][row['field']]
    key, mode = row['support_view_ids'][0], arm['mode']
    fixed = fixed_length(c)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start_cpu = process_time_ns()
    start = perf_counter_ns()
    if clock:
        clock.mark('start')
    if c.get('archive_io'):
        rgb, source = read_query(row)
    if trace is not None or arm.get('tower'):
        query,staged,payload = inspect_query(encode,host,rgb[0],arm,calibration['bank'],
                                             row['category'],bank.stream,trace)
        calibration = dict(calibration,bank=staged)
    else:
        if arm.get('ahead'):
            from .request_legacy import prefetch
            staged, payload = prefetch(calibration['bank'],row['category'],arm['route'],bank.stream)
            calibration = dict(calibration,bank=staged)
        if mode=='prefetch':
            with torch.cuda.stream(bank.stream):
                ref = upload(bank.pinned[key],host.device)
        query = encode(host,rgb[0])
        if clock:
            clock.mark('query_vision')
        if arm.get('ahead'):
            stream = torch.cuda.current_stream()
            stream.wait_stream(bank.stream)
            for tensor in payload.values():
                tensor.record_stream(stream)
    if mode=='prefetch':
        stream = torch.cuda.current_stream()
        stream.wait_stream(bank.stream)
        for v in ref.values():
            if torch.is_tensor(v):
                v.record_stream(stream)
    elif mode=='upload':
        ref = upload(bank.pinned[key],host.device)
    elif mode=='resident' or (mode=='solo' and arm['route']=='wide'):
        ref = bank.resident[key]
    elif mode=='solo':
        ref = None
    else:
        ref = encode(host,rgb[1])
    if clock:
        clock.mark('reference_vision')
    slots = select_slots(host,arm,query,ref,calibration,row['category'])
    if clock:
        clock.mark('route')
    if mode=='solo':
        from .request_legacy import single
        packed = single(host,slots[0],question)
    else:
        packed = host.pack(slots,question,model)
    if clock:
        clock.mark('pack_post')
    generation = greedy(host,packed,c['max_ids'],fixed,clock)
    cpu = process_time_ns()-start_cpu
    peak,reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    record = finish(arm,slots,packed,generation,question,c['max_ids'],fixed)
    if c.get('pilot_fixed'):
        from .request_fixed import verify
        record['decode_audit'] = verify(host,packed,generation,question,record['layout'])
        record['pilot_delta'] = record['decode_audit']['steps'][0]['max_absolute']
    elif c['suite']=='pilot':
        record['pilot_delta'] = verify_greedy(host,packed,generation[1],generation[0])
    transfer = bank.bytes_per_ref if mode in ('upload','prefetch') else 0
    used = int(record['layout'][-1]['meta'].get('bank_bytes',0))
    if arm.get('hot'):
        check(used>0 and transfer==0 and calibration['bank'].resident_category==row['category'],
              'missing resident bank')
    else:
        transfer += used
    if arm.get('ahead'):
        extra = 4608 if (arm['route']=='P61-160510' and record['branch']=='B') else 0
        check(sum(t.nbytes for t in payload.values())+extra==transfer, 'legacy prefetch payload')
    record.update(ttft_ns=generation[3]-start, last_ns=generation[4]-start, elapsed_ns=generation[5]-start,
                  cpu_ns=cpu, peak_bytes=peak, peak_reserved=reserved, baseline_bytes=resident,
                  transfer_bytes=transfer, taps=list(host.taps), side=host.side)
    if c.get('archive_io'):
        verify_query(rgb[0],row)
        record['archive'] = source
    if trace:
        record['transport'] = trace.finish(arm.get('tower',False))
    if clock:
        record['stages'] = clock.read()
    return record
