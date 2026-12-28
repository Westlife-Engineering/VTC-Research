"""Isolated serial B1 requests with natural or controlled decoding and paired quality."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

import torch

from .data import load_image
from .host import tensor_hash
from .request_paths import EOS, StageClock, encode, gates, load_models, run_one
from .request_protocol import fixed_length, read, validate
from .request_stats import summarize
from .score_io import check
from .timing import images, observation
from .timing_panel import arm_order, timing_panel
from .worker import dump, note, put


def finger(x):
    return {k:tensor_hash(v) for k,v in x.items() if torch.is_tensor(v)}


class References:
    """Actual same-query H2D prefetch. No reference look-ahead from a preceding request."""
    def __init__(self, host, rows, arms, out, gpu):
        arms = list(arms)
        modes = {a['mode'] for a in arms}
        if any(a['mode']=='solo' and a['route']=='wide' for a in arms):
            modes.add('resident')
        self.resident = {}
        self.pinned = {}
        self.stream = torch.cuda.Stream() if any(a.get('ahead') for a in arms) else None
        self.bytes_per_ref = 0
        self.hashes = {}
        self.prep = {}
        if not modes.intersection({'upload','prefetch','resident'}):
            return
        taps = {tuple(a['taps']) for a in arms if a['mode'] in ('upload','prefetch','resident')}
        if host.side==448 and taps=={(),(16,)}:
            # One common store. Full controls only index the merger tensor.
            taps = {(16,)}
        if host.side==672:
            # The large-bank selectors need a pooled language reference only in the matched
            # two-image comparison. The same resident h16+merger store supports wide.
            taps = {(16,)}
        check(len(taps)==1, 'different reference fields')
        host.taps = next(iter(taps))
        expected = {}
        for r in rows:
            sid,uri = r['support_view_ids'][0],r['supports'][0]
            check(r['support_role']=='bank' and uri.endswith('#'+r['support_sha256s'][0])
                  and expected.setdefault(sid,uri)==uri, 'reference drift')
        check(len(expected)==len(set(expected.values())), 'ambiguous support')
        self.stream = torch.cuda.Stream()
        before = torch.cuda.memory_allocated()
        times = []
        with (out/'references.jsonl').open('x') as log:
            for i,(sid,uri) in enumerate(expected.items()):
                if i%16==0:
                    observation(gpu,-i)
                rgb = load_image(uri)
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                value = encode(host,rgb)
                if 'resident' in modes:
                    self.resident[sid] = value
                if modes.intersection({'upload','prefetch'}):
                    self.pinned[sid] = {k:v.cpu().pin_memory() if torch.is_tensor(v) else v
                                        for k,v in value.items()}
                torch.cuda.synchronize()
                times.append(time.perf_counter_ns()-begin)
                size = sum(v.nbytes for v in value.values() if torch.is_tensor(v))
                if self.bytes_per_ref:
                    check(size==self.bytes_per_ref,'varying payload')
                self.bytes_per_ref = size
                self.hashes[sid] = finger(value)
                dump(log,dict(sid=sid,size=size,elapsed_ns=times[-1],hashes=self.hashes[sid]))
                del value
        self.prep = dict(n=len(times), total_ns=sum(times), per_ref_bytes=self.bytes_per_ref,
                         pinned=len(self.pinned)*self.bytes_per_ref, resident=len(self.resident)*self.bytes_per_ref,
                         gpu_delta_bytes=torch.cuda.memory_allocated()-before)
        self.audit()

    def audit(self):
        for store in (self.pinned,self.resident):
            if store:
                check({k:finger(v) for k,v in store.items()}==self.hashes,'reference payload changed')
        check(all(t.is_pinned() for item in self.pinned.values() for t in item.values()
                  if torch.is_tensor(t)), 'non-pinned transfer')


def identity(r):
    q = r['questions'][r['field']]
    return dict(group_id=r['group_id'],view=r['view_id'],reference=r['support_view_ids'][0],
                field=r['field'],qid=q['question_id'],answer=q['answer'])


def validate_traces(c, warm, measured, traces):
    arms = c['timing_arms']
    names = [a['name'] for a in arms]
    goal = {a['name']:a for a in arms}
    stable, transport, text_inputs = {}, {}, {}
    count = 0
    for rep in range(-1,c['repeats']):
        for i,row in enumerate(warm if rep<0 else measured):
            base = identity(row)
            for rank,name in enumerate(arm_order(names,i,max(0,rep))):
                x = traces[count]
                count += 1
                arm = goal[name]
                check(all(x[k]==v for k,v in base.items()) and
                      (x['repeat'],x['index'],x['arm'],x['order'])==(rep,i,name,rank), 'trace order')
                check(x['kq']==arm['k'] and x['kr']==arm['kr'] and x['taps']==arm['taps']
                      and x['generated']==len(x['ids']) and x['kv_length']==x['input_length']+len(x['ids'])-1,
                      'wrong shape or KV')
                side = arm.get('grid_side',c['side'])
                check(x.get('side',448)==side and [len(s['idx']) for s in x['layout']]==
                      [length for length in (arm['kr'],arm['k']) if length]
                      and all(s['idx']==sorted(set(s['idx'])) and min(s['idx'])>=0
                              and max(s['idx'])<(side//28)**2 for s in x['layout']), 'layout')
                check(x['layout'][-1]['meta']['name']==arm['route'], 'wrong router')
                letters = row['questions'][row['field']]['letters']
                ids = x['option_ids']
                common = x['input_length']-x['kq']-x['kr'],tuple(ids)
                check(len(ids)==len(letters)==len(x['options'])==len(set(ids))
                      and text_inputs.setdefault((x['qid'],bool(x['kr'])),common)==common, 'different text or menu')
                predicted = letters[ids.index(x['ids'][0])] if x['ids'][0] in ids else ''
                check(predicted==x['pred'] and (not predicted or
                      x['options'][letters.index(predicted)]==max(x['options'])), 'first ID inconsistent')
                check(x['invalid']==(x['pred'] not in row['questions'][row['field']]['letters'])
                      and x['text_ok']==(x['text'].strip()==x['answer']), 'scorer drift')
                stop = 'fixed' if fixed_length(c) else ('eos' if x['ids'][-1] in EOS else 'limit')
                check(0<len(x['ids'])<=c['max_ids'] and x['stop']==stop and
                      (stop=='eos' or len(x['ids'])==c['max_ids']) and
                      (stop=='fixed' or not set(x['ids'][:-1]).intersection(EOS)), 'stop drift')
                signature = tuple(x[k] for k in ('layout','packed_sha256','positions','ids','options','text','pred'))
                check(stable.setdefault((x['qid'],name),signature)==signature, 'unstable output')
                key = x['qid'],side,arm['key'],arm['route'],arm['k'],arm['kr']
                check(transport.setdefault(key,signature)==signature, 'changed output after transport')
    check(count==len(traces), 'request count')
    return [x for x in traces if x['repeat']>=0]


@torch.no_grad()
def measure(host, rows, c, out, start):
    names = validate(c)
    warm, measured, panel_sha = timing_panel()
    warm, measured = warm[:c['warm']], measured[:c['measured']]
    available = {r['view_id']:r for r in rows}
    check(len(available)==len(rows)==384 and all(
        all(available[r['view_id']][key]==r[key] for key in ('image','supports','support_view_ids','questions'))
        for r in warm+measured), 'row drift')
    check(tuple(host.model.generation_config.eos_token_id)==EOS, 'generation config')
    models, desc = load_models(host,c)
    calibration = gates(c)
    gpu = read(out/'request.json')['gpu']
    check(gpu in (2,3,4,5,6,7), 'GPU scope')
    observation(gpu,-1)
    cases = {a['name']:a for a in c['timing_arms']}
    if 'bank_parent' in c:
        from .request_legacy import prepare
        calibration['bank'] = prepare(host,rows,c,out)
    from .request_legacy import alternate
    by_side = {}
    for arm in cases.values():
        by_side.setdefault(arm.get('grid_side',host.side),[]).append(arm)
    hosts,banks = {},{}
    for side,arms in by_side.items():
        hosts[side] = alternate(host,side)
        folder = out if len(by_side)==1 else out/str(side)
        folder.mkdir(exist_ok=True)
        banks[side] = References(hosts[side],warm+measured,arms,folder,gpu)
    clock = StageClock() if c['suite']=='stages' else None
    trace = None
    if c.get('transfer_probe'):
        from .request_transport import TransferTrace
        trace = TransferTrace()
    put(out,'timing_inputs.json',dict(models=desc,arms=names,selection=panel_sha,gpu=gpu,eos=EOS,
        cpu=sorted(os.sched_getaffinity(0)), visible=os.environ['CUDA_VISIBLE_DEVICES'],
        active_pid=os.getpid(), source=c['source_hash'], reference_build={str(k):v.prep for k,v in banks.items()},
        torch_version=str(torch.__version__),clock='perf_counter_ns',cpu_clock='process_time_ns'))
    count = 0
    product_loads = []
    with (out/'measurements.jsonl').open('x') as raw, (out/'device.jsonl').open('x') as log:
        for rep in range(-1,c['repeats']):
            for i,r in enumerate(warm if rep<0 else measured):
                if i%16==0:
                    dump(log,observation(gpu,count))
                    raw.flush()
                    log.flush()
                    note(processed=count,repeat=rep,elapsed=time.monotonic()-start)
                if time.monotonic()-start>c['soft_limit']:
                    return dict(complete=False,processed=count)
                rgb = None if c.get('archive_io') else images(r)
                context = calibration
                if c.get('product_held'):
                    from .request_legacy import current_product
                    resident, cost = current_product(calibration['bank'],r['category'])
                    context = dict(calibration,bank=resident)
                    product_loads.append(dict(repeat=rep,index=i,category=r['category'],**cost))
                    del resident
                for rank,name in enumerate(arm_order(names,i,max(0,rep))):
                    arm = cases[name]
                    model = models[arm['key']]
                    side = arm.get('grid_side',host.side)
                    runner = hosts[side]
                    with clock.hooks(runner,model) if clock else nullcontext():
                        x = run_one(runner,arm,model,rgb,r,context,banks[side],c,clock,trace)
                    dump(raw,dict(**x,**identity(r),arm=name,repeat=rep,index=i,order=rank))
                    count += int(rep>=0)
                del context
        dump(log,observation(gpu,count))
    if product_loads:
        put(out,'product_loads.json',product_loads)
    check(not host.hits and not host.writes, 'unexpected disk feature cache')
    for bank in banks.values():
        bank.audit()
    with (out/'measurements.jsonl').open() as f:
        records = validate_traces(c,warm,measured,list(map(json.loads,f)))
    check(len(records)==count, 'length')
    report = summarize(records,names,len(measured),c['repeats'],draws=32 if c['suite']=='pilot' else 2000)
    put(out,'latency.json',report)
    return dict(complete=True,processed=count,warm_samples=len(names)*len(warm),
                total_peak=max(r['peak_bytes'] for r in report['summary']),
                metrics=[] if c['suite'] in ('pilot','stages','overlap') else [
                    dict(name=metric,value=r[metric],task='latency',arm=r['arm'],split='dev1+dev2',
                         source='latency.json',unit='ms') for r in report['summary']
                    for metric in ('ttft_p50_ms','ttft_p95_ms','e2e_p50_ms','e2e_p95_ms')])
