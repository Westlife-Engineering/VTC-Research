"""B1 RGB-to-first-greedy-ID measurements. Separate process for instrumented stages."""
from collections import Counter
from contextlib import ExitStack
from time import perf_counter_ns
import torch

import engine as e
from engine import check, event, write, sync, log, SINGLES
import study
import routing

STAGES = ('preprocess','vision','reference','match','select','adapter','hint','pack','position','prefill','head','first')


def schedule(rows):
    # Two visible, one normal and one invisible object per group. Each layer rotates all three prompts.
    parts = {}
    for state,n in [('visible',96),('normal',48),('invisible',48)]:
        ordered = sorted((r for r in rows if r['visibility']==state),key=lambda r:e.sha('42/'+r['group_id']))
        check(len(ordered)==n,'wrong stratum')
        parts[state] = [(r,SINGLES[i%3]) for i,r in enumerate(ordered)]
    result = []
    for i in range(48):
        result += [parts['normal'][i],parts['visible'][2*i],parts['invisible'][i],parts['visible'][2*i+1]]
    check(Counter(q for r,q in result)=={f:64 for f in SINGLES},'timing field balance')
    return result


class Segments:
    """Record stream events and wall stamps on one device, with synchronization only at endpoints."""
    def __init__(self):
        self.stream = torch.cuda.current_stream()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)]
        for event in self.events:
            event.record(self.stream)

    def reset(self):
        self.times = []
        self.mark('start')

    def mark(self,name):
        i = len(self.times)
        check(name == ('start',*STAGES)[i], 'unexpected stage '+name)
        now = perf_counter_ns()
        self.events[i].record(self.stream)
        self.times.append(now)

    def finish(self,start,end):
        check(len(self.times)==len(self.events) and torch.cuda.current_stream()==self.stream,'event count/stream')
        wall = [(b-a)/1e6 for a,b in zip(self.times,self.times[1:])]
        device = [a.elapsed_time(b) for a,b in zip(self.events,self.events[1:])]
        span = self.events[0].elapsed_time(self.events[-1])
        check(abs(span-sum(device))<.005 and min(wall)>=0 and min(device)>=0, 'nonadditive events')
        return dict(host_ms=dict(zip(STAGES,wall)), stream_ms=dict(zip(STAGES,device)),
                    lead_ms=(self.times[0]-start)/1e6, fence_ms=(end-self.times[-1])/1e6,
                    span_ms=span, event_start_ns=self.times[0])


def move(ref, a, device):
    copied = routing.Prepared(*(v.to(device) if v is not None else None
                                for v in (ref.blocks, ref.relations, ref.mask))) if ref is not None else None
    return copied, {k:t.to(device) for k,t in a.items()} if a is not None else None


def uses_relations(arm):
    return ((arm.mode == 'r2' and arm.weight > 0) or arm.mode.startswith('r2_shuffle_s') or arm.mode in ('r2_shuffle','r3_r2','r3_r2_center','r2_mean','r4_r2','r4_r2_project'))


def reference_ids(row, arm):
    return [row['refs'][ord(c)-65][1] for c in arm.which]


def reference_bytes(ref, a):
    sizes = routing.cache_bytes(ref) if ref is not None else dict(blocks=0, relations=0, mask=0, total=0)
    a_bytes = sum(t.numel()*t.element_size() for t in a.values()) if a is not None else 0
    return dict(blocks=sizes['blocks'], relations=sizes['relations'], mask=sizes['mask'], a=a_bytes,
                total=sizes['total']+a_bytes)


@torch.no_grad()
def build_bank(host, rows, arms, policy):
    sources, first, matched, related = {}, set(), set(), set()
    for row in rows:
        first.update(row['support_view_ids'])
        for arm in arms:
            ids = reference_ids(row, arm)
            matched.update(ids)
            if uses_relations(arm):
                related.update(ids)
        for uri, vid, sha in row['refs']:
            check(sources.setdefault(vid, (uri, sha)) == (uri, sha), 'reference source drift')
    table, logs = {}, []
    storage = 'cpu' if policy == 'upload' else str(host.device)
    torch.cuda.reset_peak_memory_stats()
    begin = sync()
    for vid in sorted(first | matched):
        uri, sha = sources[vid]
        t0 = sync()
        rgb = e.data.load_image(uri)
        t1 = sync()
        feat = e.online(host, rgb)
        t2 = sync()
        a = e.pooled(feat) if vid in first else None
        t3 = sync()
        ref = routing.prepare(feat['h16'], relations=vid in related) if vid in matched else None
        t4 = sync()
        table[vid] = move(ref, a, storage)
        t5 = sync()
        sizes = reference_bytes(ref, a)
        logs.append(dict(view=vid, sha=sha, load_s=t1-t0, vision_or_cache_s=t2-t1, pool_s=t3-t2,
                         prep_s=t4-t3, store_s=t5-t4, cache={k:sizes[k] for k in ('blocks','relations','mask')},
                         a_bytes=sizes['a'], bytes=sizes['total']))
        del feat, ref, a, rgb
    summary = dict(policy=policy, storage=storage, count=len(table), a_count=len(first), wall_s=sync()-begin,
                   mem=e.memory(), bytes=sum(v['bytes'] for v in logs), references=logs)
    return table, summary


def reference(host,bank,r,arm,policy,sources):
    ids = reference_ids(r, arm)
    first = r['support_view_ids'][0]
    related = uses_relations(arm)
    entries = {}
    for vid in dict.fromkeys([first]+ids):
        if policy=='cold':
            features = e.online(host,sources[vid])
            prepared = routing.prepare(features['h16'],relations=related) if vid in ids else None
            entries[vid] = prepared, e.pooled(features) if vid==first else None
            del features
        else:
            ref, a = bank[vid]
            if vid not in ids:
                ref = None
            elif not related and ref.relations is not None:
                ref = routing.Prepared(ref.blocks, None, None)
            a = a if vid==first else None
            entries[vid] = move(ref, a, host.device) if policy=='upload' else (ref, a)
    return entries[first][1],[entries[vid][0] for vid in ids],ids,entries


@torch.no_grad()
def one(host, rgb, row, field, arm, bank, policy, sources, stages):
    host.text.encode.cache_clear()
    q = row['questions'][field]
    seed = e.seed_for(row)
    # Observers are installed only in the isolated decomposition process.
    with ExitStack() as stack:
        if stages is not None:
            stack.callback(host.vi.register_forward_pre_hook(lambda m,a: stages.mark('preprocess')).remove)
            stack.callback(host.lm.register_forward_hook(lambda m,a,y: stages.mark('prefill')).remove)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = perf_counter_ns()
        if stages: stages.reset()
        feat = e.online(host,rgb)
        if stages: stages.mark('vision')
        a,refs,ids,references = reference(host,bank,row,arm,policy,sources)
        if stages: stages.mark('reference')
        if arm.mode=='full':
            if stages: stages.mark('match')
            idx = torch.arange(256,device=host.device)
            raw = dict(z=feat['z'],idx=idx)
        else:
            prepared = routing.prepare(feat['h16'],relations=uses_relations(arm))
            scores = e.match(prepared,refs,ids,arm.mode,weight=arm.weight,head=arm.router_head,k=arm.k)
            if stages: stages.mark('match')
            idx = routing.select(scores,arm.k)
            raw = dict(z=feat['z'].index_select(0,idx),idx=idx)
        if stages: stages.mark('select')
        net = arm.for_field(field) if getattr(arm,'detail_net',None) is not None else arm.net
        adapted = net.adapter(raw['z']) if net.adapter is not None else raw['z']
        if stages: stages.mark('adapter')
        if net.kind=='p5':
            content = net.head(adapted,idx,scores,seed=seed,**arm.controls)
        else:
            content = net.head(adapted,idx,seed=seed,**arm.controls) if net.kind in ('p2','p3') else adapted
        if stages: stages.mark('hint')
        x,p,opts,vis = host.pack([a,dict(z=content,idx=idx)],q)
        if stages: stages.mark('pack')
        if net.kind=='p4':
            offsets=net.head(idx,seed=seed)
            if arm.controls:
                check(arm.controls=={'output_mode':'zero'},'unexpected rotary intervention')
                offsets=torch.zeros_like(offsets)
            p=e.pos.with_offsets(p,vis[1][0],offsets)
        elif arm.position!='p0':
            p=e.pos.intervene(p,vis[1][0],idx,arm.position,seed=seed)
        if stages: stages.mark('position')
        logits = host.logits([(x,p,opts,vis)])[0]
        if stages: stages.mark('head')
        first = int(logits.argmax().item())
        if stages: stages.mark('first')
        torch.cuda.synchronize()
        end = perf_counter_ns()
        peak = e.memory()
    breakdown = stages.finish(start,end) if stages else None
    check(len(vis)==2 and [j-i for i,j in vis]==[16,arm.k] and torch.isfinite(logits).all(), 'timing output')
    check(torch.equal(x[slice(*vis[0])],a['z']), 'packed A drift')
    sizes = Counter()
    for ref, pooled in references.values():
        sizes.update(reference_bytes(ref, pooled))
    pred = host.text.tok.decode([first])
    values = logits[opts].tolist()
    if pred in q['letters']:
        idx_choice = q['letters'].index(pred)
        check(first == opts[idx_choice] and values[idx_choice] == max(values), 'greedy candidate mismatch')
    return dict(name=arm.name,view_id=row['view_id'],group_id=row['group_id'],question_id=q['question_id'],
                field=field,visibility=row['visibility'],arm=arm.name,ms=(end-start)/1e6,breakdown=breakdown,base=base,mem=peak,
                t0=start,first_id=first,pred=pred,logits=values,target=q['target'],
                option_order=[q['option_ids'][c] for c in q['letters']],option_token_ids=opts,
                answer=q['option_ids'].get(pred),prompt_sha256=e.sha(q['prompt']),
                length=len(x),generated=1,kq=arm.k,kr=[16],router_support_ids=ids,llm_support_ids=row['support_view_ids'],
                idx=idx.tolist(),positions=e.tensor_hash(p),x=e.tensor_hash(x),raw=e.tensor_hash(raw['z']),
                a_sha256=e.tensor_hash(a['z']),reference_bytes=dict(sizes))


def main(host, job, out):
    policy = job['policy']
    instrument = job['stages']
    check(policy in ('resident','upload','cold') and isinstance(instrument,bool), 'timing policy or stage observer')
    check(not instrument or policy=='resident','stage observer isolation')
    arms = study.build_arms(job['arms'],host.device)
    check(all(a.mode in ('full','wide','r2','mixed','average','global','r2_mean',
                         'r3_wide','r3_r2','r3_r2_center','r4_r2','r4_wide','r4_r2_project','r4_wide_project') for a in arms), 'timing mode')
    check(all((a.which=='' and a.k==256) if a.mode=='full' else
              (a.which in ('A','B','AB','AA','BA','ABCD') and a.k in (16,64)) for a in arms), 'timing supports or budget')
    four=any(a.which=='ABCD' for a in arms)
    dev = e.panel('dev1',four=four)
    warm = e.panel('train64')[:16]
    if four:
        import warm_refs
        warm = warm_refs.extend(warm)
    timing_rows = schedule(dev)
    stages = Segments() if instrument else None
    repeats = 3 if not instrument and policy=='resident' else 1
    bank = None
    if policy in ('resident','upload'):
        bank, summary = build_bank(host,warm+dev,arms,policy)
        torch.cuda.empty_cache()
        write(out/'bank.json',summary)
    write(out/'arms.json',[a.spec() for a in arms])
    start = sync()
    count = 0
    seen = {}
    with (out/'requests.jsonl').open('x') as f, (out/'warmup.jsonl').open('x') as wf:
        for round_id in range(-1,repeats):
            panel = [(r,SINGLES[i%3]) for i,r in enumerate(warm)] if round_id<0 else timing_rows
            for i,(r,question) in enumerate(panel):
                rgb = e.data.load_image(r['image'])
                sources = {vid:e.data.load_image(uri) for uri,vid,h in r['refs']} if policy=='cold' else {}
                rotated = (i+round_id+1)%len(arms)
                order = arms[rotated:]+arms[:rotated]
                for j,arm in enumerate(order):
                    record = one(host,rgb,r,question,arm,bank,policy,sources,stages)
                    log(wf if round_id<0 else f, round=round_id, i=i, order=j, **record)
                    if round_id>=0:
                        ident = arm.name,r['group_id']
                        match = tuple(record[k] for k in ('question_id','first_id','logits','x','positions','idx','a_sha256'))
                        check(seen.setdefault(ident,match)==match, 'same-request replay')
                        count += 1
                if (i+1)%16==0:
                    wf.flush()
                    f.flush()
                    event('timing',round=round_id,objects=i+1,count=count,elapsed=sync()-start)
    check(count==len(arms)*192*repeats and len(seen)==len(arms)*192,'requests')
    return dict(repeats=repeats,requests=count,elapsed_s=sync()-start,arms=len(arms),
                warmup=16*len(arms),policy=policy,stages=instrument)


if __name__=='__main__':
    e.run(main)
