"""One bounded train64 / pilot48 pass. Smoke weights are never accepted as formal parents."""
import copy
import gzip
from collections import Counter
import torch
import numpy as np

import engine as e
from engine import check, sync, tensor_hash, log, write, event, SINGLES, memory
import inference as inf
from inference import Arm
import routing


def branches(host, rows, out):
    # Encode the train prefix once. Distinguish cold cache building from optimization.
    bank = e.Bank(host,rows,2)
    start = sync()
    for r in rows:
        e.query(host,r)
    write(out/'train-cache.json',dict(seconds=sync()-start,n=len(rows),bank=bank.summary,references=bank.log))
    base = e.Branch().to(host.device)
    base_stats = e.fit(host, rows, bank, out/'smoke-full', base, mode='full', which='', k=256, must_hit=True)
    variants = [Arm('full',base,256,'full','')]
    for k in (16,64):
        p2 = e.Branch(head='p2').to(host.device)
        p2.adapter.load_state_dict(base.adapter.state_dict())
        zero = copy.deepcopy(p2).eval().requires_grad_(False)
        cont = copy.deepcopy(base).requires_grad_(True)
        h = e.fit(host, rows, bank, out/f'smoke-p2-{k}', p2, k=k, only_head=True, must_hit=True)
        c = e.fit(host, rows, bank, out/f'smoke-cont-{k}', cont, k=k, must_hit=True)
        check(h['adapter_in']==c['adapter_in']==base_stats['adapter_out'], 'T1 mismatch')
        for x,y in zip(e.lines(out/f'smoke-p2-{k}/inputs.jsonl'), e.lines(out/f'smoke-cont-{k}/inputs.jsonl'), strict=True):
            check(x['idx']==y['idx'] and x['raw']==y['raw'], 'training selection changed')
        variants += [Arm(f'{k}.A',base,k,which='A'),Arm(f'{k}.AB',base,k),
                     Arm(f'{k}.mixed',base,k,'mixed'),Arm(f'{k}.r2',base,k,'r2'),
                     Arm(f'{k}.shift',base,k,position='shift'),Arm(f'{k}.scale',base,k,position='scale'),
                     Arm(f'{k}.zero',zero,k),Arm(f'{k}.p2',p2,k),Arm(f'{k}.cont',cont,k)]
    return variants


@torch.no_grad()
def audit_routes(host, feat, r, bank):
    originals = [{k:(v.to(host.device) if torch.is_tensor(v) else v) for k,v in bank.orig[vid].items()}
                 for _,vid,_ in r['refs']]
    check(feat['z'].shape==(256,3584) and feat['h16'].shape==(256,4,1280), 'taps')
    a, refs, _ = bank.get(r,'AB')
    q = routing.prepare(feat['h16'])
    info = {}
    for count in (1,2):
        parent = e.Routes(feat,originals[:count])
        wide = routing.score(q,refs[:count],'wide')
        check(wide.tolist()==parent.wide, 'per-cell Wide drift from E001')
        for k in (16,64,256):
            index = routing.select(wide,k)
            original = parent.route('wide',k)
            check(torch.equal(index,original['idx']) and torch.equal(feat['z'][index],original['z']), 'E001 Wide vectors')
            if k==256:
                check(torch.equal(feat['z'][index], feat['z']), 'full K')
        info[str(count)] = tensor_hash(wide)
    comparisons = {}
    for mode in ('wide','mixed','r2'):
        single = routing.score(q,refs[:1],mode)
        both = routing.score(q,refs,mode)
        check(torch.equal(single,routing.score(q,refs[:1]*2,mode)) and
              torch.equal(both,routing.score(q,refs[::-1],mode)), 'support invariance')
        comparisons[mode] = both
    check(torch.equal(comparisons['wide'],routing.score(q,refs,'r2',weight=0)) and
          torch.all(comparisons['mixed']<=comparisons['wide']), 'mixture ordering/zero weight')
    check(torch.equal(a['z'],e.pooled(originals[0])['z']), 'A drift')
    return info


@torch.no_grad()
def first_layer(host, arm, r, bank):
    """Check the actual decoder entry against the original two-slot packing, outside timing."""
    a, refs, ids = bank.get(r,arm.which)
    feat = e.query(host,r)
    raw, scores = e.routed(feat,refs,ids,arm.mode,arm.k)
    z, adapted, hint = arm.net.apply_slot(raw,e.seed_for(r))
    question = r['questions']['vis']
    packed = arm.net.pack(host,a,z,question,arm.position,e.seed_for(r))
    x,p,opts,vis = packed
    inf.check_positions(host,r,'vis',arm,packed,a,raw)
    capture = {}
    def hook(module,args,kwargs):
        capture['x'] = args[0].detach().clone()
        capture['p'] = kwargs['position_ids'].detach().clone()
    handle = host.lm.layers[0].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        out = host.logits([packed])[0]
    finally:
        handle.remove()
    check(torch.equal(capture['x'][0], x) and torch.equal(capture['p'][:,0],p), 'first-layer input mismatch')
    check(torch.equal(x[slice(*vis[1])],z['z']), 'query span mismatch')
    parent = host.pack([a,raw],question,arm.net.adapter)
    if arm.position=='p0' and (not arm.net.kind or arm.name.endswith('.zero')):
        check(torch.equal(parent[0],x) and torch.equal(parent[1],p),'parent slot drift')
    return dict(arm=arm.name, first=tensor_hash(capture['x']),positions=tensor_hash(p),shape=list(x.shape),
                query_z=tensor_hash(feat['z']),h16=tensor_hash(feat['h16']),raw=tensor_hash(raw['z']),
                post_adapter=tensor_hash(adapted),post_position=tensor_hash(z['z']),llm_a=tensor_hash(a['z']),
                first_id=int(out.argmax().item()),spans=vis)


@torch.no_grad()
def evaluate(host, rows, arms, out):
    bank = e.Bank(host,rows,2,cold=True,audit=True)
    write(out/'bank.json',dict(**bank.summary,references=bank.log))
    baseline = [first_layer(host,arm,rows[0],bank) for arm in arms]
    write(out/'first-layer.json',baseline)
    start = sync()
    eq, cases, offset = [], 0, 0
    with (out/'pred.jsonl').open('x') as predictions, gzip.open(out/'layouts.jsonl.gz','xt',compresslevel=1) as layouts, \
            (out/'vocab.bf16').open('xb') as vocab, (out/'pilot-timing.jsonl').open('x') as times:
        for i,r in enumerate(rows):
            rgb = e.data.load_image(r['image'])
            variants = arms[i%len(arms):]+arms[:i%len(arms)]
            fields = SINGLES[i%3:]+SINGLES[:i%3]
            locks, results, zero, meta = {}, {}, {}, {}
            for arm in variants:
                torch.cuda.reset_peak_memory_stats()
                def lock(raw):
                    if arm.mode=='wide' and arm.which=='AB':
                        fixed = locks.setdefault(arm.k,raw)
                        # Keep the intervention on exactly the same content.
                        if raw is not fixed:
                            pending.append((raw,fixed))
                        return fixed
                    return raw
                pending = []
                res,details,durations = inf.serial(host,rgb,r,arm,bank,fields,precomputed=lock)
                peak = memory()
                for proposed,fixed in pending:
                    check(all(torch.equal(proposed[key],fixed[key]) for key in ('z','idx')), 'locked selection drift')
                a,refs,ids,feat,raw,scores,slot,pre,hint = details
                if not results:
                    proof = audit_routes(host,feat,r,bank)
                    meta['h16'],meta['z'] = tensor_hash(feat['h16']),tensor_hash(feat['z'])
                check(tensor_hash(feat['h16'])==meta['h16'] and tensor_hash(feat['z'])==meta['z'], 'visual drift')
                item = inf.metadata(r,arm,ids,raw,slot,pre,hint,scores)
                item.update(meta)
                if scores is not None:
                    item['scores'] = scores.tolist()
                if arm.mode=='wide':
                    check(item['score_sha']==proof[str(len(refs))], 'score and E001 oracle')
                layout_id = f'{i}-{arm.name}'
                results[arm.name] = {}
                item['positions'] = {}
                for f in SINGLES:
                    packed,logits,token = res[f]
                    coord = inf.check_positions(host,r,f,arm,packed,a,raw)
                    item['positions'][f] = coord.tolist()
                    if arm.position == 'scale':
                        item['collisions'] = e.pos.collision_stats(coord,packed[3][-1][0],arm.k)
                    rec = inf.ask(host,r,f,arm,packed,logits,token,layout_id)
                    cpu = logits.cpu()
                    check(int(cpu.argmax()) == token, 'CPU vs CUDA greedy')
                    raw_bf = cpu.bfloat16()
                    check(torch.equal(cpu,raw_bf.float()), 'non-BF16 vocabulary')
                    raw_bf.view(torch.int16).numpy().tofile(vocab)
                    rec.update(vocab_offset=offset,vocab_size=len(cpu))
                    offset += len(cpu)*2
                    results[arm.name][f] = rec
                    if arm.name.endswith(('.AB','.zero')):
                        zero[arm.name,f]=(cpu,tensor_hash(packed[0]),rec['positions'],rec['first_id'])
                log(layouts,layout_id=layout_id,**item)
                log(times,i=i,arm=arm.name,field=fields[0],online_ms=durations[0],
                    three_ms=sum(durations),durations=durations,length=len(res[fields[0]][0][0]),mem=peak)
                cases += 1
            for k in (16,64):
                for f in SINGLES:
                    a,b = zero[f'{k}.AB',f], zero[f'{k}.zero',f]
                    eq.append(dict(i=i,k=k,field=f,max_diff=(a[0]-b[0]).abs().max().item(),
                                   x_same=a[1]==b[1],p_same=a[2]==b[2],flip=a[3]!=b[3]))
            for arm in arms:
                for f in SINGLES:
                    log(predictions,**results[arm.name][f])
            if i%4==3:
                predictions.flush()
                times.flush()
                event('pilot_inference',objects=i+1,seconds=sync()-start)
    eval_s = sync()-start
    write(out/'zero-check.json',eq)
    check(all(x['max_diff']==0 and x['x_same'] and x['p_same'] and not x['flip'] for x in eq),'zero head')
    check(cases==48*19 and offset==(out/'vocab.bf16').stat().st_size,'evidence count')
    accepted = inf.validate_scores(out/'pred.jsonl','pilot48',[a.name for a in arms])
    write(out/'scores.json',accepted)
    return dict(layouts=cases,questions=cases*3,seconds=eval_s,zero_checks=len(eq),bank=bank.summary)


def main(host,job,out):
    train = e.panel('train64')
    dev = e.panel('pilot48')
    check(not set(r['group_id'] for r in train)&set(r['group_id'] for r in dev), 'group overlap')
    check(len(train)==64 and Counter(r['visibility'] for r in dev)==dict(visible=24,normal=12,invisible=12),
          'pilot strata')
    arms = branches(host,train,out)
    initial = [a.spec() for a in arms]
    write(out/'arms.json',initial)
    torch.cuda.empty_cache()
    result = evaluate(host,dev,arms,out)
    check(initial==[a.spec() for a in arms],'inference mutation')
    return result


if __name__=='__main__':
    e.run(main)
