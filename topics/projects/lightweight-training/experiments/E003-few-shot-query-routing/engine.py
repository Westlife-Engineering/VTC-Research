"""Shared E003 runner. Only the inspection image is adapted. The LLM always has two image slots."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter as clock
import json
import os
import sys
import time

import torch
import numpy as np
from PIL import Image
from lt import data, score_io
from lt.host import Host, Adapter, tensor_hash
from lt.locks import ROOT, digest, disk
from lt.routes import route, Routes
from lt.worker import SINGLES, seed_all, task_ce, optimizer
from gpu_guard import check, devices, event
from dispatch import write
import routing
import position_extra as pos

MAN = ROOT/'manifests'
TRAIN = 'a2_stratified_3072'
LOCK = {TRAIN:'a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1',
        'dev1':'688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc',
        'dev2':'b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6',
        'train64':'6dfe78189b1ec60b9c98d8b7b16e3c0a1cdb5f5b5ee17311b3dde917b9f1e240',
        'pilot48':'777526b9e979850cd590e0d5bc96252f40c37f6c62680a881c0d1b86c438a267'}
SEED = 42


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def log(f, **record):
    print(json.dumps(record, separators=(',', ':'), allow_nan=False), file=f)


def sha(s):
    return sha256(s.encode()).hexdigest()


def weights(module):
    h = sha256()
    for k, t in module.state_dict().items():
        h.update(k.encode())
        h.update(bytes.fromhex(tensor_hash(t.reshape(-1))))
    return h.hexdigest()


def seed_for(row):
    return int(sha('42/'+row['group_id'])[:8], 16)


def file_names(name, seed=42, four=False):
    stem = name + (f'-seed{seed}' if seed != 42 or four else '')
    pair = [name+'.jsonl', stem+'-main.jsonl', stem+'-router.jsonl']
    return pair + ([stem+'-4shot-router.jsonl'] if four else [])


def panel(name, seed=42, four=False):
    f = [MAN/s for s in file_names(name, seed, four)]
    check(digest(f[0]) == LOCK[name], 'wrong parent panel')
    locked = read(ROOT/'data-prep/manifest-lock.json')
    refs = locked['files'] if seed==42 and not four else locked['four_shot'][name+f'-seed{seed}']['files']
    for part in f[1:]:
        check(digest(part)==refs[part.name]['sha256'],f'changed input panel {part}')
    original = data.load_rows(f[0])
    rows, q, meta = score_io.load_manifest(f[1], SINGLES, [], shot=1)
    check(len(q) == 3*len(original) and meta['groups'] == len(original), 'panel questions')
    extra = {r['group_id']:r for r in lines(f[3])} if four else {}
    for base, row, r in zip(original, rows, lines(f[2]), strict=True):
        check(all(row[k] == base[k] for k in ('group_id','view_id','image','image_sha256',
                                               'questions','camera','visibility','category')), 'panel drift')
        check(all(row[k] == r[k] for k in ('group_id','view_id','category','camera','seed')) and
              r['seed'] == seed and r['llm_support_ids'] == row['support_view_ids'] ==
              r['router_support_ids'][:1] and len(r['router_support_ids']) == 2, 'A link')
        if seed == 42:
            check(r['router_support_ids'] == base['support_view_ids'] and
                  r['router_support_uris'] == base['supports'], 'reference identity')
        if row['group_id'] in extra:
            big = extra[row['group_id']]
            for key in ('router_support_ids','router_support_uris','router_support_sha256s','router_support_group_ids'):
                check(big[key][:2] == r[key] and len(set(big[key])) == 4, 'four-shot prefix')
            r = big
        check(r['router_support_uris'][0] == row['supports'][0] and
              r['router_support_group_ids'][0] == row['support_group_ids'][0] and
              row['group_id'] not in r['router_support_group_ids'], 'support overlap')
        row['refs'] = list(zip(r['router_support_uris'], r['router_support_ids'],
                               r['router_support_sha256s'], strict=True))
        check(all(uri.endswith('#'+hash_) for uri, _, hash_ in row['refs']), 'unsupported SHA')
    return rows


def memory():
    return dict(allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


def sync():
    torch.cuda.synchronize()
    return clock()


def run(main):
    t = clock()
    out = Path(sys.argv[1])
    cfg = read(out/'resolved.json')
    try:
        check(__debug__ and digest(out.parent/'config.json') == cfg['parent_config'], 'config')
        meta = read(out.parent/'config.json')
        check(digest(out.parent/'source.json') == meta['source_sha'], 'snapshot')
        for file, expected in read(out.parent/'source.json').items():
            check(digest(Path(meta['source'])/file) == expected, f'source changed {file}')
        for file, expected in meta['manifests'].items():
            check(digest(MAN/file) == expected, f'input changed {file}')
        check(os.environ['CUDA_VISIBLE_DEVICES'] == cfg['uuid'] and torch.cuda.device_count() == 1,
              'GPU mapping')
        torch.use_deterministic_algorithms(True)
        seed_all(SEED)
        # cuda.init alone may leave the primary context unmaterialized on this driver.
        torch.zeros(1, device='cuda')
        sync()
        for _ in range(15):
            device = devices()[cfg['gpu']]
            if device['pids']:
                break
            time.sleep(.1)
        check(device['pids'] == [os.getpid()] and device['uuid'] == cfg['uuid'], f'device conflict: {device}')
        event('exclusive', **device)
        t1 = sync()
        host = Host()
        t2 = sync()
        version = [p._version for p in host.model.parameters()]
        write(out/'host.json', dict(startup=t1-t, model_s=t2-t1, bytes=memory(), device=device,
              qwen=host.lock, torch=str(torch.__version__), cuda=torch.version.cuda, bf16=True,
              attention='SDPA', side=448, taps=[16], trainable_backbone=0, model_versions=version))
        result = main(host, cfg['job'], out)
        check(all(not p.requires_grad and p.grad is None for p in host.model.parameters()) and
              [p._version for p in host.model.parameters()] == version, 'backbone changed')
        result.update(wall_s=sync()-t, cache_hits=host.hits, cache_writes=host.writes,
                      model_load_s=t2-t1, finished=time.time(), device_end=devices()[cfg['gpu']])
        check(result['device_end']['pids'] == [os.getpid()], 'device no longer exclusive')
        write(out/'done.json', result)
        event('worker_ok', wall_s=result['wall_s'])
    except BaseException as e:
        write(out/'error.json', dict(type=type(e).__name__, message=str(e), elapsed_s=clock()-t,
                                     memory=memory() if torch.cuda.is_initialized() else None))
        raise


def pooled(feat):
    return {k:v for k,v in route('pool', feat, [], 16).items() if k in ('z','idx')}


def query(host, row, must_hit=False):
    return host.features(row['image'], row['view_id'], row['image_sha256'], must_hit=must_hit)


def online(host, rgb):
    return host.visual(rgb.resize((448,448), Image.Resampling.BICUBIC))


def make_ref(feat, with_a):
    prep = routing.prepare(feat['h16'])
    return (prep, pooled(feat) if with_a else None)


class Bank:
    """Dictionary keyed by immutable camera view, independent of question/adapter/route."""
    def __init__(self, host, rows, count, *, cold=False, audit=False, only_a=False):
        self.table, self.orig = {}, {}
        refs = {ref[1]:ref for r in rows for ref in r['refs'][:count]}
        first = {r['refs'][0][1] for r in rows}
        self.log = []
        torch.cuda.reset_peak_memory_stats()
        begin = sync()
        for vid, (uri, _, h) in refs.items():
            t = sync()
            if cold:
                rgb = data.load_image(uri)
                t1 = sync()
                f = online(host, rgb)
            else:
                t1 = t
                f = host.features(uri, vid, h)
            t2 = sync()
            a = pooled(f) if vid in first else None
            t3 = sync()
            pre = None if only_a else routing.prepare(f['h16'])
            self.table[vid] = (pre, a)
            t4 = sync()
            if audit:
                self.orig[vid] = {k:(v.cpu() if torch.is_tensor(v) else v) for k,v in f.items()}
            self.log.append(dict(view=vid,sha=h,load_s=t1-t,vision_or_cache_s=t2-t1,pool_s=t3-t2,
                                 prep_s=t4-t3,cache={} if only_a else routing.cache_bytes(pre),
                                 a_bytes=sum(v.numel()*v.element_size() for v in a.values()) if a else 0))
        self.summary = dict(cold=cold, count=len(refs), a_count=len(first), wall_s=sync()-begin,
                            mem=memory(), bytes=sum(v['cache'].get('total',0)+v['a_bytes'] for v in self.log))
        event('bank', **self.summary)

    def get(self, row, which):
        links = row['refs']
        a = self.table[links[0][1]][1]
        ids = [links[ord(c)-65][1] for c in which]
        return a, [self.table[vid][0] for vid in ids], ids


def match(q, refs, ids, mode, *, weight=.25, head=None, k=None, trace=None):
    """The same FP32 score path is used in training, quality runs and deployed B1 timing."""
    if mode in ('wide','mixed','r2'):
        scores = routing.score(q, refs, mode, weight)
    elif mode in ('r5','r5_rank','r5_shuffle'):
        import normal_calibration as calibration
        check(head is None and len(refs)==len(ids)==2, 'R5 needs two references')
        if mode=='r5' and trace is not None:
            data=calibration.details(q,refs)
            trace['normal_penalty']=data.penalty
            scores=data.corrected
        else:
            scores=calibration.score(q,refs,ids,mode,k)
    else:
        import routing_extra as rx
        if mode == 'r2_shuffle' or mode.startswith('r2_shuffle_s'):
            seed=42
            if mode!='r2_shuffle':
                from relation_repeats import SEEDS
                seed=int(mode.removeprefix('r2_shuffle_s'))
                check(seed in SEEDS and mode==f'r2_shuffle_s{seed}' and weight==.25 and len(refs)==2,
                      'unexpected relationship permutation')
            refs = [rx.shuffle_relations(ref, vid, seed=seed).prepared for ref,vid in zip(refs, ids, strict=True)]
            mode='r2_shuffle'
        if mode=='r2_mean':
            scores = routing.diagnose(q,refs,'r2',weight).patch_cost.amax(-1).mean(0)
        elif mode.startswith('r4_'):
            match_mode = mode[3:].removesuffix('_project')
            check(match_mode in ('r2','wide') and len(refs)==2 and isinstance(head,rx.R4Head),'R4 control')
            inputs = rx.r3_inputs(q,refs,match_mode)
            scores = head(inputs)
            if mode.endswith('_project'):
                scores = rx.closest_feasible(inputs.distances,scores,k)
        elif mode.startswith('r3_'):
            inputs = rx.r3_inputs(q, refs, mode[3:])
            scores = head(inputs)
        else:
            scores = rx.score(q,refs,mode,weight=weight)
    return scores


def routed(feat, refs, ids, mode, k, *, weight=.25, head=None):
    if mode in ('full','pool','div'):
        raw = route(mode, feat, [], k)
        return dict(z=raw['z'],idx=raw['idx']), None
    q = routing.prepare(feat['h16'], relations=mode not in ('wide','mixed','average','global','r5','r5_rank','r5_shuffle'))
    trace={}
    scores = match(q,refs,ids,mode,weight=weight,head=head,k=k,trace=trace)
    idx = routing.select(scores,k)
    return dict(z=feat['z'].index_select(0,idx),idx=idx,**trace), scores


class Branch(torch.nn.Module):
    """Inspection-only adaptation. No persistent per-sample state."""
    def __init__(self, init_seed=42, *, native=False, head=None, input_mode=None):
        super().__init__()
        seed_all(init_seed)
        self.adapter = None if native else Adapter('m512')
        self.kind = head
        if head:
            cls = {'p2':pos.P2,'p3':pos.P3,'p4':pos.P4,'p5':pos.P5}[head]
            self.head = cls(input_mode) if input_mode else cls()
        else:
            self.head = None

    def apply_slot(self, raw, seed, *, controls=None, scores=None):
        z, idx = raw['z'], raw['idx']
        adapted = self.adapter(z) if self.adapter is not None else z
        hint = None
        final = adapted
        if self.kind in ('p2','p3'):
            final, hint = self.head(adapted, idx, seed=seed, return_hint=True, **(controls or {}))
        elif self.kind=='p5':
            final, hint = self.head(adapted, idx, scores, seed=seed, return_hint=True, **(controls or {}))
        slot=dict(z=final,idx=idx)
        if self.kind=='p4' and controls:
            check(controls==dict(output_mode='zero') and not self.training,'P4 ablation during training')
            slot['zero_rotation']=True
        return slot, adapted, hint

    def rotary_offsets(self, slot, seed):
        offsets=self.head(slot['idx'],seed=seed)
        return torch.zeros_like(offsets) if slot.get('zero_rotation') else offsets

    def pack(self, host, a, slot, question, mode, seed):
        x, p, opts, vis = host.pack([a,slot], question)
        start = vis[-1][0]
        if self.kind == 'p4':
            p = pos.with_offsets(p,start,self.rotary_offsets(slot,seed))
        elif mode != 'p0':
            p = pos.intervene(p,start,slot['idx'],mode,seed=seed)
        return x, p, opts, vis


def checkpoint(m, out, step, opt, sched, *, classifier=None):
    path = out/f'step-{step:04d}.pt'
    tmp = path.with_suffix('.tmp')
    state = dict(step=step, model=m.state_dict(), opt=opt.state_dict(), schedule=sched.state_dict())
    # Keep a training-only readout out of the deployable model parameter namespace.
    if classifier is not None:
        state['type_readout'] = classifier.state_dict()
    torch.save(state, tmp)
    saved = torch.load(tmp, map_location='cpu', weights_only=True)
    check(all(torch.equal(t.cpu(),saved['model'][n]) for n,t in m.state_dict().items()), 'checkpoint')
    if classifier is not None:
        check(all(torch.equal(t.cpu(), saved['type_readout'][n]) for n,t in classifier.state_dict().items()),
              'readout snapshot')
    tmp.replace(path)
    return dict(step=step, path=str(path), sha256=digest(path), weights=weights(m))


def load(m, record, *, adapter_only=False):
    check(digest(record['path']) == record['sha256'], 'checkpoint drift')
    saved = torch.load(record['path'], map_location='cpu', weights_only=True)
    check(saved['step'] == record['step'], 'step drift')
    if adapter_only:
        m.adapter.load_state_dict({n.split('.',1)[1]:v for n,v in saved['model'].items()
                                   if n.startswith('adapter.')}, strict=True)
    else:
        m.load_state_dict(saved['model'], strict=True)
        check(weights(m) == record['weights'], 'loaded weights')
    return m


def fit(host, rows, bank, out, model, *, mode='wide', which='AB', k=16, position='p0',
        only_head=False, must_hit=False, head=None, cache_slots=None, type_loss=None, audit_prompts=False,
        cue_supervision=None):
    """One epoch, B1 image with its three independent prompts in a microbatch, 8 objects/update."""
    check(len(rows) in (64,768,3072) and all(r['role']=='train' for r in rows), 'train split')
    out.mkdir()
    model.train()
    if only_head:
        model.adapter.requires_grad_(False)
    gradient_mask = None
    if cue_supervision is not None:
        from cue_supervision import mask
        check(only_head and model.kind=='p5' and model.head.input_mode in ('peak','shuffled')
              and len(rows)==768 and k==16 and mode=='wide' and which=='AB' and position=='p0'
              and type_loss is None and head is None and cache_slots is None, 'cue supervision scope')
        gradient_mask = mask(cue_supervision,host.device)
    classifier = None if type_loss is None else type_loss.classifier
    if type_loss is not None:
        check(not only_head and model.head is None and head is None and position=='p0'
              and len(rows)==768 and k in (16,64), 'auxiliary type study')
    optim_model = model if classifier is None else torch.nn.ModuleList([model,classifier])
    opt,sched = optimizer(optim_model,.0001)
    readout_initial = None if classifier is None else weights(classifier)
    active = 0
    loss_sum = 0.
    n = len(rows)//8
    initial = weights(model)
    base = weights(model.adapter)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    versions = [p._version for p in host.model.parameters()]
    schedule = [dict(group=r['group_id'], qids=[r['questions'][f]['question_id'] for f in SINGLES],
                     router=bank.get(r,which)[2], llm=r['support_view_ids']) for r in rows]
    write(out/'stream.json', schedule)
    ckpts, history = [], []
    begin = sync()
    torch.cuda.reset_peak_memory_stats()
    ckpts.append(checkpoint(model,out,0,opt,sched,classifier=classifier))
    event('start_fit', path=str(out), n=n, k=k, trainable=trainable, initial=initial)
    with (out/'steps.jsonl').open('x') as sf, (out/'inputs.jsonl').open('x') as audit:
        for step in range(1,n+1):
            t0 = sync()
            opt.zero_grad(set_to_none=True)
            parts = np.zeros(5)
            losses = []
            for i in range(8*(step-1),8*step):
                r = rows[i]
                seed = seed_for(r)
                t = sync()
                a, refs, ids = bank.get(r,which)
                scores = None
                if cache_slots is not None and r['view_id'] in cache_slots:
                    raw = cache_slots[r['view_id']]
                else:
                    feat = query(host,r,must_hit)
                    raw,scores = routed(feat,refs,ids,mode,k,head=head)
                    if cache_slots is not None:
                        cache_slots[r['view_id']] = raw
                    del feat
                t1 = sync()
                # Repeat the same selected vectors through the Adapter independently
                # for each question, preserving the E001 BF16 backward graph.
                examples = []
                for field in SINGLES:
                    q = r['questions'][field]
                    slot, _, hint = model.apply_slot(raw,seed,scores=scores)
                    examples.append((model.pack(host,a,slot,q,position,seed),q))
                t2 = sync()
                logits = host.logits([p for p,_ in examples])
                ce = task_ce(logits, examples)
                if gradient_mask is not None:
                    from cue_supervision import partial_loss
                    ce.retain_grad()
                    loss = partial_loss(ce,gradient_mask)
                else:
                    loss = ce.mean()/8
                detail = {}
                if audit_prompts:
                    detail['prompts'] = [[sha(q['prompt']),q['answer']] for _,q in examples]
                if model.kind=='p5':
                    detail.update(router_scores=tensor_hash(scores),
                                  hint_direction=int(model.head.select(raw['idx'],scores,seed)))
                if type_loss is not None:
                    extra, info = type_loss.extra(r,raw['idx'],slot['z'],logits,examples,ce)
                    check(extra.ndim==0 and float(extra.detach())==info['loss']
                          and (info['active'] or info['loss']==0.), 'extra loss record')
                    loss = loss + extra / (8*len(SINGLES))
                    detail['type_loss'] = info
                    active += int(info['active'])
                    loss_sum += info['loss']
                    del extra
                t3 = sync()
                loss.backward()
                t4 = sync()
                if gradient_mask is not None:
                    detail['ce_gradient']=ce.grad.detach().tolist()
                losses.append(ce.detach().mean().item())
                log(audit,step=step,i=i,idx=raw['idx'].tolist(),raw=tensor_hash(raw['z']),
                    lengths=[len(p[0]) for p,_ in examples],ce=ce.detach().tolist(),**detail)
                parts += np.diff([t,t1,t2,t3,t4,sync()])
                del examples, loss, ce, logits, slot, raw, hint
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True).item()
            check(grad > 0 and all(p.grad is None for p in host.model.parameters()), 'gradient')
            grad_head = sum(float(p.grad.norm()) for p in model.head.parameters() if p.grad is not None) if model.head else None
            if model.head:
                check(grad_head > 0, 'head gradient')
            readout_grad = {}
            if classifier is not None:
                norm = torch.nn.utils.clip_grad_norm_(classifier.parameters(),float('inf'),error_if_nonfinite=True)
                readout_grad = dict(readout_grad=float(norm))
            opt.step()
            sched.step()
            duration = sync()-t0
            item = dict(step=step, seconds=duration, mean_ce=float(np.mean(losses)), grad=grad, head_grad=grad_head,
                        components=dict(zip(('features_route','adapter_pack','forward_ce','backward','evidence'),
                                            parts.tolist())), mem=memory(), **readout_grad)
            log(sf, **item)
            history.append(item)
            if step in (1,n) or step%16==0:
                event('step', **item)
                sf.flush()
            if step in (n//2,n) or step%96==0:
                ckpts.append(checkpoint(model,out,step,opt,sched,classifier=classifier))
    check(versions == [p._version for p in host.model.parameters()] and
          all(torch.isfinite(p).all() for p in model.parameters()), 'frozen backbone or finite params')
    check(initial != weights(model) and (weights(model.adapter)==base)==only_head, 'parameter delta')
    summary = dict(steps=n, steps_s=sum(x['seconds'] for x in history), wall_s=sync()-begin,
                   trainable=trainable, initial=initial, adapter_in=base, adapter_out=weights(model.adapter),
                   train_stream=digest(out/'stream.json'), checkpoints=ckpts, mem=memory(), k=k,
                   mode=mode, which=which, position=position, only_head=only_head,
                   mean_ce=float(np.mean([x['mean_ce'] for x in history])))
    if gradient_mask is not None:
        summary['cue_supervision']=dict(rule=cue_supervision,fields=list(SINGLES),
            gradient_mask=gradient_mask.tolist(),question_weight=1/24)
    if type_loss is not None:
        check(0 < active <= 384 and np.isfinite(loss_sum) and loss_sum>0,'type observations')
        if classifier is not None:
            check(readout_initial!=weights(classifier) and all(torch.isfinite(p).all() for p in classifier.parameters()),
                  'type readout update')
        summary['type_loss'] = dict(active=active, coefficient=1/len(SINGLES),
             mean_active=loss_sum/active, mean_objective=summary['mean_ce']+loss_sum/(len(rows)*len(SINGLES)),
             extra_trainable=0 if classifier is None else sum(p.numel() for p in classifier.parameters()),
             readout_initial=readout_initial, readout_final=None if classifier is None else weights(classifier))
    write(out/'fit.json', summary)
    opt.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    return summary
