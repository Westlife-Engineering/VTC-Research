"""Serial first-ID requests and compact three-question evidence for E003."""
from dataclasses import dataclass, field
from collections import defaultdict
import gzip
import json
import torch

import engine as e
from engine import check, sync, tensor_hash, sha, SINGLES, memory, event, log
from lt import score_io, score


@dataclass
class Arm:
    name: str
    net: e.Branch
    k: int
    mode: str = 'wide'
    which: str = 'AB'
    position: str = 'p0'
    weight: float = .25
    controls: dict = field(default_factory=dict)
    router_head: object = None
    detail_net: object = None

    def for_field(self, field):
        check(field in SINGLES, 'unknown question field')
        return self.detail_net if field!='vis' and self.detail_net is not None else self.net

    def spec(self):
        out = dict(name=self.name, k=self.k, mode=self.mode, which=self.which, position=self.position,
                    weight=self.weight, controls=self.controls, model=e.weights(self.net),
                    head=self.net.kind, route_head=e.weights(self.router_head) if self.router_head is not None else None)
        if self.detail_net is not None:
            out['detail_weights'] = e.weights(self.detail_net)
        return out


def metadata(r, a, ids, raw, slot, pre, hint, scores):
    idx = raw['idx'].tolist()
    check(len(idx) == a.k and idx == sorted(set(idx)) and 0 <= idx[0] and idx[-1]<256, 'original grid')
    check(ids == [r['refs'][ord(c)-65][1] for c in a.which], 'routing supports')
    llm = r['support_view_ids']
    return dict(arm=a.name, group_id=r['group_id'], view_id=r['view_id'], router_support_ids=ids,
                llm_support_ids=llm, shot=len(set(ids+llm)), idx=idx, raw=tensor_hash(raw['z']),
                adapted=tensor_hash(pre), final=tensor_hash(slot['z']), score_sha=tensor_hash(scores) if scores is not None else None,
                hint_rel=e.pos.hint_ratios(pre,hint).mean().item() if hint is not None else None)


def ask(host, r, field, arm, packed, logits, first, layout_id):
    x, p, opts, vis = packed
    q = r['questions'][field]
    check(len(vis)==2 and [stop-start for start,stop in vis] == [16,arm.k], 'two visual spans')
    pred = host.text.tok.decode([first])
    values = logits[opts].tolist()
    if pred in q['letters']:
        check(first == opts[q['letters'].index(pred)] and values[q['letters'].index(pred)] == max(values),
              'greedy candidate mismatch')
    check(torch.isfinite(logits).all().item(), 'nonfinite logits')
    return dict(group_id=r['group_id'],view_id=r['view_id'],question_id=q['question_id'],field=field,
                support_view_ids=r['support_view_ids'],route=arm.name,adapter='E003',
                pred=pred, first_id=first, logits=values, kq=arm.k, kr=[16], kextra=0,
                length=len(x), generated=1, target=q['target'], option_order=[q['option_ids'][c] for c in q['letters']],
                prompt_sha256=sha(q['prompt']), option_token_ids=opts, layout_id=layout_id,
                positions=tensor_hash(p), spans=vis)


def check_positions(host, r, field, arm, packed, a, raw):
    q = r['questions'][field]
    ids, dense, spans, options, prompt = host.text.encode(q['prompt'],tuple(q['letters']),1)
    check(prompt.count('<|image_pad|>') == 2 and int((ids==151655).sum())==512, 'image markers')
    x,p,opts,vis = packed
    check(options == opts and len(x)==len(ids)-512+16+arm.k, 'prompt drift')
    parts = []
    for j,(begin,end) in enumerate(spans):
        parts.append(dense[:,begin:end])
        if j<2:
            idx = (a if j==0 else raw)['idx'].cpu()
            parts.append(dense[:,end+idx])
    target = torch.cat(parts,1)
    start,end = vis[1]
    if arm.position == 'shift':
        target[:,start-1:] += 2
    if arm.position == 'scale':
        local = torch.stack([raw['idx']//16, raw['idx']%16]).cpu()
        target[1:,start:end] += torch.floor(.75*(local-7.5)+8).long()-local
    check(torch.equal(target, p.cpu()), 'wrong packed positions')
    check(torch.equal(x[slice(*vis[0])], a['z']), 'LLM A drift')
    return target


def serial(host, rgb, r, arm, bank, fields, *, trace=None, precomputed=None):
    """B1. First interval includes online inspection encoding. Reuse its selected content for two more questions."""
    host.text.encode.cache_clear()
    net = arm.net
    seed = e.seed_for(r)
    a_start = sync()
    feat = e.online(host,rgb)
    if trace: trace('vision')
    a,refs,ids = bank.get(r,arm.which)
    if trace: trace('reference')
    raw,scores = e.routed(feat,refs,ids,arm.mode,arm.k,weight=arm.weight,head=arm.router_head)
    if trace: trace('route')
    if precomputed:
        raw = precomputed(raw)
    slot,pre,hint = net.apply_slot(raw,seed,controls=arm.controls,scores=scores)
    if trace: trace('adapter')
    results, times = {}, []
    for f in fields:
        question = r['questions'][f]
        packed = net.pack(host,a,slot,question,arm.position,seed)
        if trace: trace('pack')
        logits = host.logits([packed])[0]
        if trace: trace('head')
        token = int(logits.argmax().item())
        stamp = sync()
        times.append((stamp-a_start)*1000)
        results[f] = (packed,logits,token)
        a_start = stamp
    return results, (a,refs,ids,feat,raw,scores,slot,pre,hint), times


def validate_scores(path, name, arm_names, *, manifest=None):
    """Replay the E001 scorer from disk and cross-check a separate semantic count."""
    main = manifest or e.MAN/(name+'-main.jsonl')
    rows, qs, _ = score_io.load_manifest(main,SINGLES,[],shot=1)
    arms = score_io.load_predictions([path], qs, [])
    check({a[1] for a in arms} == set(arm_names), 'arms')
    expected_order = [r['questions'][f]['question_id'] for r in rows for f in SINGLES]
    for key, arm in arms.items():
        check(list(arm) == expected_order, 'wrong prediction order')
        for qid, pred in arm.items():
            r,f,q = qs[qid]
            check(pred['option_order']==[q['option_ids'][a] for a in q['letters']], 'option order')
            check(pred['kr']==[16] and pred['kq'] in (16,64,256) and pred['generated']==1, 'budget')
    values, states = score.observations(rows,qs,arms)
    summary = {}
    for j, (key,arm) in enumerate(arms.items()):
        counts = defaultdict(int)
        for row in rows:
            s = row['visibility']
            predictions = [arm[row['questions'][f]['question_id']]['pred'] for f in SINGLES]
            answers = [row['questions'][f]['option_ids'].get(p) for f,p in zip(SINGLES,predictions)]
            counts['invalid'] += answers.count(None)
            counts[s+'_vis_Yes'] += int(answers[0]=='Yes')
            if s=='visible':
                counts['joint'] += int(answers==['Yes',row['code'],row['loc']])
                counts['type'] += int(answers[1]==row['code'])
                counts['loc'] += int(answers[2]==row['loc'])
        for key2, target in [(('visible','singles','accuracy'),'joint'),(('visible','type','accuracy'),'type'),
                             (('visible','loc','accuracy'),'loc'),(('normal','vis','alarm'),'normal_vis_Yes'),
                             (('invisible','vis','alarm'),'invisible_vis_Yes'),(('visible','vis','alarm'),'visible_vis_Yes')]:
            check(counts[target] == sum(int(a[j]) for _,a in values[('first',) + key2]), 'independent scorer')
        summary[key[1]] = dict(counts)
    return summary
