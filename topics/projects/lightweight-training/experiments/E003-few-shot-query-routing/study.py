"""Formal quality runs. Each workpiece contributes one fixed layout and three independent prompts."""
from contextlib import nullcontext
import gzip
from pathlib import Path
import torch

import engine as e
import inference as inf
from engine import check, event, write, sync, log, SINGLES
from lt.data_build import render


def rotate_options(row):
    # One fixed non-identity cyclic permutation per question. Keep semantics and letter vocabulary.
    for name in SINGLES:
        q = row['questions'][name]
        menu = {q['option_ids'][l]:q['options'][l] for l in q['letters']}
        n = 1+int(e.sha('42/'+q['question_id'])[:8],16)%(len(menu)-1)
        order = list(menu)[n:]+list(menu)[:n]
        render(row,name,menu,order,q['semantic_answer'])
        changed = row['questions'][name]
        check(changed['question_id']==q['question_id'] and changed['answer']!=q['answer'],'permutation')


def build_arms(specs, device):
    import r3_train
    models, heads, result = {}, {}, []
    for item in specs:
        model_cfg = item['model']
        key = str(sorted(model_cfg.items()))
        if key not in models:
            b = e.Branch(init_seed=model_cfg.get('seed',42), native=model_cfg.get('native',False),
                         head=model_cfg.get('head'), input_mode=model_cfg.get('input_mode'))
            if not model_cfg.get('native'):
                record = model_cfg['weights']
                check('/smoke-' not in record['path'] and record['step'] in (96,384), 'unauthorized parent')
                path = Path(record['path']).parent
                fit = e.read(path/'fit.json')
                source = e.read(path.parent/'resolved.json')['job']
                train_arm, = [s for s in source['runs'] if s['name']==path.name]
                check(record==fit['checkpoints'][-1] and record['step']==fit['steps'] and
                      all(train_arm.get(k)==model_cfg.get(k) for k in ('seed','head','input_mode')) and
                      (path.parent/'done.json').is_file() and e.read(path.parent/'dispatch.json')['accepted'],
                      'unverified endpoint or head mismatch')
                e.load(b,record)
                if 'adapter_from' in model_cfg:
                    from transfer_cue import attach
                    check(item['k']==16 and item['which']=='AB'
                          and item['mode']==model_cfg['recipient'].split('_')[-1]
                          and attach(b,model_cfg)==model_cfg['composite'],'cue transfer drift')
            models[key] = b.to(device).eval().requires_grad_(False)
        h = None
        if 'router_head' in item:
            rh = item['router_head']
            family = rh.get('family','r3')
            expected = family+'_'+rh['mode']
            check((item['mode']==expected or family=='r4' and item['mode']==expected+'_project')
                  and rh['step']==192, 'wrong mask head for deployment')
            if rh['sha256'] not in heads:
                heads[rh['sha256']] = r3_train.load_head(rh,device)
            h = heads[rh['sha256']]
        attrs = {k:v for k,v in item.items() if k not in ('model','router_head')}
        detail=None
        if 'details' in model_cfg:
            from endpoint_fields import validate_live
            detail=build_arms([validate_live(item)],device)[0].net
        result.append(inf.Arm(net=models[key],router_head=h,detail_net=detail,**attrs))
    check(len(set(a.name for a in result))==len(specs)>0, 'duplicate arms')
    return result


def layout_key(arm):
    return arm.mode,arm.which,arm.k,arm.weight,id(arm.router_head)


@torch.no_grad()
def evaluate(host, rows, arms, bank, out, *, must_hit=True, keep_maps=False, decode_batch=3):
    check(decode_batch in (1,3), 'quality batch size')
    fwd_count = 0
    by_arm = {a.name:dict(workpieces=0, measured_s=0., route_computations=0) for a in arms}
    read_s = 0.
    initial = [a.spec() for a in arms]
    write(out/'arms.json',initial)
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    with (out/'pred.jsonl').open('x') as predictions, gzip.open(out/'layouts.jsonl.gz','xt',compresslevel=1) as layouts:
        for i,r in enumerate(rows):
            seed = e.seed_for(r)
            t_feature = e.clock()
            feat = e.query(host,r,must_hit)
            read_s += e.clock()-t_feature
            a_sha = e.tensor_hash(bank.get(r,'')[0]['z'])
            # These tensors are shared only for the current query; no text, positions, KV or
            # adapted embeddings are retained when switching arms.
            cache, frozen = {}, {}
            for arm in arms:
                begin = e.clock()
                costs = by_arm[arm.name]
                a,refs,ids = bank.get(r,arm.which)
                key = layout_key(arm)
                if key not in cache:
                    costs['route_computations'] += 1
                    cache[key] = e.routed(feat,refs,ids,arm.mode,arm.k,weight=arm.weight,head=arm.router_head)
                raw,scores = cache[key]
                net = arm.net
                slot,pre,hint = net.apply_slot(raw,seed,controls=arm.controls,scores=scores)
                item = inf.metadata(r,arm,ids,raw,slot,pre,hint,scores)
                check(frozen.setdefault(key,(item['raw'],item['idx']))==(item['raw'],item['idx']), 'layout contamination')
                if arm.mode not in ('pool',):
                    check(torch.equal(raw['z'],feat['z'][raw['idx']]),'non-native content')
                if net.kind=='p5':
                    item['hint_direction']=int(net.head.select(raw['idx'],scores,seed))
                if (keep_maps or net.kind=='p5') and scores is not None:
                    item['scores'] = scores.tolist()
                    if arm.mode=='r5':
                        item['normal_penalty']=raw['normal_penalty'].tolist()
                        item['normal_penalty_sha']=e.tensor_hash(raw['normal_penalty'])
                questions = [r['questions'][f] for f in SINGLES]
                if arm.detail_net is None:
                    batch = [net.pack(host,a,slot,q,arm.position,seed) for q in questions]
                else:
                    detail,pre2,hint2 = arm.detail_net.apply_slot(raw,seed,scores=scores)
                    check(hint2 is None and torch.equal(pre2,detail['z']),'unexpected secondary position')
                    item['detail_adapted']=e.tensor_hash(pre2)
                    batch=[]
                    for f,q in zip(SINGLES,questions,strict=True):
                        visual = slot if f=='vis' else detail
                        tokens = arm.for_field(f).pack(host,a,visual,q,arm.position,seed)
                        check(torch.equal(tokens[0][slice(*tokens[3][1])],visual['z']) and
                              torch.equal(tokens[0][slice(*tokens[3][0])],a['z']),'field assignment drift')
                        batch.append(tokens)
                packed = batch[0]
                check(torch.equal(packed[0][slice(*packed[3][0])],a['z']) and
                      torch.equal(packed[0][slice(*packed[3][1])],slot['z']), 'slot drift')
                if arm.position in ('scale','scale_shuffle'):
                    item['collisions'] = e.pos.collision_stats(packed[1], packed[3][-1][0], arm.k)
                if net.kind=='p4':
                    offsets = net.rotary_offsets(slot,seed)
                    item['offsets']=offsets.tolist()
                logits = (host.logits(batch) if decode_batch==3 else
                          torch.cat([host.logits([question]) for question in batch],dim=0))
                ids_first = logits.argmax(1).tolist()
                layout_id = f'{i}-{arm.name}'
                item['a_sha256'] = a_sha
                item['grid_coords'] = packed[1][:,slice(*packed[3][1])].tolist()
                item['input_sha256'] = e.tensor_hash(packed[0])
                item['logits_sha256'] = e.tensor_hash(logits)
                log(layouts,layout_id=layout_id,**item)
                for j,f in enumerate(SINGLES):
                    input_sha=item['input_sha256'] if j==0 else e.tensor_hash(batch[j][0])
                    log(predictions,input_sha256=input_sha,
                        **inf.ask(host,r,f,arm,batch[j],logits[j],ids_first[j],layout_id))
                costs['workpieces'] += 1
                costs['measured_s'] += e.clock()-begin
                fwd_count += 1
            if (i+1)%24==0:
                predictions.flush()
                event('quality', objects=i+1, arms=len(arms), seconds=sync()-start)
    seconds = sync()-start
    check(fwd_count==len(rows)*len(arms) and initial==[a.spec() for a in arms], 'quality replay')
    write(out/'quality-costs.json', dict(arms=by_arm, feature_reads_s=read_s, total_s=seconds,
        scope=f'B{decode_batch} quality throughput, cached inspection features and within-item routing reuse, includes evidence, excludes model and bank. Not synchronized latency.'))
    return dict(layouts=fwd_count, questions=fwd_count*3, eval_s=seconds, peak=e.memory(),batch=decode_batch)


def main(host,job,out):
    split = job['split']
    batch=job.get('batch',3)
    check(batch in (1,3) and f'B{batch}:' in job['decoder'], 'wrong decoder condition')
    check(split in ('dev1','dev2'), 'formal split')
    if split=='dev2':
        check(e.digest(job['freeze'])==job['freeze_hash'], 'missing dev1 selection lock')
        frozen = e.read(job['freeze'])
        check(job['support_seed']==frozen['support_seed'] and job['reorder']==frozen['reorder']
              and batch==frozen.get('batch',3),'support, batch or prompt condition changed')
        for spec in job['arms']:
            check(spec in frozen['arms'] and spec['name'] in frozen['thresholds'], 'unlocked dev2 arm')
    seed = job.get('support_seed',42)
    four = any('D' in a.get('which','') for a in job['arms'])
    rows = e.panel(split,seed,four)
    check(len(rows)==192, 'development denominator')
    manifest = e.MAN/e.file_names(split,seed,four)[1]
    if job.get('reorder',False):
        manifest = out/'rotated-main.jsonl'
        with manifest.open('x') as f:
            for row in rows:
                rotate_options(row)
                log(f,**{k:v for k,v in row.items() if k!='refs'})
    arms = build_arms(job['arms'],host.device)
    count = max([1]+[ord(c)-64 for a in arms for c in a.which])
    bank = e.Bank(host,rows,count)
    write(out/'bank.json',dict(**bank.summary,references=bank.log))
    result = evaluate(host,rows,arms,bank,out,must_hit=job.get('require_cache',True),
                      keep_maps=job.get('keep_maps',False),decode_batch=batch)
    scores = inf.validate_scores(out/'pred.jsonl',split,[a.name for a in arms],manifest=manifest)
    write(out/'scores.json',scores)
    result['n_arms'] = len(arms)
    result['bank'] = bank.summary
    result['manifest'] = str(manifest)
    return result


if __name__=='__main__':
    e.run(main)
