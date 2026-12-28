"""A/C matched adapter updates and B frozen evaluation, all on the actual routed embeddings."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .host import Adapter, make_slots, slot_info, tensor_hash
from .evidence import Comparison, add_evidence
from .locks import digest, disk
from .worker import SINGLES, dump, note, optimizer, put, restore, snapshot, task_ce


def frozen_init(c, host):
    model = Adapter(c['arch']).to(host.device)
    if c.get("conditioning"):
        from .route_conditioning import Conditioned, validate
        validate(c)
        model=Conditioned(model,c["code_policy"],c["k"])
    if c.get('init'):
        assert digest(c['init']) == c['init_sha256']
        state = torch.load(c['init'], map_location='cpu', weights_only=False)
        if c.get("core_context"):
            from .core_context import model as core_model
            return core_model(model,state,c,host.device)
        if c.get("binding_signal"):
            from .binding_train import model as binding_model
            return binding_model(model,state,c,host.device)
        if c.get('pool'):
            from .pool_adapter import PoolAdapter
            if state['arch']==model.name:
                assert c['action']=='train' or c['pool'] in ('mean','fixed')
                restore(state,model)
                model=PoolAdapter(model,c).to(host.device)
            else:
                assert c['action']=='eval' and c['pool'] in ('learn','post')
                model=PoolAdapter(model,c).to(host.device)
                restore(state,model)
        elif c.get('feature'):
            if state['arch'] == model.name:
                assert c['action'] == 'train' or c.get('project')
                restore(state, model)
                model = Comparison(model, c['feature']).to(host.device)
                if c.get("split_signal"):
                    from .signal_split import configure
                    configure(model,c)
            else:
                model = Comparison(model, c['feature']).to(host.device)
                if c.get("split_signal"):
                    from .signal_split import configure
                    configure(model,c)
                restore(state, model)
            if c.get('project'):
                assert c['action']=='eval' and c['feature']=='affine'
                assert digest(c['project'])==c['project_hash']
                projection = torch.load(c['project'],map_location='cpu',weights_only=True)
                assert projection['base']==model_hash(model.base)
                model.up.load_state_dict(projection['params'],strict=True)
            model.postmean = c.get('control') == 'postmean'
        else:
            restore(state, model)
    else:
        assert not (c.get('feature') or c.get('pool'))
    return model


@lru_cache(maxsize=4)
def read_gate(path, sha):
    assert digest(path)==sha
    return json.loads(Path(path).read_bytes())


def inputs(routes, name, k, c, model=None):
    if c.get("conditioning"):
        from .route_conditioning import slots as conditioned_slots
        return conditioned_slots(routes,name,k,c)
    if c.get("core_context"):
        return model.slots(routes,name,k,c)
    if c.get("binding_signal"):
        from .binding_signal import slots as binding_slots
        assert name=="wide" and k==c["k"] and model.layout==c["binding_layout"]
        return binding_slots(routes,k,c["binding_layout"])
    if c.get("vision_position"):
        from .vision_position_slots import inputs as position_inputs
        return position_inputs(routes,name,k,c)
    if c.get("extra_content"):
        from .extra_content import slots as replacement_slots
        return replacement_slots(routes,name,k,c)
    if c.get("grid_amplify"):
        from .grid_amplify import slots as amplify_slots
        return amplify_slots(routes,name,k,c)
    if c.get("coordinate_cue"):
        from .coordinate_cue import slots as cue_slots
        return cue_slots(routes,name,k,c)
    if c.get("coordinate_edit"):
        from .coordinate_edit import slots as coordinate_slots
        return coordinate_slots(routes,name,k,c)
    if c.get("context_template"):
        from .context_template import slots as template_slots
        return template_slots(routes,name,k,c)
    if c.get("context_transfer"):
        from .context_transfer import slots as context_slots
        return context_slots(routes,name,k,c)
    if c.get("tile_factor"):
        from .tile_factor import factor
        return factor(routes,name,k,c)
    if c.get('pool'):
        if model is None:
            raise ValueError('M3 requires a bound frozen A and pool')
        return model.slots(routes,name,k,c)
    if name.startswith('r69-'):
        assert c['taps']==[8,16,24]
        routes.gate=read_gate(c['gate'],c['gate_sha256'])
    if 'route_k' in c:
        assert set(c['route_k'])==set(c['routes']) and c['action']=='eval'
        k=c['route_k'][name]
    if name=='selector':
        from .vision_selector import slots as selector_slots
        slots=selector_slots(routes,k,c)
    elif name.startswith('fused_'):
        from .fused_reference import inputs as fused_inputs
        slots = fused_inputs(routes, name, k, c)
    elif name == 'policy_image':
        from .frozen_policy import apply
        slots = apply(routes, k, c)
    elif name.startswith('format_'):
        from .reference_format import inputs as format_inputs
        slots = format_inputs(routes, name, k, c)
    elif name.startswith('cross_'):
        from .support_cross import slots as support_cross
        slots = support_cross(routes,name,k,c)
    elif name.startswith('ref_'):
        from .paired_reference import slots as reference_slots
        slots = reference_slots(routes, name, k, c['ref_k'])
        if name in ('ref_blur','ref_shuffle'):
            assert c['action']=='eval'
    else:
        slots = make_slots(routes, name, k, c['ref_k'])
    if name=='pool' and c.get('feature')=='map' and (c.get('resolution') or c.get('tile_views')):
        assert c['action']=='eval' and c['k']==64 and c['ref_k']==[16]
        groups=slots[-1]['sources']
        # Z1/Z2: fixed geometric means in both streams, using the full-image score scale.
        field=routes.wide
        slots[-1]['meta'].update(aggregation='wide_mean',
            selected_wide=[sum(field[i] for i in group)/len(group) for group in groups])
    if c.get('rank_transport'):
        from .rank_transport import add_map
        assert c['action']=='eval' and c['feature']=='map' and name=='wide' and not c.get('map_factor')
        add_map(routes,slots[-1],c['rank_transport'])
    elif c.get('map_factor'):
        from .map_factor import add_map
        assert c['action']=='eval' and c['feature']=='map' and name=='wide'
        add_map(routes,slots[-1],c['map_factor'])
    elif c.get('feature'):
        if c.get("split_signal"):
            from .signal_split import apply
            apply(routes,slots[-1],c,model)
        elif c.get("w2"):
            from .reliability_gate import apply
            apply(routes,slots[-1],c)
            if c.get("uniform_gate"):
                from .uniform_gate import apply as fix_gate
                fix_gate(slots[-1],c)
        elif c["feature"].startswith("b6p_") or c.get("type_control"):
            from .type_signal import config
            assert c["readout"]==config(c["feature"])
            assert not c.get("type_control") or c["action"]=="eval"
            add_evidence(routes,slots[-1],c["feature"],c.get("control","aligned"),
                         type_control=c.get("type_control"))
        elif c["feature"].startswith("w1_") or c.get("quadrant_flip"):
            from .quadrant_signal import config
            assert c["readout"]==config(c["feature"])
            assert not c.get("quadrant_flip") or c["action"]=="eval"
            add_evidence(routes,slots[-1],c["feature"],c.get("control","aligned"),
                         quadrant_flip=c.get("quadrant_flip"))
        else:
            source=c.get("context_source",c["feature"])
            if "context_source" in c:
                assert (c["action"]=="eval" and name=="wide" and c["feature"]=="ctx_ring" and
                        not c.get("control") and not c.get("context_control") and
                        source in ("ctx_near","ctx_wrong","ctx_local","ctx_normal","ctx_reverse","ctx_unordered"))
            add_evidence(routes, slots[-1], source, c.get('control','aligned'))
            if "context_source" in c:
                slots[-1]["meta"].update(evidence=c["feature"],context_source=source)
    if c.get("context_control"):
        from .context_type import perturb
        if c["action"]!="eval" or name!="wide" or c.get("control","aligned")!="aligned":
            raise ValueError("B6 intervention requires a fixed wide evaluation")
        slots[-1] = perturb(slots[-1],c["context_control"])
    if c.get('content_control'):
        from .quadrants import perturb
        if c['action']!='eval' or name!='quad' or c.get('control','aligned')!='aligned':
            raise ValueError("content intervention requires a fixed quad evaluation")
        perturb(slots[-1],c['content_control'])
    return slots


def stream(rows, c):
    order = []
    for epoch in range(c.get('epochs',1)):
        for i, row in enumerate(rows):
            j = len(order)
            arms = c['routes']
            budgets = c.get('budgets',[c['k']])
            order.append(dict(i=i, epoch=epoch, view_id=row['view_id'], route=arms[j%len(arms)],
                              k=budgets[(j//len(arms))%len(budgets)],
                              supports=[row['support_view_ids'][idx] for idx in c['slots']],
                              qids=[row['questions'][f]['question_id'] for f in c['fields'] if f in row['questions']]))
    if c.get("crossover"):
        from .budget_crossover import assign as assign_budgets
        assign_budgets(rows,order,c)
    if c.get("conditioning"):
        from .route_conditioning import assign
        assign(order,c["code_policy"])
    if "readout" in c:
        for item in order:
            item.update(readout=c["readout"],feature=c["feature"])
            if c.get("w2"):
                item["w2"]=c["w2"]
            if c.get("split_signal"):
                item["split_signal"]=c["split_signal"]
    if c.get("binding_signal"):
        from .binding_train import bind
        bind(rows,order,c)
    if 'contrast' in c:
        from .matched_objectives import bind
        bind(rows,order,c)
    if 'menu' in c:
        from .menu_update import bind
        bind(rows,order,c)
    if 'policy_image' in c['routes']:
        for item in order:
            item.update(action_sha256=c['action_sha256'])
    if c.get('pool'):
        for item in order:
            item.update(pool=c['pool'],temperature=c['temperature'],
                        temperature_sha256=c['temperature_sha256'],base=c['init_sha256'])
    if 'train_mass' in c:
        assert c['action']=='train' and not c.get('auxiliary') and c['routes']==['wide']
        assert c['train_mass'] in ('zero','focus1','roll1','reverse1')
        for item in order:
            item['train_mass']=c['train_mass']
    return order


def model_hash(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(bytes.fromhex(tensor_hash(v)))
    return h.hexdigest()


def save(out, m, opt, sched, step, sid):
    path = out/f'step-{step:05d}.pt'
    disk(4 << 30)
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        torch.save(snapshot(m, opt, sched, step, sid), tmp)
        tmp.rename(path)
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['step'] == step
    for k, v in m.state_dict().items():
        assert torch.equal(v.detach().cpu(), state['weights'][k])
    note(saved=path.name, sha256=digest(path), model=model_hash(m))


def train(host, rows, c, out, start):
    assert c['fields'] == list(SINGLES)
    assert len(set(r['group_id'] for r in rows)) == len(rows)
    m = frozen_init(c, host).train()
    opt, sched = optimizer(m, c['lr'])
    n_obj = c['objects_per_step']
    order = stream(rows, c)
    put(out, 'stream.json', order)
    stream_hash = digest(out/'stream.json')
    hidden=c.get("hidden_delta")
    if hidden:
        from .hidden_delta import prepare as prepare_hidden
        objective_hidden,stream_hash=prepare_hidden(host,m,rows,order,c,out,stream_hash)
    binding=c.get("binding_signal")
    if binding:
        from . import binding_train
    contrast=c.get("contrast")
    if contrast:
        from . import matched_objectives
        contrast_weight,stream_hash=matched_objectives.prepare(host,m,rows,order,c,out,stream_hash)
    menu=c.get("menu")
    if menu:
        from . import menu_update
        menu_weight,stream_hash=menu_update.prepare(host,m,rows,order,c,out,stream_hash)
    auxiliary = c.get('auxiliary')
    if auxiliary:
        from .objectives import prepare_objective, batch_counts, objective
        weights, stream_hash = prepare_objective(host,m,rows,order,c,out,stream_hash)
    assert len(order) % n_obj == 0
    total = len(order)//n_obj
    step = 0
    if c.get('resume'):
        assert digest(c['resume']) == c['resume_sha256']
        state = torch.load(c['resume'], map_location='cpu', weights_only=False)
        assert state['stream'] == stream_hash
        restore(state, m, opt, sched)
        from .continuation import verify
        verify(c,out,state,m,opt,sched,order,stream_hash)
        step = state['step']
        assert step < total
        del state
    first_step = step
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    note(arch=m.name, trainable=trainable, stream=stream_hash, initial=model_hash(m),
         initial_step=step, total=total, lr=opt.param_groups[0]['lr'])
    if step == 0:
        save(out, m, opt, sched, step, stream_hash)
    versions = [p._version for p in host.model.parameters()]
    begin = time.monotonic()
    history = []
    seen = Counter()
    with (out/'updates.jsonl').open('x') as log, gzip.open(out/'inputs.jsonl.gz','xt',compresslevel=1) as audit:
        while step < total:
            t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            losses = []
            batch = order[step*n_obj:(step+1)*n_obj]
            if menu or hidden:
                penalties=[]
            if auxiliary:
                denom = batch_counts(rows,batch,auxiliary)
                combined = []
                parts = Counter()
            if binding:
                losses,extra_ce=binding_train.batch(host,m,rows,batch,c,step,audit)
                seen.update(i["route"] for i in batch)
            if contrast:
                losses,penalty=matched_objectives.batch(host,m,rows,batch,c,step,scale=contrast_weight,audit=audit)
                seen.update(i["route"] for i in batch)
            if c.get("w2"):
                from .reliability_gate import prepare
                prepared=prepare(host,rows,batch,c,m,step)
            for item in (() if contrast or binding else batch):
                row = rows[item['i']]
                if c.get("w2"):
                    routes,slots=prepared.pop(item["i"])
                else:
                    routes = host.images(row, c['slots'], must_hit=c.get('require_cache',True))
                    options = dict(c,training_code=item["training_code"]) if c.get("conditioning") else c
                    slots = inputs(routes, item['route'], item['k'], options, m)
                examples = []
                for field in c['fields']:
                    q = row['questions'].get(field)
                    if q:
                        examples.append((host.pack(slots, q, m),q))
                if menu:
                    menu_update.extend(host,slots,m,examples,item)
                kwargs={}
                if 'train_mass' in item:
                    from .mass import intervention
                    kwargs['mass']=intervention(routes,slots,item['train_mass'])
                if hidden:
                    logits,penalty,details=objective_hidden.forward(host,item,examples,slots)
                else:
                    logits = host.logits([packed for packed,q in examples],**kwargs)
                ce = task_ce(logits, examples)
                extra = {}
                if hidden:
                    extra["hidden"]=details
                    penalties.append(details["penalty"])
                    loss=ce.mean()
                    if objective_hidden.weight:
                        loss=loss+objective_hidden.weight*penalty
                    del penalty
                elif menu:
                    loss,extra=menu_update.update(logits,examples,ce,menu,menu_weight)
                    penalties.append(extra["penalty"])
                elif auxiliary:
                    loss, extra = objective(host,m,slots,row,c,examples,logits,ce,denom,weights)
                    combined.append(extra['objective'])
                    for key,x in extra['auxiliary'].items():
                        if x is not None:
                            parts[key] += x/denom[key]
                else:
                    loss = ce.mean()
                (loss/n_obj).backward()
                losses.append(float(ce.detach().mean()))
                seen[item['route']] += 1
                if c.get("w2") or c.get("split_signal"):
                    extra["positions"]=[tensor_hash(a[1]) for a,b in examples]
                dump(audit, dict(**item, step=step, lengths=[len(a[0]) for a,b in examples],
                                 ce=ce.detach().tolist(), slots=slot_info(slots), **extra))
                del loss, ce, logits, examples
            grad = float(torch.nn.utils.clip_grad_norm_(m.parameters(), float('inf'), error_if_nonfinite=True))
            if c.get('pool'):
                grad_up,grad_down=m.projection_gradients()
                assert not any(p.grad is not None for p in m.base.parameters())
            else:
                grad_up = float(m.up.weight.grad.norm())
                grad_down = float(m.down.weight.grad.norm()) if hasattr(m.down,"weight") else None
            assert grad > 0 and grad_up > 0
            assert all(p.grad is None for p in host.model.parameters())
            lr = opt.param_groups[0]['lr']
            opt.step()
            sched.step()
            step += 1
            torch.cuda.synchronize()
            stats = dict(step=step, ce=float(np.mean(losses)), lr=lr, grad=grad, up=grad_up, down=grad_down,
                         seconds=time.monotonic()-t0, peak=torch.cuda.max_memory_allocated(),
                         elapsed=time.monotonic()-start)
            if c.get("conditioning"):
                stats["code_grad"] = float(m.table.grad.norm())
                if step==1:
                    assert stats["code_grad"]==0
            if binding:
                assert all(p.grad is None for p in m.base.parameters())
                stats.update(extra_ce=extra_ce,objective=(6*stats["ce"]+extra_ce)/7,
                             original_questions=24,extra_questions=4)
                if m.content_up.weight.requires_grad:
                    stats["binding_grad"]=float(m.content_up.weight.grad.norm())
                    assert stats["binding_grad"]>0
            if contrast:
                stats.update(penalty=penalty,contrast_weight=contrast_weight,
                             objective=stats["ce"]+contrast_weight*penalty)
            if hidden:
                assert all(p.grad is None for p in m.base.parameters())
                stats.update(penalty=float(np.mean(penalties)),hidden_weight=objective_hidden.weight)
                stats["objective"]=stats["ce"]+objective_hidden.weight*stats["penalty"]
            if menu:
                stats.update(penalty=float(np.mean(penalties)),menu_weight=menu_weight)
                stats["objective"]=stats["ce"]+menu_weight*stats["penalty"]
            if auxiliary:
                stats.update(objective=float(np.mean(combined)), counts=denom, auxiliary=dict(parts))
                assert abs(stats['objective']-stats['ce']-sum(weights[k]*parts[k] for k in auxiliary))<1e-5
            dump(log,stats)
            history.append(stats)
            if step == first_step+1 or step % 4 == 0:
                note(**stats)
                log.flush()
            if step in c.get('save_steps',[total//2]) or step % c.get('checkpoint_interval',96) == 0:
                save(out,m,opt,sched,step,stream_hash)
            if time.monotonic()-start >= c['soft_limit']:
                break
    save(out,m,opt,sched,step,stream_hash)
    assert versions == [p._version for p in host.model.parameters()]
    assert all(torch.isfinite(p).all() for p in m.parameters())
    return dict(complete=(step == total), step=step, initial_step=first_step, total_steps=total,
                trainable=trainable, arch=m.name, model_hash=model_hash(m), stream=stream_hash,
                optimizer_s=time.monotonic()-begin, training_routes=dict(seen),
                mean_ce=float(np.mean([v['ce'] for v in history])), teacher_calls=0,
                **(dict(binding_task=c["binding_task"],binding_layout=c["binding_layout"],
                        original_questions=len(history)*24,extra_questions=len(history)*4,
                        mean_objective=float(np.mean([v["objective"] for v in history]))) if binding else {}),
                **(dict(contrast=contrast,contrast_weight=contrast_weight) if contrast else {}),
                **(dict(hidden_delta=hidden,hidden_weight=objective_hidden.weight,probe_items=24,
                        mean_objective=float(np.mean([v["objective"] for v in history]))) if hidden else {}),
                **(dict(menu=menu,menu_weight=menu_weight) if menu else {}),
                **(dict(aux_weights=weights,mean_objective=float(np.mean([v['objective'] for v in history])))
                   if auxiliary else {}))


def question_record(host, out, c, row, field, q, name, slots, pred_id, values, length, layout_id):
    slot_kr = [len(s['z']) for s in slots[:-1]]
    formatting = name.startswith(('format_','bridge_'))
    if formatting:
        assert c['slots']==[0] and sum(slot_kr)==16
        counts=dict(kr=[sum(slot_kr)],slot_kr=slot_kr)
    elif name.startswith('fused_'):
        from .fused_reference import accounting
        counts=accounting(row,name,slots)
    else:
        counts=dict(kr=slot_kr)
    return dict(run_id=out.name, group_id=row['group_id'], object_id=row['object_id'],
                view_id=row['view_id'], question_id=q['question_id'], field=field,
                support_view_ids=[row['support_view_ids'][i] for i in c['slots']],
                route=name, adapter=c['adapter'], pred=host.text.tok.decode([pred_id]),
                first_id=pred_id, logits=values, kq=len(slots[-1]['z']),
                **counts, kextra=0, length=length,
                target=q['target'], option_order=list(q['option_ids'].values()), layout_id=layout_id,
                prompt_sha256=hashlib.sha256(q['prompt'].encode()).hexdigest())


@torch.no_grad()
def evaluate(host, rows, c, out, start, *, receiver_model=None):
    if receiver_model is not None:
        assert c.get("receiver") and c.get("init") and not receiver_model.training
        m = receiver_model
    else:
        assert not c.get("receiver")
        m = frozen_init(c,host).eval() if c.get('init') else None
    assert (m is None) == (c['adapter'] == 'none')
    weights = model_hash(m) if m is not None else 'none'
    note(weights=weights, routes=c['routes'], fields=c['fields'])
    text_counts = defaultdict(Counter)
    count = 0
    layout_id = 0
    n_questions = 0
    with (out/'pred.jsonl').open('x') as log, gzip.open(out/'layouts.jsonl.gz','xt',compresslevel=1) as audit:
        for row in rows:
            routes = host.images(row, c['slots'], must_hit=c.get('require_cache', True))
            share = None
            if c.get("key_share"):
                assert not c.get("key_depth")
                from .key_share import Row
                share = Row(c,host,routes,row)
            elif c.get("key_depth"):
                if c.get("extra_content"):
                    from .extra_content import Row
                else:
                    from .key_depth import Row
                share = Row(c,host,routes,row)
            for name in c['routes']:
                actual = (c.get("key_share") or c.get("key_depth")) if share is not None else name
                policy=None
                spec=None
                spatial=None
                intervention_log=None
                prefix_log=None
                if c.get('prefix_distance'):
                    assert c['prefix_distance']=='wide' and name.startswith('prefix_')
                    assert (c['slots']==[0] and c['ref_k']==[16] and c['k']==64 and
                            not any(c.get(k) for k in ('bridge','mass_base','spatial','resolution','pool','pixel_mirror')))
                    actual='wide'
                if c.get('bridge'):
                    assert (name.startswith('bridge_') and c['bridge']=='wide' and
                            not any(c.get(v) for v in ('mass_base','spatial','pool','resolution')))
                    actual='format_wide_fine_2'
                if c.get('scan_order'):
                    assert (c['scan_order']=='wide' and name.startswith('wide__') and
                            c['slots']==[0] and c['ref_k']==[16] and c['k'] in (16,64) and
                            not any(c.get(a) for a in ('prefix_distance','bridge','mass_base','spatial',
                                                       'resolution','pool','pixel_mirror','route_k')))
                    actual,coordinate=name.split('__')
                if c.get('spatial'):
                    assert (c['spatial']=='wide' and name.startswith('wide__') and
                            not c.get('mass_base') and c['slots']==[0] and not c.get('pool'))
                    actual,coordinate=name.split('__')
                if c.get('mass_base'):
                    from .mass import intervention, repeat_packed, repeat_layout
                    assert c['mass_base'] in ('wide','merge_mix','div') and 'route_k' not in c
                    if c['mass_base']=='div':
                        assert name in ('div__native','div__zero','div__tail4','div__q4','div__inner4')
                        assert c['action']=='eval' and c['k'] in (16,64) and not c.get('feature')
                    assert name.startswith(c['mass_base']+'__')
                    actual,policy=name.split('__')
                if c.get('key_access'):
                    from .key_access import validate, apply
                    validate(c)
                    actual,access_policy=name.split('__')
                slots = inputs(routes, actual, c['k'], c, m)
                if c.get('key_access'):
                    spec=apply(routes,slots,actual,access_policy)
                if policy:
                    spec=intervention(routes,slots,policy)
                fields = [f for f in c['fields'] if f in row['questions']]
                questions = [row['questions'][f] for f in fields]
                if c.get('distractors'):
                    assert (c['panels']==['dev1','dev2'] and row['role']=='design'
                            and c['fields']==['type','loc'] and c['micro_eval']==1
                            and c['routes']==['wide'] and c['k']==64 and c['ref_k']==[16]
                            and c['slots']==[0] and not c.get('feature') and not c.get('exchange_labels'))
                    from .distractors import variants
                    items=variants(row)
                    assert len(items)==len({q['question_id'] for v,f,q in items})==8
                    fields=[f+'__'+v for v,f,q in items]
                    questions=[q for v,f,q in items]
                if c.get('exchange_labels'):
                    from .exchange import both_menus
                    fields,questions=both_menus(row,c)
                packed = [host.pack(slots,q,m) for q in questions]
                if c.get('spatial') or c.get('scan_order'):
                    if c.get('scan_order'):
                        from .scan_order import transform
                    else:
                        from .spatial_intervention import transform
                    packed,spatial=zip(*(transform(p,slots,coordinate,return_meta=True) for p in packed))
                if c.get('bridge'):
                    from .bridge import verify_prompt,intervene
                    packed,intervention_log=zip(*(intervene(p,name[7:],verify_prompt(host,q))
                                                  for p,q in zip(packed,questions,strict=True)))
                if c.get('prefix_distance'):
                    from .prefix_distance import check_template,intervene
                    for q in questions:
                        check_template(host.text,q)
                    packed,prefix_log=zip(*(intervene(p,name[7:]) for p in packed))
                if policy=='repeat4':
                    packed=[repeat_packed(p) for p in packed]
                    repeat_layout(slots)
                bs = c.get('micro_eval',len(questions))
                if share is not None:
                    width = 1 if c.get("share_version")=="share-order-v1" else 4
                    assert spec is None and bs==len(packed)==width
                    logits = share.run(name, slots, packed)
                else:
                    logits = torch.cat([host.logits(packed[j:j+bs],mass=spec) for j in range(0,len(packed),bs)])
                assert torch.isfinite(logits).all()
                ids = logits.argmax(-1).tolist()
                vals = [vec[p[2]].tolist() for vec,p in zip(logits,packed,strict=True)]
                dump(audit, dict(id=layout_id, view_id=row['view_id'], route=name, slots=slot_info(slots),
                                 positions=[tensor_hash(p[1]) for p in packed],
                                 **(dict(spatial=list(spatial)) if spatial else {}),
                                 **(dict(prefix=list(prefix_log)) if prefix_log else {}),
                                 **(dict(bridge=list(intervention_log)) if intervention_log else {})))
                for f,q,p,v,winner in zip(fields,questions,packed,vals,ids,strict=True):
                    record = question_record(host,out,c,row,f,q,name,slots,winner,v,len(p[0]),layout_id)
                    assert p[3][-1][1]-p[3][-1][0] == record['kq']
                    dump(log, record)
                    text_counts[name][f] += int(record['pred'] == q['answer'])
                    n_questions += 1
                layout_id += 1
            if share is not None:
                share.save(out)
            count += 1
            if count == 1 or count % 16 == 0:
                note(processed=count, predictions=n_questions, elapsed=time.monotonic()-start,
                     peak_bytes=torch.cuda.max_memory_allocated())
                log.flush()
            if time.monotonic()-start >= c['soft_limit']:
                break
    return dict(complete=count==len(rows), processed=count, predictions=n_questions, layouts=layout_id,
                weights=weights, correct={k:dict(v) for k,v in text_counts.items()})
