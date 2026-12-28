"""Bounded GPU worker. One process per atomic shard, no mutable global model patches."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import time
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_rows
from .host import Host, Adapter, make_slots, slot_info, tensor_hash, BF
from .locks import ROOT, disk, digest
from .routes import route

SINGLES = ('vis', 'type', 'loc')


def put(d, name, value):
    with (d / name).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def dump(f, value):
    f.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def note(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def snapshot(m, opt, sched, step, stream_id):
    return dict(arch=m.name, weights=m.state_dict(), opt=opt.state_dict(), scheduler=sched.state_dict(),
                step=step, stream=stream_id, random=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), gpu=torch.cuda.get_rng_state())


def restore(state, model, opt=None, sched=None):
    assert state['arch'] == model.name
    model.load_state_dict(state['weights'], strict=True)
    if opt is not None:
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['scheduler'])
        random.setstate(state['random'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        torch.cuda.set_rng_state(state['gpu'])


def optimizer(m, lr):
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)


def task_ce(logits, examples):
    losses = []
    for vec, (packed, question) in zip(logits, examples, strict=True):
        opts = packed[2]
        assert len(opts) == len(question['letters'])
        vals = vec[opts]
        losses.append(-vals.log_softmax(-1)[question['target']])
    return torch.stack(losses)


def prepare(host, rows, c, out, start):
    count = 0
    with (out / 'images.jsonl').open('x') as log:
        for row in rows:
            routes = host.images(row, c['slots'])
            dump(log, dict(view_id=row['view_id'], support_view_ids=[row['support_view_ids'][i] for i in c['slots']],
                           query={k: tensor_hash(v) for k,v in routes.q.items() if torch.is_tensor(v)},
                           supports=[tensor_hash(r['z']) for r in routes.refs]))
            count += 1
            if count == 1 or count % 32 == 0:
                note(queries=count, hits=host.hits, writes=host.writes, elapsed=time.monotonic()-start)
                log.flush()
            if time.monotonic()-start > c['soft_limit']:
                break
    return dict(processed=count, complete=count == len(rows))


def smoke(host, rows, c, out, start):
    row = next(r for r in rows if r['visibility'] == 'visible')
    q = row['questions']['vis']
    ft = host.images(row)
    if c.get('resolution'):
        images = host.rgb_pair(row)
        put(out, 'preprocess.json',host.trace(row))
        routes = ('wide','global','div','pool','full')
    else:
        images = [host.rgb(row['supports'][0]), host.rgb(row['image'])]
        routes = ('global', 'div', 'partition', 'pool', 'detail', 'full')
    m = Adapter(c.get('arch', 'm512')).to(host.device)
    versions = [p._version for p in host.model.parameters()]
    opt, sched = optimizer(m, 1e-4)
    with torch.no_grad():
        native, values = host.native(images, q)
        full = make_slots(ft, 'full', None, ['full'])
        raw = host.pack(full, q)
        same = host.pack(full, q, m)
        assert torch.equal(raw[0], same[0]) and torch.equal(raw[1], same[1])
        assert torch.equal(raw[1], values['pos'])
        cached = host.logits([same])[0]
        dense_replay = host.logits([(values['x'], values['pos'], None, None)])[0]
        # Separate three factors: encoding images together, residual identity, projection shape.
        joined = [dict(slot, z=values['x'][lo:hi]) for slot, (lo,hi) in zip(full,raw[3],strict=True)]
        joint = host.pack(joined, q, m)
        assert torch.equal(joint[0], values['x']) and torch.equal(joint[1], values['pos'])
        joint_logits = host.model(inputs_embeds=joint[0][None], position_ids=joint[1][:,None],
                                   use_cache=False).logits[0,-1].float().clone()
        exact_input = torch.equal(joint_logits, native)
        independent = host.images(row, cache=False)
        single_equal = all(torch.equal(ft_i['z'], fresh_i['z']) and
                           torch.equal(ft_i['h16'], fresh_i['h16'])
                           for ft_i, fresh_i in zip([ft.q,*ft.refs],[independent.q,*independent.refs],strict=True))
        delta = (cached-native).abs()
        exact = (dense_replay-native).abs()
        ident = dict(joint_exact=exact_input, single_cache_exact=single_equal, view_id=row['view_id'], dense_len=len(raw[0]), native_top=int(native.argmax()),
                     cached_top=int(cached.argmax()), replay_top=int(dense_replay.argmax()),
                     dense_max=float(exact.max()), cached_max=float(delta.max()),
                     cached_option_max=float(delta[raw[2]].max()),
                     dense_embed_equal=torch.equal(raw[0], values['x']),
                     cache_embed_max=float((raw[0]-values['x']).abs().max()),
                     native_sha=tensor_hash(native), replay_sha=tensor_hash(dense_replay),
                     cached_sha=tensor_hash(cached), position_sha=tensor_hash(raw[1]))
        note(identity=ident)
        put(out, 'identity.json', ident)
        assert exact_input and single_equal
        assert torch.isfinite(native).all() and torch.isfinite(cached).all()
        assert ident['native_top'] == ident['cached_top'] == ident['replay_top']
        assert ident['dense_max'] <= 0.25 and ident['cached_option_max'] <= 0.25
        checks = {}
        for name in routes:
            slots = make_slots(ft, name, 64, [16])
            a, b = host.pack(slots, q), host.pack(slots, q, m)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
            for j, ((lo, hi), slot) in enumerate(zip(a[3], slots, strict=True)):
                assert torch.equal(a[0][lo:hi], slot['z'])
                assert hi-lo == (16 if j == 0 else (host.n if name == 'full' else 64))
                assert torch.equal(a[1][:, lo:hi], raw[1][:, raw[3][j][0]+slot['idx']])
            first = []
            hook = host.lm.layers[0].register_forward_pre_hook(lambda mod, args: first.append(args[0].shape[1]))
            try:
                logits = host.logits([a])[0]
            finally:
                hook.remove()
            assert first == [len(a[0])] and torch.isfinite(logits).all()
            checks[name] = dict(length=first[0], spans=a[3], positions=tensor_hash(a[1]),
                                input_sha=tensor_hash(a[0]), logits=logits[a[2]].tolist(),
                                source=slot_info(slots))
        put(out, 'layout.json', checks)
        slots = make_slots(ft, 'pool', 64, [16])
        empty = host.pack(slots, q)
        changed = host.pack([slots[0], dict(slots[1], z=torch.zeros_like(slots[1]['z']))], q)
        assert torch.equal(empty[1], changed[1]) and not torch.equal(empty[0], changed[0])
        pair = host.logits([empty, changed])
        change = float((pair[0]-pair[1]).abs().max())
        assert change > 0
        questions = [row['questions'][f] for f in SINGLES]
        packed = [host.pack(slots, question) for question in questions]
        separate = torch.stack([host.logits([a])[0] for a in packed])
        batched = host.logits(packed)
        pad_error = [float((x[a[2]]-y[a[2]]).abs().max())
                     for x,y,a in zip(separate, batched, packed, strict=True)]
        note(perturb_logits_max=change, batched_option_delta=pad_error,
             separate_top=separate.argmax(-1).tolist(), batched_top=batched.argmax(-1).tolist())
        assert torch.isfinite(batched).all() and max(pad_error) <= 0.5
        probe = host.images(row)
        assert torch.equal(probe.q['z'], ft.q['z']) and torch.equal(probe.q['h16'], ft.q['h16'])
    def update(model, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)
        examples = [(host.pack(slots, question, model), question) for question in questions]
        losses = task_ce(host.logits([p for p, _ in examples]), examples)
        loss = losses.mean()
        loss.backward()
        up = float(model.up.weight.grad.norm())
        down = float(model.down.weight.grad.norm())
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True))
        assert up > 0 and all(p.grad is None for p in host.model.parameters())
        optimizer.step()
        scheduler.step()
        return dict(ce=float(loss.detach()), up=up, down=down, norm=norm)
    step1 = update(m, opt, sched)
    assert step1['down'] == 0
    post = host.pack(slots, q, m)
    lo, hi = post[3][1]
    assert torch.equal(empty[0][:lo], post[0][:lo]) and torch.equal(empty[0][hi:], post[0][hi:])
    assert not torch.equal(empty[0][lo:hi], post[0][lo:hi])
    torch.save(snapshot(m, opt, sched, 1, 'smoke'), out / 'smoke.pt')
    step2 = update(m, opt, sched)
    twin = Adapter(m.name).to(host.device)
    opt2, sched2 = optimizer(twin, 1e-4)
    restore(torch.load(out / 'smoke.pt', map_location='cpu', weights_only=False), twin, opt2, sched2)
    assert torch.equal(host.pack(slots, q, twin)[0], post[0])
    step2b = update(twin, opt2, sched2)
    weight_error = max(float((a-b).detach().abs().max()) for a,b in zip(m.parameters(), twin.parameters(), strict=True))
    assert versions == [p._version for p in host.model.parameters()]
    note(step1=step1, step2=step2, resume_step2=step2b, weight_error=weight_error)
    assert step2['down'] > 0 and weight_error < 1e-6
    return dict(complete=True, identity=ident, pad_error=pad_error, change=change, step1=step1,
                step2=step2, resume_step2=step2b, weight_error=weight_error, frozen=True,
                trainable=sum(p.numel() for p in m.parameters()), n_checks=len(checks))


def check_calibration(c, rows, qpanel):
    """Calibration is read only. A joint B1 run may replay exactly the ten Q controls."""
    calibration = [r for r in rows if r['role'] == 'calibration']
    if not calibration:
        return
    assert c['action'] in ('prepare','eval') and c['fields'] == ['vis']
    assert all(r['visibility'] == 'normal' for r in calibration)
    if len(calibration) == len(rows):
        return
    from .control_score import LOCK
    expected = {f'dev{i}{s}' for i in (1,2) for s in ('','_rev','_pair','_pair_rev')}
    expected.update(('cal','cal_rev'))
    assert (c['action']=='eval' and c['micro_eval']==1 and c['require_cache']
            and c['start']==0 and c['stop'] is None and c['stride']==1
            and len(c['manifests'])==len(expected) and set(c['panels'])==expected
            and not c.get('pair_mode') and not c.get('distractors') and not c.get('swap'))
    assert {Path(p).stem:h for p,h in c['manifests'].items()}=={n:LOCK[n] for n in expected}
    assert len(rows)==2072 and len(calibration)==960
    groups = {'calibration':set(), 'design':set()}
    for r in rows:
        p = qpanel[r['questions']['vis']['question_id']]
        assert p in expected and r['role']==('calibration' if p.startswith('cal') else 'design')
        groups[r['role']].add(r['group_id'])
    assert (len(groups['calibration'])==480 and len(groups['design'])==384
            and groups['calibration'].isdisjoint(groups['design']))


def prefix_eval(host, rows, c, out, start):
    from unittest.mock import patch
    from . import learn, prefix_preserve, extra_content
    prefix_preserve.parent_config(c)
    previous = extra_content.slots, extra_content.Row
    with patch.object(extra_content, "slots", prefix_preserve.slots), \
            patch.object(extra_content, "Row", prefix_preserve.Row):
        result = learn.evaluate(host, rows, c, out, start)
    assert previous == (extra_content.slots, extra_content.Row)
    return result


def main():
    now = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', type=Path)
    out = ap.parse_args().run_dir
    c = json.loads((out / 'config.json').read_text())
    if __name__ == '__main__' and (c.get('request_suite') or c.get('timing_reference')):
        # Also bound this process when an outer terminal or dispatcher disconnects.
        import signal
        signal.alarm(min(c['timeout_seconds']-20,1720))
    torch.use_deterministic_algorithms(c.get('deterministic', True))
    seed_all(c['seed'])
    disk(4 << 30)
    manifests = c['manifests']
    if c["action"]=="train" and c.get("label", "").startswith("A13-"):
        from .specialist_train import precheck as check_specialist
        check_specialist(c)
    elif c.get("tail_seeds"):
        from .tail_seeds import precheck as check_tail_seeds
        check_tail_seeds(c)
    elif c.get("null_gradient"):
        from .null_gradient import precheck as check_gradient
        check_gradient(c)
    elif c.get("large_fork") or (c["action"]=="train" and any(
            Path(f).stem.startswith("large_") for f in manifests)):
        from .large_fork import precheck as check_large
        check_large(c)
    elif c.get("projection_decay"):
        from .projection_decay import precheck as check_decay
        check_decay(c)
    elif c.get("axis_fork"):
        from .axis_fork import precheck as check_axis
        check_axis(c)
    elif c.get("view_fork"):
        from .view_fork import precheck as check_view
        check_view(c)
    elif c.get("balance_fork") or (c["action"]=="train" and any(
            Path(f).stem.startswith("balance_") for f in manifests)):
        from .balance_fork import precheck as check_balance_fork
        check_balance_fork(c)
    elif c.get("tilt_train") or (c["action"]=="train" and c.get("label", "").startswith("DScale10-")):
        from .tilt_train import precheck as check_tilt_train
        check_tilt_train(c)
    elif c.get("rate_scale_fork"):
        from .rate_scale_fork import precheck as check_rate_scale_fork
        check_rate_scale_fork(c)
    elif c.get("scale_fork") or (c["action"]=="train" and any(
            Path(f).stem.startswith("scale_") for f in manifests)):
        from .scale_fork import precheck as check_fork
        check_fork(c)
    if c.get("specialist_blend") or c.get("label", "").startswith("A13d-"):
        from .specialist_blend import validate as check_blend
        check_blend(c)
    elif c.get("projection_shift") or c.get("label","").startswith("V7d-"):
        from .projection_shift import validate as check_shift
        check_shift(c)
    elif c.get("specialist_probe"):
        from .specialist_probe import precheck
        precheck(c)
    elif c.get("peak_probe"):
        from .peak_probe import precheck
        precheck(c)
    elif c.get("gradient_probe"):
        from .gradient_probe import precheck
        precheck(c)
    elif c.get("temporal_shift") or c.get("label", "").startswith("V7f-"):
        from .temporal_shift import validate as check_temporal_shift
        check_temporal_shift(c)
    elif c.get("average_probe") or c.get("label", "").startswith("DScale5e-"):
        from .average_probe import precheck as check_average_probe
        check_average_probe(c)
    elif c.get("horizon_probe") or c.get("label", "").startswith("DScale5c-"):
        from .horizon_probe import precheck as check_horizon_probe
        check_horizon_probe(c)
    elif c.get("large_probe"):
        from .large_probe import precheck
        precheck(c)
    elif c.get("axis_probe"):
        from .axis_probe import precheck
        precheck(c)
    elif c.get("view_probe"):
        from .view_probe import precheck
        precheck(c)
    elif c.get("tilt_probe") or (c["action"]=="eval" and c.get("label", "").startswith("DScale10-")):
        from .tilt_probe import precheck as check_tilt_probe
        check_tilt_probe(c)
    elif c.get("tail_probe"):
        from .tail_probe import precheck as check_tail_probe
        check_tail_probe(c)
    elif c.get("seed_probe"):
        from .seed_probe import precheck
        precheck(c)
    elif c.get("balance_probe"):
        from .balance_probe import precheck as check_balance_probe
        check_balance_probe(c)
    elif c.get("rate_scale_probe"):
        from .rate_scale_probe import precheck as check_rate_scale_probe
        check_rate_scale_probe(c)
    elif c.get("scale_probe"):
        from .scale_probe import precheck
        precheck(c)
    elif c.get("rate_probe"):
        from .rate_probe import precheck
        precheck(c)
    elif c.get("fit_probe") or any(Path(f).stem in ("a6_select", "a6_recheck") or h in
            ("46df531941b3d9990a877d1cdf3c593f7ed5b05cf24765bb9fad728c8a322f3d",
             "6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2")
            for f,h in manifests.items()):
        from .fit_probe import precheck
        precheck(c)
    rows = []
    qpanel = {}
    for file, sha in manifests.items():
        assert digest(file) == sha
        panel = load_rows(file)
        if c['action']=='eval' and len(manifests)>1 and Path(file).stem=='pair_dev':
            from .multiview import grouped_pairs, flat_views
            assert c.get('pair_orders')=='both' and 'pair_mode' not in c
            assert c['start']==0 and c['stop'] is None and c['stride']==1
            pairs = grouped_pairs(panel)
            panel = flat_views(pairs) + flat_views(pairs,reverse=True)
        if c['action']=='eval' and len(manifests)>1:
            for row in panel:
                if c.get('distractors'):
                    from .distractors import LOCKS, variants
                    assert LOCKS[Path(file).stem]==manifests[file]
                    questions=[q for v,f,q in variants(row)]
                else:
                    questions=row['questions'].values()
                for q in questions:
                    qid = q['question_id']
                    assert qid not in qpanel
                    qpanel[qid] = Path(file).stem
        rows += panel
    paired = 'pair_mode' in c
    if paired:
        from .multiview import grouped_pairs, flat_views
        assert len(manifests)==1
        if 'pair_fields' in c:
            assert c['action']=='train' and c['fields']==list(SINGLES)
            assert Path(next(iter(manifests))).stem=='pair_train'
            assert c['start']==0 and c['stop'] is None and c['stride']==1
        else:
            assert c['fields']==['vis']
        rows = grouped_pairs(rows)
        nested = rows
        rows = flat_views(rows)
    check_calibration(c, rows, qpanel)
    if c.get("context_field_cache"):
        from .context_field import SHA, PANEL, support_rows
        assert (c["context_field_cache"]=="training-supports-v1" and c["panels"]==[PANEL] and
                c["action"]=="prepare" and not c.get("require_cache") and c["k"]==64 and
                list(manifests.values())==[SHA] and c["routes"]==["wide"] and
                c["slots"]==[0] and c["ref_k"]==[16] and c["taps"]==[16] and c["side"]==448 and
                c["start"]==0 and c["stop"] is None and c["stride"]==1 and
                not any(c.get(k) for k in ("resolution","tile_views","tile_factor","pixel_mirror",
                    "vision_position","reference_factor","map_factor","fit_gate","init","context_transfer")))
        rows=support_rows(rows)
    assert all(r['role'] in ('train', 'design', 'calibration') and r['support_role'] == ('train' if r['role']=='train' else 'bank')
               for r in rows)
    if paired:
        rows = nested[c['start']:c['stop']:c['stride']]
        assert rows and c['stride'] == 1
        if c['action']!='train':
            if c.get('pair_orders')=='both':
                assert c['action']=='eval' and not c.get('pair_reverse')
                rows = flat_views(rows) + flat_views(rows,reverse=True)
                assert len({r['questions']['vis']['question_id'] for r in rows}) == len(rows)
            else:
                rows = flat_views(rows,reverse=c.get('pair_reverse',False))
    else:
        rows = rows[c['start']:c['stop']:c['stride']]
    assert rows and c['soft_limit'] <= 1620
    if c['action'] == 'train':
        assert all(r['role'] == 'train' for r in (flat_views(rows) if paired else rows))
    note(run_id=out.name, action=c['action'], items=len(rows), device=os.environ['CUDA_VISIBLE_DEVICES'])
    host = Host(c['side'], c['taps'])
    if c.get('resolution'):
        from .resolution import ResolutionHost
        assert c['action'] in ('smoke','eval') and c['slots']==[0] and not c['require_cache']
        assert c['taps']==[16] and c['ref_k']==[16] and c['k']==64
        host = ResolutionHost(host, c['resolution'])
        if c['action']=='eval':
            assert set(c['routes']) <= {'wide','global','div','pool','full'}
            put(out, 'preprocess.json',[host.trace(r) for r in rows])
    if c.get('pixel_mirror'):
        from .pixel_mirror import PixelMirrorHost
        assert c['action'] in ('prepare','eval') and c['slots']==[0] and c['taps']==[16]
        assert c['ref_k']==[16] and c['side']==448 and c['k']==64 and c['routes']==['wide']
        assert c['panels']==['dev1','dev2'] and not any(c.get(key) for key in
               ('resolution','bridge','mass_base','spatial','prefix_distance','pool','math_lm'))
        assert (c['action']=='eval')==c['require_cache']
        host = PixelMirrorHost(host,c['pixel_mirror'])
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get("vision_subset"):
        from .vision_subset import activate
        activate(c)
    if c.get("vision_position"):
        from .vision_position import validate, VisionPositionHost
        validate(c)
        assert not any(c.get(key) for key in ("coordinate_edit","tile_factor","key_access","selector"))
        host=VisionPositionHost(host,c["vision_position"],prepare=c["action"]=="prepare")
        put(out,"preprocess.json",[host.trace(r) for r in rows])
    if c.get("context_field_cache"):
        from .tile_views import TileHost
        host=TileHost(host,"WT")
        put(out,"preprocess.json",[host.trace(r) for r in rows])
    if c.get('tile_views'):
        from .tile_views import TileHost
        assert c['action'] in ('prepare','eval') and c['slots']==[0] and c['taps']==[16]
        assert c['ref_k']==[16] and c['side']==448 and c['k']==64
        if c.get('coordinate_edit'):
            from .coordinate_edit import validate
            validate(c)
        else:
            assert c['routes']==['wide','pool']
        assert c['panels']==['dev1','dev2'] and not any(c.get(key) for key in
               ('resolution','bridge','mass_base','spatial','prefix_distance','pool','math_lm',
                'pixel_mirror','control','route_k','distractors','exchange_labels','context_control',
                'fit_gate','pair_mode','reference_factor','swap','order'))
        assert c.get('feature') in (None,'map') and (c['action']=='eval')==c['require_cache']
        if c['action']=='prepare':
            assert c['tile_views']=='TT' and 'init' not in c
        else:
            assert c['start']==0 and c['stop'] is None and c['stride']==1 and c['micro_eval']==4
        host = TileHost(host,c['tile_views'])
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get("context_residual"):
        from .residual_deploy import ResidualHost
        host=ResidualHost(host,c)
        put(out,"preprocess.json",[host.trace(r) for r in rows])
    if c.get("context_template"):
        from .context_template import validate, TemplateHost
        validate(c)
        host=TemplateHost(host,c)
        put(out,"preprocess.json",[host.trace(r) for r in rows])
    if c.get('context_transfer'):
        from .context_transfer import validate, ContextHost
        validate(c)
        host=ContextHost(host)
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get('tile_factor'):
        from .tile_factor import validate, TileFactorHost
        validate(c)
        host=TileFactorHost(host)
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get('reference_factor'):
        from .reference_factor import validate, ReferenceFactorHost
        validate(c)
        assert not c.get('tile_views') and not c.get('math_lm')
        assert c['start']==0 and c['stop'] is None and c['stride']==1
        host=ReferenceFactorHost(host,c['reference_factor'])
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get('rank_transport'):
        from .rank_transport import validate, RankTransportHost
        validate(c)
        assert not any(c.get(k) for k in ('tile_views','math_lm','reference_factor','map_factor','w2'))
        assert c['start']==0 and c['stop'] is None and c['stride']==1
        host=RankTransportHost(host,c['rank_transport'])
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get('map_factor'):
        from .map_factor import validate, MapFactorHost
        validate(c)
        assert not c.get('tile_views') and not c.get('math_lm') and not c.get('reference_factor')
        assert c['start']==0 and c['stop'] is None and c['stride']==1
        host=MapFactorHost(host,c['map_factor'])
        put(out,'preprocess.json',[host.trace(r) for r in rows])
    if c.get('math_lm'):
        host.math_lm = True
    seed_all(c['seed'])
    action = c['action']
    if c.get("offset_version"):
        assert action=="eval" and not paired
        from .offset_intervention import evaluate as fn
    elif c.get("specialist_blend"):
        assert action=="eval" and not paired
        from .specialist_blend import evaluate as fn
    elif c.get("specialist_probe"):
        assert action=="eval" and not paired
        from .specialist_probe import evaluate as fn
    elif c.get("peak_probe"):
        assert action=="eval" and not paired
        from .peak_probe import evaluate as fn
    elif c.get("gradient_probe"):
        assert action=="eval" and not paired
        from .gradient_probe import evaluate as fn
    elif c.get("temporal_shift"):
        assert action=="eval" and not paired
        from .temporal_shift import evaluate as fn
    elif c.get("average_probe"):
        assert action=="eval" and not paired
        from .average_probe import evaluate as fn
    elif c.get("horizon_probe"):
        assert action=="eval" and not paired
        from .horizon_probe import evaluate as fn
    elif c.get("large_probe"):
        assert action=="eval" and not paired
        from .large_probe import evaluate as fn
    elif c.get("axis_probe"):
        assert action=="eval" and not paired
        from .axis_probe import evaluate as fn
    elif c.get("view_probe"):
        assert action=="eval" and not paired
        from .view_probe import evaluate as fn
    elif c.get("tilt_probe"):
        assert action=="eval" and not paired
        from .tilt_probe import evaluate as fn
    elif c.get("tail_probe"):
        assert action=="eval" and not paired
        from .tail_probe import evaluate as fn
    elif c.get("seed_probe"):
        assert action=="eval" and not paired
        from .seed_probe import evaluate as fn
    elif c.get("balance_probe"):
        assert action=="eval" and not paired
        from .balance_probe import evaluate as fn
    elif c.get("rate_scale_probe"):
        assert action=="eval" and not paired
        from .rate_scale_probe import evaluate as fn
    elif c.get("scale_probe"):
        assert action=="eval" and not paired
        from .scale_probe import evaluate as fn
    elif c.get("rate_probe"):
        assert action=="eval" and not paired
        from .rate_probe import evaluate as fn
    elif c.get("fit_probe"):
        assert action=="eval" and not paired
        from .fit_probe import evaluate as fn
    elif c.get("extra_content")=="prefix":
        assert action=="eval" and not paired
        fn=prefix_eval
    elif c.get("projection_shift"):
        assert action=="eval" and not paired
        from .projection_shift import evaluate as fn
    elif c.get("decay_exchange"):
        assert action=="eval" and not paired
        from .decay_exchange import evaluate as fn
    elif c.get("tune_exchange"):
        assert action=="eval" and not paired
        from .tune_exchange import evaluate as fn
    elif c.get("null_gradient"):
        assert action=="train" and not paired
        from .null_gradient import train as fn
    elif c.get("large_fork"):
        assert action=="train" and not paired
        from .large_fork import train as fn
    elif c.get("projection_decay"):
        assert action=="train" and not paired
        from .projection_decay import train as fn
    elif c.get("axis_fork"):
        assert action=="train" and not paired
        from .axis_fork import train as fn
    elif c.get("view_fork"):
        assert action=="train" and not paired
        from .view_fork import train as fn
    elif c.get("balance_fork"):
        assert action=="train" and not paired
        from .balance_fork import train as fn
    elif c.get("tilt_train"):
        assert action=="train" and not paired
        from .tilt_train import train as fn
    elif c.get("rate_scale_fork"):
        assert action=="train" and not paired
        from .rate_scale_fork import train as fn
    elif c.get("scale_fork"):
        assert action=="train" and not paired
        from .scale_fork import train as fn
    elif c.get("tail_seeds"):
        assert action=="train" and not paired
        from .tail_seeds import train as fn
    elif c.get("schedule"):
        assert action=="train" and not paired
        from .schedule_train import train as fn
    elif c.get("attribute_change"):
        assert action=="train" and not paired
        from .attribute_change import train as fn
    elif c.get("receiver"):
        assert action in ("train","eval","smoke") and not paired
        from .receiver_worker import run as fn
    elif action in ('train', 'eval'):
        from .learn import train, evaluate
        fn = train if action == 'train' else evaluate
        if paired and action == 'train':
            from .multiview import train_pairs
            fn = train_pairs
    elif action=='timing':
        if c.get("request_suite"):
            from .request_timing import measure
        elif c.get("timing_reference"):
            assert c["timing_reference"]=="resident-vision-v1" and not c.get("timing_stages")
            from .timing_reference import measure
        elif c.get("timing_stages"):
            assert c["timing_stages"]=="dual-clock-v1"
            from .timing_stages import measure
        else:
            from .timing import measure
        fn=measure
    elif action=='prepare' and c.get('request_suite'):
        from .request_legacy import build as fn
    elif action=='prepare' and c.get('context_fit'):
        from .context_fit import freeze as fn
    elif action=='prepare' and c.get('hidden_reference'):
        from .hidden_reference import prepare as fn
    elif action=='prepare' and c.get('fit_gate'):
        from .r69_fit import fit
        fn=fit
    else:
        fn = dict(prepare=prepare, smoke=smoke)[action]
    try:
        result = fn(host, rows, c, out, now)
    except torch.cuda.OutOfMemoryError:
        put(out,'oom.json',dict(peak_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved(),action=action))
        raise
    if qpanel and result['complete']:
        from contextlib import ExitStack
        assert set(qpanel.values()) == set(c['panels'])
        with ExitStack() as stack, (out/'pred.jsonl').open() as pred:
            streams = {p:stack.enter_context((out/f'panel-{p}.jsonl').open('x')) for p in c['panels']}
            counts = {p:0 for p in c['panels']}
            for line in pred:
                key = qpanel[json.loads(line)['question_id']]
                streams[key].write(line)
                counts[key] += 1
        assert all(counts.values()) and sum(counts.values()) == result['predictions']
        result['panels'] = counts
    torch.cuda.synchronize()
    if c.get("vision_position"):
        put(out,"vision_trace.json",host.position_trace)
        n=len(host.position_trace)
        result["position_calls"]=host.position_calls
        assert not result.get("complete") or n==len(rows)
        if c["action"]=="eval":
            assert host.hits==(2 if c["vision_position"]=="identity" else 3)*n
            assert host.position_calls==host.writes==0
        elif c["vision_position"]=="zero":
            assert host.position_calls==n and host.hits==2*n and host.writes==0
        else:
            assert host.hits+host.position_calls==3*n and host.writes<=host.position_calls
    if c.get("context_template") or c.get("context_residual"):
        result["tile_calls"]=host.tile_calls
        assert host.hits==2*len(rows) and host.writes==host.tile_calls==0
    if c.get("context_field_cache"):
        result["tile_calls"]=host.tile_calls
        assert host.tile_calls==4*host.writes and host.hits+host.writes==2*result["processed"]
    if c.get('tile_factor') or c.get('context_transfer'):
        result["tile_calls"]=host.tile_calls
        assert host.hits==3*len(rows) and host.writes==host.tile_calls==0
    if c.get('reference_factor') or c.get('map_factor') or c.get('rank_transport'):
        assert host.hits==3*len(rows) and host.writes==0
    if c.get('tile_views'):
        result['tile_calls']=host.tile_calls
        if c['action']=='eval':
            assert host.tile_calls==host.writes==0
    result.update(items=len(rows), cache_hits=host.hits, cache_writes=host.writes,
                  wall_s=time.monotonic()-now, peak_bytes=max(result.get("total_peak",0),torch.cuda.max_memory_allocated()),
                  peak_reserved=torch.cuda.max_memory_reserved(), disk_available=disk())
    note(**result)
    put(out, 'result.json', result)
    if not result['complete']:
        sys.exit(75)


def wait_for_timing_card():
    """Import the CPU stack while the original reservation is still active."""
    directory = Path(sys.argv[1])
    config = json.loads((directory/'config.json').read_bytes())
    from .serial_timing import ALLOWED, require, timing_job
    require(__debug__ and timing_job(config) and not torch.cuda.is_initialized(), 'invalid CPU preflight')
    (directory/'cpu_ready').touch(exist_ok=False)
    if sys.stdin.buffer.readline()!=b'begin\n':
        raise RuntimeError('timing handoff cancelled')
    request = json.loads((directory/'request.json').read_bytes())
    state = request['state']
    require(request['gpu'] in ALLOWED and not state['pids'] and state['mem']<500 and state['util']<=5
            and request['worker_pid']==os.getpid() and os.environ['CUDA_VISIBLE_DEVICES']==state['uuid']
            and request['config_sha256']==digest(directory/'config.json'), 'invalid timing handoff')
    # A driver query can leave context creation deferred until loading the weights.
    # Confirm the sole device can actually execute a transfer before CPU-side setup.
    torch.cuda.init()
    require(torch.cuda.device_count()==1, 'unexpected visible devices')
    probe = torch.zeros((), device='cuda:0', dtype=torch.uint8)
    require(probe.item()==0, 'device readiness probe')
    del probe
    torch.cuda.empty_cache()


if __name__ == '__main__':
    if os.environ.pop('LT_TIMING_WAIT',None)=='1':
        wait_for_timing_card()
    main()
