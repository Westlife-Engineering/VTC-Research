"""Bind P17 geometry to signed parents and execute independently prepared B1 arms."""

from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

import site_plan as plan
import site_routes as routes
import features6
from cache_maps import ORDERS, open_column, path_for
from common6 import ALL, cohort, digest, hashfile, keyset, load, put, require, run_dir, verify_entry
from contract6 import packet, read_row, recover, save_row, unpack
from nested_reference import paths as scale_paths, read as scales
from normal_support import AR, LAYERS, reference
from novel_routes import signal as nested_signal
from policy import FORMULA
from stage6 import read_index
from worker6 import Session, compare_inputs, trace_identity, trace_positions, validate_replay


IDENTITY = ('source', 'category', 'split', 'id', 'group_id')
REPLY = ('selected', 'position_hash', 'yes', 'no', 's', 'raw', 'first_id', 'generated_ids',
         'nt', 'stop', 'layer_lengths', 'kv_shape', 'kv_bytes')


def identity(sample, row):
    return row['image'] == sample['sha256'] and all(row[k] == sample[k] for k in IDENTITY)


def provenance(rec, row):
    return dict(run=row['run'], sha=rec['sha'])


def AP192(a16, template):
    """Evaluate the original FP32 expression in its archived operation order."""
    require(a16.shape == template.shape == (576,) and a16.dtype == template.dtype == np.float32,
            'wrong AP maps')
    return a16 * (np.float32(.5) + np.float32(.5) * template)


def baseline_checks(ap, signal, order, archived_u53=None):
    np.testing.assert_array_equal(routes.ap192_order(ap), order)
    top = np.argsort(-signal, kind='stable')[:6]
    retained = int(np.isin(top, order).sum())
    if archived_u53 is not None:
        require(retained / 6 == archived_u53, 'query U53 mismatch')
    return retained


def same_set_evidence(controls, outputs):
    """All identical 192-row inputs must have identical positions and answers."""
    require(set(controls).isdisjoint(outputs), 'duplicate SITE response name')
    groups, requests = {}, {}
    for arm, out in (*sorted(controls.items()), *sorted(outputs.items())):
        if arm in controls and len(out['selected']) != 192:
            require(arm == 'D' and len(out['selected']) == 576, 'unexpected control budget')
            continue
        verify_entry(out, 192)
        key = tuple(out['selected'])
        response = tuple(out[k] for k in REPLY)
        require(requests.setdefault(key, response) == response, f'different readout on identical input: {arm}')
        groups.setdefault(key, []).append(arm)
    return dict(aliases={arm: [other for other in groups[tuple(outputs[arm]['selected'])] if other != arm]
                         for arm in outputs}, distinct_inputs=len(groups))


def normal_membership(sample, refs, held):
    require(0 <= held < len(refs) and sample == refs[held], 'wrong whole-image holdout')
    remain = refs[:held] + refs[held + 1:]
    require(remain and all(sample[k] not in {r[k] for r in remain}
                           for k in ('id', 'group_id', 'sha256', 'pixel_sha')), 'held-out image remains in library')
    return dict(membership=keyset(remain), template=remain[0]['id'],
                excluded=dict(id=sample['id'], group_id=sample['group_id'],
                              merger_rows=[held * 576, (held + 1) * 576],
                              block_rows=[held * 2304, (held + 1) * 2304]))


@lru_cache(maxsize=2)
def query_geometry(ds, phase):
    """Use the full signed phase, including smoke in the KSDD2 dev geometry."""
    ap, signal = routes.partition_inputs(ds, phase)
    orders = open_column(ds, phase, 'order')[:, ORDERS.index('AP192')]
    rows = cohort(ds, phase)[1]
    folder = run_dir(plan.P11)
    u = load(folder / 'accepted.json')
    directory = path_for(ds, phase)
    file = folder / (directory.name + '.npy')
    require(u['keys'][file.name] == keyset(rows)
            and u['outputs'][file.name] == hashfile(file)
            and u['design']['raw'][directory.name] == hashfile(run_dir(directory.name) / 'accepted.json')
            and u['design']['criteria'][53] == dict(utility='U53', anomaly='top', beta=0., weight=6)
            and u['design']['files']['utilities.py'] == hashfile(plan.DIR.parent / 'matched/utilities.py'),
            'unbound P11 geometry')
    matrix = np.load(file, mmap_mode='r', allow_pickle=False)
    require(matrix.dtype == np.float64 and matrix.shape == (len(rows), 59, len(FORMULA)),
            'unexpected P11 utility layout')
    bindings = dict(maps=hashfile(directory / 'receipt.json'), p11=hashfile(folder / 'accepted.json'),
                    p11_matrix=u['outputs'][file.name])
    return {s['id']: i for i, s in enumerate(rows)}, rows, ap, signal, orders, matrix[:, 53, FORMULA.index('AP192')], bindings


@lru_cache(maxsize=28)
def normal_geometry(ds, cat):
    return reference(ds, cat), scales(ds, cat), dict(
        loo=hashfile(AR / 'library' / f'{ds}-{cat}' / 'accepted.json'), nested=hashfile(scale_paths(ds, cat)[1]))


class Parents:
    """Common parent joins used by the producer and independent acceptance pass."""

    def __init__(self, base, history):
        self.base = base
        self.history = history
        self.indexes = {}

    def index(self, name, *, query=False):
        if name not in self.indexes:
            folder = run_dir(name)
            if query:
                data = read_index(name, self.base)
            else:
                rec = load(folder / 'accepted.json')
                file = folder / 'index.json'
                require(rec['run'] == folder.name and hashfile(file) == rec['index_sha256'],
                        'unsigned normal index')
                data = load(file)
            self.indexes[name] = data
        return self.indexes[name]

    def query(self, sample, phase):
        ds = sample['source']
        name = plan.original(phase, ds)
        key = sample['id']
        r = self.index(name, query=True)[key]
        prior = read_row(r)
        old = self.history.get(sample)
        require(identity(sample, prior) and prior['stamp'] == self.base
                and prior['mapping'] == old['mapping'] and prior['bank'] == old['bank'], 'query parent identity')
        part = 'dev' if phase == 'smoke' else phase
        if phase == 'smoke':
            require(self.index('dev', query=True)[key] == r, 'smoke parent differs from signed dev geometry')
        locations, rows, ap, signals, orders, u53, bindings = query_geometry(ds, part)
        i = locations[key]
        require(rows[i] == sample, 'signed cache row identity')
        require(packet(ap[i]) == prior['signals']['ap192'], 'signed raw AP192 bytes differ')
        np.testing.assert_array_equal(orders[i], prior['outputs']['AP192']['selection_order'])
        retained = baseline_checks(ap[i], signals[i], orders[i], u53[i])
        lineage = dict(e006=provenance(r, prior), e005={k: old[k] for k in ('run', 'shard', 'first_line')},
                       geometry=dict(bindings, partition=part, row=i))
        controls = old['arms'] | prior['outputs']
        values = {a: output['s'] for a, output in controls.items()} | prior['direct']
        require(set(values) == set(ALL), 'original 64-arm raw inventory')
        return dict(mapping=prior['mapping'], bank=prior['bank'], library=prior['library'],
                    ap=ap[i], signal=signals[i], order=orders[i], baseline_top6=retained, ancestry=lineage,
                    controls=controls, held=None, normal=None, a16=None, ref16=None,
                    old=old, original_values=[values[a] for a in ALL])

    def normal(self, sample, held):
        ds, cat = sample['source'], sample['category']
        names = plan.NORMAL, plan.P5, plan.P16
        membership = normal_membership(sample, plan.products()[ds, cat], held)
        key = plan.reference_key(sample, held)
        one_rec, five_rec, joined = (self.index(name)[key] for name in names)
        p16_rec = joined['fresh']
        one, five, expanded = (read_row(rec) for rec in (one_rec, five_rec, p16_rec))
        require(joined['p1'] == one_rec and joined['p5'] == five_rec and joined['held'] == held
                and joined['image'] == sample['sha256'] and five['parent_row'] == one_rec['sha']
                and five['parent_run'] == one['run'] and expanded['sources'] == dict(p1=one_rec['sha'], p5=five_rec['sha'])
                and all(identity(sample, row) for row in (one, five, expanded))
                and one['excluded'] == five['held'] == expanded['held'] == held
                and one['mapping'] == five['mapping'] == expanded['mapping']
                and one['library'] == five['library'] == expanded['library']
                and one['template'] == expanded['template'] == membership['template']
                and one['membership'] == expanded['membership'] == membership['membership']
                and expanded['excluded'] == membership['excluded'], 'mismatched normal image parents')
        cpu, scale, receipts = normal_geometry(ds, cat)
        maps = {k: unpack(one['maps'][k]) for k in (f'a2_block{layer}' for layer in LAYERS)}
        np.testing.assert_allclose(np.stack(list(maps.values())), cpu[held, 1:4], rtol=0, atol=1.e-4)
        field = nested_signal(maps, scale[held + 1])
        evidence = expanded['evidence']
        require(all(evidence['maps'][k] == one['maps'][k] for k in maps), 'P16 three-layer map mismatch')
        ref16 = unpack(evidence['maps']['ref16'])
        a16 = maps['a2_block16']
        ap = AP192(a16, ref16)
        require(evidence['native_maps']['ap192'] == digest(packet(ap)), 'P16 AP raw-score mismatch')
        order = one['outputs']['AP192']['selection_order']
        retained = baseline_checks(ap, field, order)
        controls = one['outputs'] | five['outputs'] | expanded['outputs']
        require(joined['missing'] == expanded['missing'] and set(controls).isdisjoint(joined['missing'])
                and len(controls) == sum(len(row['outputs']) for row in (one, five, expanded))
                == 225 - len(joined['missing']),
                'duplicate normal parent endpoint')
        lineage = dict(p1=provenance(one_rec, one), p5=provenance(five_rec, five),
                       p16=provenance(p16_rec, expanded), geometry=dict(receipts, scale_row=held + 1))
        return dict(mapping=one['mapping'], bank=expanded['bank'], library=one['library'],
                    ap=ap, signal=field, order=order, baseline_top6=retained, ancestry=lineage,
                    controls=controls, held=held, normal=membership, a16=a16, ref16=ref16, old=None)

    def get(self, sample, phase, held):
        return self.query(sample, phase) if held is None else self.normal(sample, held)


def check_normal_gpu(inp, blocks, bank, expected):
    """Exclude all held-image rows before computing A16 and the first-template map."""
    held = expected['held']
    require(torch.equal(inp.visual_tokens, bank.merger[held * 576:(held + 1) * 576]), 'held merger differs')
    for n in LAYERS:
        require(torch.equal(features6.normalize(blocks[n]), bank.layers[n][held * 2304:(held + 1) * 2304]),
                f'held block {n} or raster order differs')
    block = bank.layers[16]
    reduced = torch.cat((block[:held * 2304], block[(held + 1) * 2304:]), dim=0)
    first = int(held == 0)
    require(len(reduced) == len(block) - 2304 and torch.equal(reduced[:2304], block[first * 2304:(first + 1) * 2304]),
            'wrong reduced normal bank or retained template')
    a16, ref16 = features6.patch_scores(blocks[16], reduced, need_template=True)
    a16, ref16 = a16.cpu().numpy(), ref16.cpu().numpy()
    np.testing.assert_array_equal(a16, expected['a16'])
    np.testing.assert_array_equal(ref16, expected['ref16'])
    ap = AP192(a16, ref16)
    require(packet(ap) == packet(expected['ap']), 'reduced-bank AP192 bytes differ')
    baseline_checks(ap, expected['signal'], expected['order'])
    return ap


class Site(Session):
    def __init__(self, experiment):
        from verification.archived import install

        require(experiment == plan.check(), 'wrong SITE scientific seal')
        parent = install()
        require(parent == plan.original_stamp(), 'wrong E006 archive')
        super().__init__(parent)
        self.protocol = experiment
        self.parents = Parents(parent, self.history)

    def infer(self, sample, inp, arm, order):
        self.selected = torch.as_tensor(order, device=self.device, dtype=torch.long)
        spec = self.specs.Arm(label=arm, mode='E6', k=192)
        hidden, info = self.engine.prefill(sample, inp, spec, trace=True)
        answer = self.engine.decode(hidden, sample, trace=True)
        del hidden
        output = self.base.cpu({**info, **answer})
        verify_entry(output, 192)
        require(output['selection_order'] == order.tolist(), f'wrong selection order: {arm}')
        return output

    def prepare(self, sample, bank, phase, expected, fresh):
        normal = expected['held'] is not None
        inp, mapping, blocks = self.vision(sample, verify=normal or fresh or phase == 'smoke',
                                          capture=normal or fresh or phase == 'smoke')
        require(mapping == expected['mapping'] and bank.signature == expected['library']
                and bank.hash == expected['bank'], 'original visual, positions or library changed')
        if normal:
            ap = check_normal_gpu(inp, blocks, bank, expected)
        else:
            compare_inputs(sample, mapping, expected['old'], bank)
            ap = expected['ap']
        return inp, mapping, ap

    def score(self, sample, bank, phase, held):
        start = perf_counter()
        expected = self.parents.get(sample, phase, held)
        inp, mapping, ap = self.prepare(sample, bank, phase, expected, False)
        prepared = perf_counter()
        orders, diagnostics = routes.choose(ap, expected['signal'])
        routed = perf_counter()
        outputs, durations = {}, {}
        for arm in routes.ARMS:
            tick = perf_counter()
            outputs[arm] = self.infer(sample, inp, arm, orders[arm])
            durations[arm] = perf_counter() - tick
        trace_positions(inp, dict(mapping=mapping, arms=expected['controls'] | outputs))
        trace_identity(self.engine, inp, self.base, mapping)
        same = same_set_evidence(expected['controls'], outputs)
        scored = perf_counter()
        repeats = {}
        if plan.reverse_required(sample, phase, held):
            again, remap, reap = self.prepare(sample, bank, phase, expected, True)
            np.testing.assert_array_equal(reap, ap)
            other, recheck = routes.choose(reap, expected['signal'])
            require(remap == mapping and diagnostics == recheck, 'reverse routing changed')
            for arm in reversed(routes.ARMS):
                reply = self.infer(sample, again, arm, other[arm])
                validate_replay(reply, outputs[arm], arm)
                repeats[arm] = digest(reply)
            trace_identity(self.engine, again, self.base, remap)
        return dict(mapping=mapping, bank=bank.hash, library=bank.signature, held=held,
                    normal=expected['normal'], ancestry=expected['ancestry'], same_sets=same,
                    baseline=dict(ap=packet(ap), order=list(map(int, expected['order'])),
                                  signal=packet(expected['signal']), top6=expected['baseline_top6']),
                    outputs=outputs, diagnostics=diagnostics, forward_order=list(outputs),
                    repeats=repeats, reverse_order=list(repeats),
                    timings=dict(input=prepared - start, routing=routed - prepared, readout=scored - routed,
                                 reverse=perf_counter() - scored, by_arm=durations))

    @torch.inference_mode()
    def run(self, task):
        started = time()
        job, key, fp = (task[k] for k in ('job', 'key', 'fingerprint'))
        require(fp == digest(job) and self.protocol == plan.check(False), 'changed SITE task')
        group = plan.check_job(job, key, self.protocol)
        ds, cat, phase = job['dataset'], job['category'], job['phase']
        folder = Path(task['attempt'])
        torch.cuda.reset_peak_memory_stats()
        bank = self.load_bank(ds, cat)
        require(bank.signature == job['reference']['bank'], 'wrong elected library')
        self.engine.bank = None
        load_seconds = time() - started
        rows = []
        for i, sample in enumerate(group):
            tick = time()
            held = job['start'] + i if phase == 'normal' else None
            record = recover(folder, i, sample, fp)
            if record is None:
                payload = self.score(sample, bank, phase, held)
                row = dict(image=sample['sha256'], run=job['run'], experiment=self.protocol,
                           fingerprint=fp, phase=phase, **{k: sample[k] for k in IDENTITY},
                           physical=task['physical'], uuid=task['uuid'], start=tick, end=time(), **payload)
                record = save_row(folder, i, row, fp)
            else:
                saved = read_row(record)
                require(identity(sample, saved) and saved['held'] == held and saved['phase'] == phase
                        and saved['experiment'] == self.protocol and saved['run'] == job['run']
                        and saved['library'] == bank.signature, 'wrong recovered SITE row')
            rows.append(record)
            print(key, i + 1, len(group), record['sha'][:12], round(time() - tick, 3), time(), flush=True)
        torch.cuda.synchronize()
        require(self.protocol == plan.check(False) and group == plan.check_job(job, key, self.protocol)
                and [r['id'] for r in rows] == [s['id'] for s in group], 'SITE task changed during execution')
        put(folder / 'done.json', dict(key=key, experiment=self.protocol, run=job['run'], phase=phase,
                                     fingerprint=fp, dataset=ds, category=cat, keys=keyset(group),
                                     images=len(group), rows=rows, bank=bank.signature,
                                     physical=task['physical'], uuid=task['uuid'], pid=os.getpid(),
                                     start=started, end=time(), load_seconds=load_seconds,
                                     peak_allocated=torch.cuda.max_memory_allocated(),
                                     peak_reserved=torch.cuda.max_memory_reserved()))
