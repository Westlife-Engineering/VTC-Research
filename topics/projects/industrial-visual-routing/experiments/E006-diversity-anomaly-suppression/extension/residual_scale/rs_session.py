"""Bind P25 to signed per-image inputs and run each new B1 readout independently."""

import json
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from extension.residual_scale import rs_plan as plan
from adaptive.bank_response import drop
from common6 import ALL, digest, encode, keyset, put, require, run_dir, verify_entry
from contract6 import pack_edges, packet, read_row, recover, save_row
from design import ADDED
from en_audit import read_join
import en_d1
from en_session import parent_indexes, parent_rows
import features6
from response_audit import responses
from site_session import IDENTITY, Site, identity, normal_membership, same_set_evidence
from worker6 import Session, compare_inputs, trace_identity, trace_positions, validate_replay

CELLS = 576
BUDGET = 192
D1 = 'D1_neighbors_10'


def lineage(receipt, row):
    return dict(run=row['run'], sha256=receipt['sha'], path=receipt['path'])


def query_origin(sample, phase):
    if phase == 'dev' and sample['id'] in {s['id'] for s, _ in plan.identities('smoke', sample['source'])}:
        return 'smoke'
    return phase


class Parents:
    """Read independently signed indexes and matrices with the raw per-image bindings."""

    def __init__(self, protocol, history):
        self.protocol = protocol
        self.history = history
        self.queries = {}
        self.normal_join = None
        self.p1_scores = {}

    def phase_data(self, phase, ds):
        key = phase, ds
        if key not in self.queries:
            original_tag = plan.site_plan.original(phase, ds)
            base = self.protocol['base']
            f155 = self.protocol['f155']
            e006_rows, scores = plan.original_rows.load_scores(original_tag, base)
            f155_rows, factors = plan.f155_rows.load_scores(phase, ds, f155)
            original_index = plan.original_rows.read_index(original_tag, base)
            f155_index = plan.f155_rows.read_index(phase, ds, f155)
            positions = {sample['id']: i for i, sample in enumerate(e006_rows)}
            require(e006_rows == f155_rows == [s for s, _ in plan.identities(phase, ds)]
                    and len(positions) == len(e006_rows) and original_index.keys() == f155_index.keys()
                    == positions.keys(), 'P25 signed query population mismatch')
            np.testing.assert_array_equal(scores, factors[:, :len(ALL)])
            self.queries[key] = original_index, f155_index, positions, scores, factors
        return self.queries[key]

    def query(self, sample, phase):
        ds, cat = sample['source'], sample['category']
        key = sample['id']
        original_index, factor_index, positions, scores, factors = self.phase_data(phase, ds)
        old = self.history.get(sample)
        original_rec, factor_rec = original_index[key], factor_index[key]
        prior, factor = read_row(original_rec), read_row(factor_rec)
        effective = query_origin(sample, phase)
        original_tag = plan.site_plan.original(effective, ds)
        factor_tag = plan.f155.tag(effective, ds)
        if effective != phase:
            orig_smoke, fact_smoke, *_ = self.phase_data(effective, ds)
            require(orig_smoke[key] == original_rec and fact_smoke[key] == factor_rec,
                    'P25 signed smoke rows changed in dev')
        bank = plan.read(plan.en_plan.LOCK)['spec']['inputs']['banks'][f'{ds}/{cat}']
        require(identity(sample, prior) and identity(sample, factor)
                and prior['stamp'] == self.protocol['base'] and factor['experiment'] == self.protocol['f155']
                and prior['run'] == run_dir(original_tag).name and factor['run'] == run_dir(factor_tag).name
                and prior['phase'] == factor['phase'] == effective
                and prior['mapping'] == factor['mapping'] == old['mapping']
                and prior['bank'] == factor['bank'] == old['bank']
                and prior['library'] == factor['library'] == bank['bank']
                and factor['parent_row'] == original_rec['sha'] and factor['parent_run'] == prior['run']
                and prior['signals']['a0'] == packet(np.asarray(old['a0'], dtype=np.float32))
                and set(factor['outputs']) == set(ADDED), 'P25 E006 and F155 raw query provenance')
        base_controls = old['arms'] | prior['outputs']
        base_values = {a: entry['s'] for a, entry in base_controls.items()} | prior['direct']
        require(set(base_values) == set(ALL) and set(base_controls).isdisjoint(factor['outputs']),
                'P25 named query readout inventory')
        i = positions[key]
        np.testing.assert_array_equal(scores[i], [base_values[a] for a in ALL])
        np.testing.assert_array_equal(factors[i, len(ALL):], [factor['outputs'][a]['s'] for a in ADDED])
        controls = base_controls | factor['outputs']
        a0 = prior['signals']['a0']
        top1024 = factor['features']['top1024']
        return dict(mapping=prior['mapping'], bank=prior['bank'], library=prior['library'],
                    held=None, normal=None, old=old, controls=controls, a0=a0, top1024=top1024,
                    archive_edges=prior['neighbor_cosines'], archive_geometry=None,
                    bank_rows=len(plan.site_plan.products()[ds, cat]) * CELLS,
                    anchor_diagnostics={a: factor['diagnostics'][a] for a in plan.anchors() if a != D1},
                    d1=prior['route_diagnostics'][D1],
                    bindings=dict(e006=lineage(original_rec, prior), f155=lineage(factor_rec, factor),
                                  e005={k: old[k] for k in ('run', 'shard', 'first_line')},
                                  a0_sha256=digest(a0), top1024=top1024,
                                  edges_sha256=digest(prior['neighbor_cosines'])))

    def normal_data(self):
        if self.normal_join is None:
            joins = {}
            for phase in ('pilot', 'full'):
                accepted, index, matrix = read_join(phase)
                folder = run_dir(plan.en_plan.tag(phase))
                jobs = folder / 'jobs.json'
                require(accepted['experiment'] == self.protocol['p16']
                        and accepted['jobs_sha256'] == plan.file_hash(jobs), 'P25 P16 phase binding')
                joins[phase] = accepted, index, matrix, plan.read(jobs)
            positions = {plan.reference_key(s, held): i
                         for i, (s, held) in enumerate(plan.identities('normal', plan.OMNI))}
            self.normal_join = joins, positions, parent_indexes()
        return self.normal_join

    def normal(self, sample, held):
        ds, cat = sample['source'], sample['category']
        product = ds, cat
        refs = plan.site_plan.products()[product]
        normal = normal_membership(sample, refs, held)
        key = plan.reference_key(sample, held)
        joins, positions, p1_p5 = self.normal_data()
        _, full_index, matrix, _ = joins['full']
        item = full_index[key]
        origin = 'pilot' if product == plan.en_plan.SHORT and held < plan.en_plan.PILOT[3] else 'full'
        accepted, index, _, jobs = joins[origin]
        first = held - held % plan.en_plan.CHUNK
        job_key = plan.en_plan.job_key(origin, ds, cat, first)
        job = jobs[job_key]
        library = job['reference']['bank']
        one_rec, five_rec, one, five = parent_rows(sample, refs, held, library, p1_p5)
        fresh_rec = item['fresh']
        path = Path(fresh_rec['path'])
        require(item == index[key] and item['p1'] == one_rec and item['p5'] == five_rec
                and item['held'] == held and item['image'] == sample['sha256']
                and path.parent.parent == run_dir(plan.en_plan.tag(origin)) / 'jobs' / job_key[:-5]
                and path.name == f'{held - first:04d}.json.gz'
                and plan.read(path.with_name(path.name + '.ok')) == fresh_rec
                and fresh_rec['fingerprint'] == digest(job), 'P25 P16 raw shard ancestry')
        fresh = read_row(fresh_rec)
        evidence = fresh['evidence']
        require(identity(sample, fresh) and fresh['run'] == accepted['run']
                and fresh['experiment'] == self.protocol['p16'] and fresh['phase'] == origin
                and fresh['held'] == held and fresh['mapping'] == one['mapping']
                and fresh['library'] == library and fresh['missing'] == item['missing']
                and fresh['sources'] == dict(p1=one_rec['sha'], p5=five_rec['sha'])
                and all(fresh[k] == v for k, v in normal.items())
                and evidence['maps']['a0'] == one['maps']['a0'], 'P25 P1 and P16 normal provenance')
        controls = one['outputs'] | five['outputs'] | fresh['outputs']
        require(len(controls) == sum(len(row['outputs']) for row in (one, five, fresh))
                and set(controls) == set(plan.en_plan.ARMS) - item['missing'].keys(),
                'P25 signed normal readout inventory')
        np.testing.assert_array_equal(matrix[positions[key]],
                                      [controls[a]['s'] if a in controls else np.nan for a in plan.en_plan.ARMS])
        if product not in self.p1_scores:
            self.p1_scores[product] = responses(ds, cat)
        np.testing.assert_array_equal(self.p1_scores[product][held],
                                      [one['outputs'][a]['s'] for a in plan.en_plan.p1.ARMS])
        a0 = one['maps']['a0']
        return dict(mapping=one['mapping'], bank=fresh['bank'], library=library, held=held, normal=normal,
                    old=None, controls=controls, a0=a0, top1024=None, archive_edges=None,
                    archive_geometry=evidence, bank_rows=(len(refs) - 1) * CELLS,
                    anchor_diagnostics={a: fresh['diagnostics'][a] for a in plan.anchors() if a != D1},
                    d1=fresh['diagnostics'][D1],
                    bindings=dict(p1=lineage(one_rec, one), p5=lineage(five_rec, five),
                                  p16=lineage(fresh_rec, fresh), a0_sha256=digest(a0),
                                  bank_sha256=evidence['loo_bank'], gram_sha256=evidence['gram'],
                                  nearest_indices=evidence['nearest_indices'],
                                  nearest_distances=evidence['nearest_distances']))

    def get(self, sample, phase, held):
        return self.query(sample, phase) if held is None else self.normal(sample, held)


def choose(evidence, router=None):
    router = plan.selector() if router is None else router
    names = (*router.ARMS, *router.ANCHORS)
    orders, diagnostics = router.choose(evidence)
    require(isinstance(orders, dict) and isinstance(diagnostics, dict)
            and set(orders) == set(diagnostics) == set(names), 'P25 routing inventory')
    require(all(isinstance(order, np.ndarray) and order.dtype == np.int64
                and order.shape == (BUDGET,) and 0 <= order.min() <= order.max() < CELLS
                and np.unique(order).size == BUDGET for order in orders.values()),
            'invalid P25 selector order')
    return orders, json.loads(encode(diagnostics))


def check_geometry(evidence, neighbors, expected, *, router=None, device='cuda'):
    """Validate the exact route inputs against E006/F155 or P1/P16 receipts."""
    router = plan.selector() if router is None else router
    decoded = router.decode_geometry(evidence)
    require(decoded['device_type'] == device and packet(decoded['a0']) == expected['a0']
            and neighbors['bank_rows'] == expected['bank_rows'],
            'P25 route device, FP32 A0 or bank row count changed')
    for key in ('all_indices_sha256', 'all_distances_sha256'):
        item = neighbors[key]
        require(isinstance(item, str) and len(item) == 64 and all(k in '0123456789abcdef' for k in item),
                'P25 missing full nearest-neighbor digest')
    ids = en_d1.decode('indices', neighbors['prefix_indices'])
    values = en_d1.decode('nearest', neighbors['prefix_distances'])
    ties = values[:, 1:] == values[:, :-1]
    require(ids.min() >= 0 and ids.max() < expected['bank_rows']
            and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            and np.all((values >= 0) & (values <= 2))
            and np.all(np.diff(values, axis=1) >= 0)
            and not np.any(ties & (ids[:, 1:] < ids[:, :-1]))
            and packet(values[:, 0]) == expected['a0'], 'P25 neighbor identity, ties or A0')
    if expected['held'] is None:
        require(decoded['top1024'] == expected['top1024'] and neighbors['reduced_bank'] is None
                and pack_edges(torch.from_numpy(decoded['gram'].copy())) == expected['archive_edges'],
                'P25 F155 top1024 or original geometry changed')
    else:
        prior = expected['archive_geometry']
        archive = en_d1.arrays(prior, expected['bank_rows'] // CELLS)
        residual = np.float32(1) - decoded['residual_gram']
        require(evidence['gram']['sha256'] == prior['gram'] == prior['d1']['gram']['sha256']
                and neighbors['all_indices_sha256'] == prior['nearest_indices']
                and neighbors['all_distances_sha256'] == prior['nearest_distances']
                and neighbors['reduced_bank'] == prior['loo_bank']
                and neighbors['prefix_indices']['sha256'] == prior['d1']['indices']['sha256']
                and neighbors['prefix_distances']['sha256'] == prior['d1']['nearest']['sha256']
                and en_d1.encode('residual_10', residual)['sha256'] == prior['d1']['residual_10']['sha256']
                and np.array_equal(residual, archive['residual_10']),
                'P25 P16 exact GPU geometry or reduced bank changed')
    return decoded


def witness_evidence(orders, diagnostics, expected, names=None):
    """Match all 192 greedy steps and the selected set to each signed archived endpoint."""
    names = plan.anchors() if names is None else tuple(names)
    witnesses = {}
    for arm in names:
        archived = expected['controls'][arm]
        verify_entry(archived, BUDGET)
        order = orders[arm].tolist()
        require(order == archived['selection_order'] and sorted(order) == archived['selected'],
                f'P25 anchor order or selected set changed: {arm}')
        if arm in expected['anchor_diagnostics']:
            require(diagnostics[arm] == expected['anchor_diagnostics'][arm],
                    f'P25 anchor diagnostics changed: {arm}')
        if arm == D1:
            d1 = expected['d1']
            require(diagnostics[arm]['d_fallback'] == d1['rank_scale_fallback_steps']
                    and diagnostics[arm]['small_residual_fallback_cells'] == d1['small_residual_fallback_cells'],
                    'P25 original D1 fallback changed')
        witnesses[arm] = dict(order_sha256=digest(order), selected_sha256=digest(archived['selected']),
                              output_sha256=digest(archived))
    return witnesses


class ResidualScale(Session):
    infer = Site.infer

    def __init__(self, experiment):
        from verification.archived import install

        require(experiment == plan.check(), 'wrong P25 scientific seal')
        base = install()
        parent = plan.read(plan.LOCK)['spec']['parents']
        require(base == parent['base'], 'wrong E006 archive')
        super().__init__(base)
        self.protocol = experiment
        self.parents = Parents(parent, self.history)
        self.arms = plan.arms()

    def prepare(self, sample, bank, phase, expected, fresh):
        held = expected['held']
        verify = held is not None or fresh or phase == 'smoke'
        inp, mapping, blocks = self.vision(sample, verify=verify, capture=verify)
        require(mapping == expected['mapping'] and bank.signature == expected['library']
                and bank.hash == expected['bank'], 'P25 original visual, positions or library changed')
        if held is None:
            compare_inputs(sample, mapping, expected['old'], bank)
            reduced = bank.unit
            bank_hash = None
        else:
            first, stop = held * CELLS, (held + 1) * CELLS
            require(torch.equal(inp.visual_tokens, bank.merger[first:stop]), 'P25 held-out merger changed')
            for n, block in blocks.items():
                require(torch.equal(features6.normalize(block), bank.layers[n][held * 2304:(held + 1) * 2304]),
                        f'P25 held-out block {n} changed')
            reduced = drop(bank.unit, held, CELLS)
            bank_hash = features6.tensor_hash(reduced)
        require(len(reduced) == expected['bank_rows'] and inp.visual_tokens.device.type == 'cuda'
                and torch.get_float32_matmul_precision() == 'highest'
                and not torch.backends.cuda.matmul.allow_tf32, 'P25 requires original CUDA FP32 geometry')
        x = features6.normalize(inp.visual_tokens)
        with torch.autocast(device_type='cuda', enabled=False):
            a0, distances, indices = features6.stable_neighbors(x, reduced, k=1024)
        evidence = plan.selector().geometry(x, reduced, indices, a0)
        neighbors = dict(bank_rows=len(reduced), reduced_bank=bank_hash,
                         all_indices_sha256=features6.tensor_hash(indices),
                         all_distances_sha256=features6.tensor_hash(distances),
                         prefix_indices=en_d1.encode('indices', indices[:, :20].cpu().numpy()),
                         prefix_distances=en_d1.encode('nearest', distances[:, :20].cpu().numpy()))
        check_geometry(evidence, neighbors, expected)
        return inp, mapping, evidence, neighbors

    def score(self, sample, bank, phase, held):
        start = perf_counter()
        expected = self.parents.get(sample, phase, held)
        inp, mapping, evidence, neighbors = self.prepare(sample, bank, phase, expected, False)
        prepared = perf_counter()
        orders, diagnostics = choose(evidence)
        witnesses = witness_evidence(orders, diagnostics, expected)
        routed = perf_counter()
        outputs, durations = {}, {}
        for arm in self.arms:
            tick = perf_counter()
            outputs[arm] = self.infer(sample, inp, arm, orders[arm])
            durations[arm] = perf_counter() - tick
        same = same_set_evidence(expected['controls'], outputs)
        representatives = {}
        for name, response in (expected['controls'] | outputs).items():
            representatives.setdefault(tuple(response['selected']), (name, response))
        trace_positions(inp, dict(mapping=mapping, arms=dict(representatives.values())))
        trace_identity(self.engine, inp, self.base, mapping)
        scored = perf_counter()
        repeats = {}
        reverse = None
        if plan.reverse_required(sample, phase, held):
            again, remap, geometry, nearby = self.prepare(sample, bank, phase, expected, True)
            require(remap == mapping and geometry['sha256'] == evidence['sha256']
                    and nearby == neighbors, 'fresh P25 geometry, library or neighbor order changed')
            retry_orders, retry_diagnostics = choose(geometry)
            require(diagnostics == retry_diagnostics
                    and all(np.array_equal(order, retry_orders[arm]) for arm, order in orders.items())
                    and witness_evidence(retry_orders, retry_diagnostics, expected) == witnesses,
                    'reverse P25 routing changed')
            for arm in reversed(self.arms):
                reply = self.infer(sample, again, arm, retry_orders[arm])
                validate_replay(reply, outputs[arm], arm)
                require(digest(reply) == digest(outputs[arm]), 'reverse P25 response receipt changed')
                repeats[arm] = digest(reply)
            trace_identity(self.engine, again, self.base, remap)
            reverse = dict(geometry_sha256=geometry['sha256'], neighbors_sha256=digest(nearby),
                           witnesses_sha256=digest(witnesses))
        end = perf_counter()
        return dict(mapping=mapping, bank=bank.hash, library=bank.signature, held=held,
                    normal=expected['normal'], bindings=expected['bindings'], geometry=evidence,
                    neighbors=neighbors, witnesses=witnesses, same_sets=same, outputs=outputs,
                    diagnostics=diagnostics, forward_order=list(outputs), repeats=repeats,
                    reverse_order=list(repeats), reverse=reverse,
                    timings=dict(input=prepared - start, routing=routed - prepared,
                                 readout=scored - routed, reverse=end - scored, by_arm=durations))
    @torch.inference_mode()
    def run(self, task):
        start = time()
        job, key, fp = (task[k] for k in ('job', 'key', 'fingerprint'))
        require(fp == digest(job) and self.protocol == plan.check(False), 'changed P25 task')
        group = plan.check_job(job, key, self.protocol)
        ds, cat, phase = job['dataset'], job['category'], job['phase']
        folder = Path(task['attempt'])
        torch.cuda.reset_peak_memory_stats()
        bank = self.load_bank(ds, cat)
        require(bank.signature == job['reference']['bank'], 'wrong P25 library')
        self.engine.bank = None
        load_seconds = time() - start
        rows = []
        for i, sample in enumerate(group):
            tick = time()
            held = job['start'] + i if phase == 'normal' else None
            receipt = recover(folder, i, sample, fp)
            if receipt is None:
                payload = self.score(sample, bank, phase, held)
                row = dict(image=sample['sha256'], run=job['run'], experiment=self.protocol,
                           fingerprint=fp, phase=phase, **{k: sample[k] for k in IDENTITY},
                           physical=task['physical'], uuid=task['uuid'], start=tick, end=time(), **payload)
                receipt = save_row(folder, i, row, fp)
            else:
                saved = read_row(receipt)
                require(identity(sample, saved) and saved['held'] == held and saved['phase'] == phase
                        and saved['experiment'] == self.protocol and saved['run'] == job['run']
                        and saved['library'] == bank.signature and saved['bank'] == bank.hash
                        and Path(receipt['path']).resolve().parent.parent == folder.resolve().parent,
                        'wrong recovered P25 row')
            rows.append(receipt)
            print(key, i + 1, len(group), receipt['sha'][:12], round(time() - tick, 3), time(), flush=True)
        torch.cuda.synchronize()
        require(self.protocol == plan.check(False) and group == plan.check_job(job, key, self.protocol)
                and [r['id'] for r in rows] == [s['id'] for s in group], 'P25 task changed')
        put(folder / 'done.json', dict(key=key, experiment=self.protocol, run=job['run'], phase=phase,
                                     fingerprint=fp, dataset=ds, category=cat, keys=keyset(group),
                                     images=len(group), rows=rows, bank=bank.signature,
                                     physical=task['physical'], uuid=task['uuid'], pid=os.getpid(),
                                     start=start, end=time(), load_seconds=load_seconds,
                                     peak_allocated=torch.cuda.max_memory_allocated(),
                                     peak_reserved=torch.cuda.max_memory_reserved()))
