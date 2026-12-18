"""Reconstruct signed source inputs, compute the FP32 Gram and run P19 B1 arms."""

import base64
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch

from extension.spatial_coverage import wc_plan as plan
from extension.challengers import confirm
import site_accept
from challenger_plan import ARMS as P5_ARMS
from common6 import ALL, digest, encode, keyset, put, require, verify_entry
from contract6 import packet, read_row, recover, save_row, unpack
import features6
from novel_routes import facility
from site_session import IDENTITY, Parents as SiteParents, Site, identity, same_set_evidence
from worker6 import Session, trace_identity, trace_positions, validate_replay


CELLS = 576
BUDGET = 192
GRAM_SHAPE = (CELLS, CELLS)
LOWER = np.tril_indices(CELLS)
UPPER = np.triu_indices(CELLS, k=1)
MIRROR = UPPER[::-1]
PLAIN = 'FL_plain'


def verify_gram(gram):
    require(isinstance(gram, np.ndarray) and gram.shape == GRAM_SHAPE
            and gram.dtype == np.dtype('<f4') and np.isfinite(gram).all()
            and np.abs(gram).max() <= 1.0001, 'P19 FP32 Gram shape, dtype or range')


def gram_sha(gram):
    return hashlib.sha256(memoryview(np.ascontiguousarray(gram)).cast('B')).hexdigest()


def pack_gram(gram):
    verify_gram(gram)
    bits = np.ascontiguousarray(gram).view('<u4')
    # The upper triangle retains even bit-level differences between mirrored entries.
    values = np.concatenate((bits[LOWER], bits[UPPER] ^ bits[MIRROR]))
    shuffled = values.view(np.uint8).reshape(-1, 4).T.copy()
    return dict(format=plan.GRAM_FORMAT, sha256=gram_sha(gram),
                data=base64.b64encode(shuffled).decode('ascii'))


def unpack_gram(blob):
    require(set(blob) == {'format', 'sha256', 'data'} and blob['format'] == plan.GRAM_FORMAT,
            'unknown P19 Gram encoding')
    shuffled = np.frombuffer(base64.b64decode(blob['data'], validate=True), dtype=np.uint8)
    require(shuffled.size == CELLS * CELLS * 4, 'P19 Gram byte count')
    values = shuffled.reshape(4, -1).T.copy().view('<u4').reshape(-1)
    lower_count = len(LOWER[0])
    bits = np.empty(GRAM_SHAPE, dtype='<u4')
    bits[LOWER] = values[:lower_count]
    bits[UPPER] = bits[MIRROR] ^ values[lower_count:]
    gram = bits.view('<f4')
    verify_gram(gram)
    require(gram_sha(gram) == blob['sha256'], 'P19 Gram raw byte digest')
    gram.setflags(write=False)
    return gram


def choose(gram, ap, signal, router=None):
    """Check the selector interface before accepting any order or diagnostics."""
    router = plan.selector() if router is None else router
    arms = tuple(router.ARMS)
    orders, diagnostics = router.choose(gram, ap, signal)
    require(isinstance(orders, dict) and isinstance(diagnostics, dict)
            and set(orders) == set(diagnostics) == set(arms), 'P19 routing inventory')
    require(all(isinstance(order, np.ndarray) and order.dtype == np.int64
                and order.shape == (BUDGET,) and 0 <= order.min() <= order.max() < CELLS
                and np.unique(order).size == BUDGET for order in orders.values()),
            'invalid P19 selector order')
    # Preserve the same JSON representation in memory and after the gzip receipt is read.
    return orders, json.loads(encode(diagnostics))


def p5_evidence(gram, parent, outputs, plain_facility=None):
    plain_facility = facility if plain_facility is None else plain_facility
    order, details = plain_facility(gram)
    plain = parent['plain']
    verify_entry(plain, BUDGET)
    require(order.tolist() == plain['selection_order']
            and encode(details) == encode(parent['plain_diagnostics']),
            'raw Gram does not reproduce signed P5 FL_plain order and diagnostics')
    matches = [arm for arm, result in outputs.items() if result['selected'] == plain['selected']]
    for arm in matches:
        # Padded input and reply must match. Only the P5 replay above has to match its greedy order.
        check = dict(outputs[arm], selection_order=plain['selection_order'])
        validate_replay(check, plain, arm)
    return dict(selection_order_sha256=digest(plain['selection_order']),
                archived_output_sha256=digest(plain), same_inputs=matches)


class Parents:
    """Cache the signed indexes and matrices per phase in each GPU lane or CPU verifier."""

    def __init__(self, p17, p5, base, history):
        self.p17, self.p5 = p17, p5
        self.site = SiteParents(base, history)
        self.elected = {}

    def phase_data(self, phase, ds):
        key = phase, ds
        if key not in self.elected:
            site_index = site_accept.load_index(phase, ds, self.p17)
            p5_index = confirm.index(phase, ds, self.p5)
            site_rows, site_scores = site_accept.load_scores(phase, ds, self.p17)
            p5_rows, p5_scores = confirm.scores(phase, ds, self.p5)
            identities = plan.identities(phase, ds)
            require(site_rows == p5_rows == [s for s, _ in identities], 'P19 parent population mismatch')
            offsets = {plan.reference_key(s, held): i for i, (s, held) in enumerate(identities)}
            require(len(offsets) == len(identities), 'P19 parent key mismatch')
            self.elected[key] = (site_index, p5_index, offsets, site_scores, p5_scores)
        return self.elected[key]

    def get(self, sample, phase, held):
        ds = plan.OMNI if held is not None else sample['source']
        site_index, p5_index, offsets, site_scores, p5_scores = self.phase_data(phase, ds)
        key = plan.reference_key(sample, held)
        p17_receipt, p5_receipt = site_index[key], p5_index[key]
        site, p5 = read_row(p17_receipt), read_row(p5_receipt)
        base = self.site.get(sample, phase, held)
        require(all(identity(sample, row) and row['phase'] == phase and row['held'] == held
                    and row['mapping'] == base['mapping'] and row['library'] == base['library']
                    for row in (site, p5))
                and site['bank'] == base['bank'] and site['normal'] == base['normal']
                and site['ancestry'] == base['ancestry']
                and site['experiment'] == self.p17 and p5['experiment'] == self.p5,
                'disagreeing signed P17 or P5 input')
        geometry = site['baseline']
        require(geometry == dict(ap=packet(base['ap']), signal=packet(base['signal']),
                                 order=list(map(int, base['order'])), top6=base['baseline_top6']),
                'signed P17 baseline differs from its rebuilt inputs')
        ap, signal = unpack(geometry['ap']), unpack(geometry['signal'])
        require(ap.dtype == np.float32 and signal.dtype == np.float64, 'P17 geometry dtype')
        controls = base['controls']
        plain = p5['outputs'][PLAIN]
        require(set(controls).isdisjoint(site['outputs'])
                and (PLAIN not in controls or controls[PLAIN] == plain),
                'P17/P5 named readout mismatch')
        controls = controls | site['outputs'] | {PLAIN: plain}
        standard = len(ALL) if held is None else 0
        cell = offsets[key]
        np.testing.assert_array_equal(site_scores[cell, standard:],
                                      [site['outputs'][arm]['s'] for arm in plan.site_plan.ARMS])
        require(p5_scores[cell, standard + P5_ARMS.index(PLAIN)] == plain['s'], 'signed P5 plain score changed')
        if held is None:
            np.testing.assert_array_equal(site_scores[cell, :standard], base['original_values'])
        return dict(base, ap=ap, signal=signal, controls=controls, plain=plain,
                    plain_diagnostics=p5['diagnostics']['facility'],
                    bindings=dict(
                        p17=dict(run=site['run'], key=key, sha256=p17_receipt['sha']),
                        p5=dict(run=p5['run'], key=key, sha256=p5_receipt['sha']),
                        ap_sha256=digest(geometry['ap']), signal_sha256=digest(geometry['signal']),
                        ap_order_sha256=digest(geometry['order']), ap_top6=geometry['top6'],
                    ))


class Coverage(Session):
    prepare = Site.prepare
    infer = Site.infer

    def __init__(self, experiment):
        from verification.archived import install

        require(experiment == plan.check(), 'wrong P19 scientific seal')
        base = install()
        require(base == plan.site_plan.original_stamp(), 'wrong E006 archive')
        super().__init__(base)
        self.protocol = experiment
        parent = plan.read(plan.LOCK)['spec']['parents']
        self.parents = Parents(parent['p17'], parent['p5'], base, self.history)
        self.arms = plan.arms()

    def geometry(self, sample, bank, phase, expected, fresh):
        inp, mapping, ap = self.prepare(sample, bank, phase, expected, fresh)
        ap.setflags(write=False)
        require(torch.get_float32_matmul_precision() == 'highest'
                and not torch.backends.cuda.matmul.allow_tf32
                and inp.visual_tokens.device.type == 'cuda', 'P19 requires CUDA FP32 normalized Gram')
        x = features6.normalize(inp.visual_tokens)
        gram = (x @ x.T).cpu().numpy()
        verify_gram(gram)
        gram.setflags(write=False)
        return inp, mapping, ap, gram

    def score(self, sample, bank, phase, held):
        start = perf_counter()
        expected = self.parents.get(sample, phase, held)
        inp, mapping, ap, gram = self.geometry(sample, bank, phase, expected, False)
        prepared = perf_counter()
        orders, diagnostics = choose(gram, ap, expected['signal'])
        routed = perf_counter()
        outputs, durations = {}, {}
        for arm in self.arms:
            tick = perf_counter()
            outputs[arm] = self.infer(sample, inp, arm, orders[arm])
            durations[arm] = perf_counter() - tick
        parent_plain = p5_evidence(gram, expected, outputs)
        same = same_set_evidence(expected['controls'], outputs)
        representatives = {}
        for name, response in (expected['controls'] | outputs).items():
            representatives.setdefault(tuple(response['selected']), (name, response))
        trace_positions(inp, dict(mapping=mapping, arms=dict(representatives.values())))
        trace_identity(self.engine, inp, self.base, mapping)
        scored = perf_counter()
        repeats = {}
        reverse_gram_sha = None
        if plan.reverse_required(sample, phase, held):
            again, remap, reap, regram = self.geometry(sample, bank, phase, expected, True)
            reverse_gram_sha = gram_sha(regram)
            require(remap == mapping and packet(ap) == packet(reap)
                    and reverse_gram_sha == gram_sha(gram), 'fresh P19 geometry changed')
            retry_orders, retry_diagnostics = choose(regram, reap, expected['signal'])
            require(encode(diagnostics) == encode(retry_diagnostics)
                    and all(np.array_equal(orders[arm], retry_orders[arm]) for arm in self.arms),
                    'reverse P19 routing changed')
            for arm in reversed(self.arms):
                reply = self.infer(sample, again, arm, retry_orders[arm])
                validate_replay(reply, outputs[arm], arm)
                require(digest(reply) == digest(outputs[arm]), 'reverse P19 response receipt changed')
                repeats[arm] = digest(reply)
            trace_identity(self.engine, again, self.base, remap)
        end = perf_counter()
        return dict(mapping=mapping, bank=bank.hash, library=bank.signature, held=held,
                    normal=expected['normal'], bindings=expected['bindings'], gram=pack_gram(gram),
                    p5_plain=parent_plain, same_sets=same, outputs=outputs, diagnostics=diagnostics,
                    forward_order=list(outputs), repeats=repeats, reverse_order=list(repeats),
                    reverse_gram_sha256=reverse_gram_sha,
                    timings=dict(input=prepared - start, routing=routed - prepared,
                                 readout=scored - routed, reverse=end - scored, by_arm=durations))

    @torch.inference_mode()
    def run(self, task):
        start = time()
        job, key, fp = (task[k] for k in ('job', 'key', 'fingerprint'))
        require(fp == digest(job) and self.protocol == plan.check(False), 'changed P19 task')
        group = plan.check_job(job, key, self.protocol)
        ds, cat, phase = job['dataset'], job['category'], job['phase']
        folder = Path(task['attempt'])
        torch.cuda.reset_peak_memory_stats()
        bank = self.load_bank(ds, cat)
        require(bank.signature == job['reference']['bank'], 'wrong P19 library')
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
                        'wrong recovered P19 row')
            rows.append(receipt)
            print(key, i + 1, len(group), receipt['sha'][:12], round(time() - tick, 3), time(), flush=True)
        torch.cuda.synchronize()
        require(self.protocol == plan.check(False) and group == plan.check_job(job, key, self.protocol)
                and [r['id'] for r in rows] == [s['id'] for s in group], 'P19 task changed')
        put(folder / 'done.json', dict(key=key, experiment=self.protocol, run=job['run'], phase=phase,
                                     fingerprint=fp, dataset=ds, category=cat, keys=keyset(group),
                                     images=len(group), rows=rows, bank=bank.signature,
                                     physical=task['physical'], uuid=task['uuid'], pid=os.getpid(),
                                     start=start, end=time(), load_seconds=load_seconds,
                                     peak_allocated=torch.cuda.max_memory_allocated(),
                                     peak_reserved=torch.cuda.max_memory_reserved()))
