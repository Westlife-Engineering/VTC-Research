"""One independent, frozen B1 response per valid P16 endpoint and reference image."""
import os
from pathlib import Path
from time import perf_counter, time

import torch

import en_plan as plan
from common6 import digest, hashfile, keyset, load, put, require, run_dir, verify_entry
from contract6 import read_row, recover, save_row
from en_routes import missing, response_arms, route
from worker6 import Session, trace_identity, trace_positions, validate_replay

SAME_INPUT = ('source', 'category', 'split', 'id', 'group_id')
SAME_REPLY = ('selected', 'position_hash', 'yes', 'no', 's', 'raw', 'first_id', 'generated_ids',
              'nt', 'stop', 'layer_lengths', 'kv_shape', 'kv_bytes')


def parent_indexes():
    results = []
    for name in (plan.p1.TAG, plan.P5):
        folder = run_dir(name)
        marker = load(folder / 'accepted.json')
        path = folder / 'index.json'
        require(hashfile(path) == marker['index_sha256'], f'bad normal index {name}')
        results.append(dict(rows=load(path), run=folder.name,
                            stamp=marker.get('stamp', marker.get('experiment'))))
    return results


def parent_rows(sample, references, held, library, indexes):
    ds, category = sample['source'], sample['category']
    key = plan.reference_key(sample, held)
    one_index, five_index = indexes
    one_rec, five_rec = (index['rows'][key] for index in indexes)
    one, five = read_row(one_rec), read_row(five_rec)
    remaining = references[:held] + references[held + 1:]
    require(sample == references[held] and one['excluded'] == five['held'] == held
            and one['run'] == one_index['run'] and one['experiment'] == one_index['stamp']
            and five['run'] == five_index['run'] and five['experiment'] == five_index['stamp']
            and five['phase'] == 'normal'
            and one['membership'] == keyset(remaining) and one['template'] == remaining[0]['id']
            and one['image'] == five['image'] == sample['sha256']
            and one['library'] == five['library'] == library
            and five['parent_row'] == one_rec['sha'] and five['parent_run'] == one['run']
            and one['mapping'] == five['mapping']
            and all(one[field] == five[field] == sample[field] for field in SAME_INPUT)
            and set(one['outputs']) == set(plan.p1.ARMS) and set(five['outputs']) == set(plan.p5.ARMS),
            f'mismatched P1 or P5 normal input {ds}/{category}/{held}')
    for row in (one, five):
        repeats = {a: digest(out) for a, out in row['outputs'].items()} if held == 0 else {}
        require(row['repeats'] == repeats, 'changed reused reverse replay')
    return one_rec, five_rec, one, five


def join_responses(*parts):
    outputs = {}
    equal = {}
    for part in parts:
        require(set(outputs).isdisjoint(part), 'duplicate endpoint')
        for arm, entry in part.items():
            verify_entry(entry, 192)
            selected = tuple(entry['selected'])
            response = tuple(entry[k] for k in SAME_REPLY)
            require(equal.setdefault(selected, response) == response, f'same set, different answer: {arm}')
            outputs[arm] = entry
    return outputs, len(equal)


class Expanded(Session):
    def __init__(self, stamp):
        archive = plan.install()
        require(plan.check() == stamp, 'wrong P16 stamp')
        super().__init__(archive)
        self.protocol = stamp
        self.parents = parent_indexes()

    def infer(self, sample, inp, arm, order):
        self.selected = torch.as_tensor(order, device=self.device, dtype=torch.long)
        spec = self.specs.Arm(label=arm, mode='E6', k=192)
        hidden, info = self.engine.prefill(sample, inp, spec, trace=True)
        answer = self.engine.decode(hidden, sample, trace=True)
        del hidden
        record = self.base.cpu({**info, **answer})
        verify_entry(record, 192)
        require(record['selection_order'] == order.tolist(), f'entry changed trajectory {arm}')
        return record

    def score(self, sample, bank, references, held):
        start = perf_counter()
        ds, cat = sample['source'], sample['category']
        absent = missing(ds, cat)
        fresh = response_arms(ds, cat)
        one_rec, five_rec, one, five = parent_rows(sample, references, held, bank.signature, self.parents)
        inp, mapping, blocks = self.vision(sample, verify=True)
        require(mapping == one['mapping'], 'P1/P5 visual or prompt mismatch')
        prepared = perf_counter()
        orders, diagnostics, evidence, timers = route(inp.visual_tokens, blocks, bank, held, one, bool(absent))
        del blocks
        require(set(orders) == set(plan.ENDPOINTS) - absent.keys(), 'incomplete selector paths')
        trajectory = digest({a: order.tolist() for a, order in orders.items()})
        routed = perf_counter()
        outputs, duration = {}, {}
        for arm in fresh:
            tick = perf_counter()
            outputs[arm] = self.infer(sample, inp, arm, orders[arm])
            duration[arm] = perf_counter() - tick
        joined, equal_sets = join_responses(one['outputs'], five['outputs'], outputs)
        trace_positions(inp, dict(mapping=mapping, arms=joined))
        trace_identity(self.engine, inp, self.base, mapping)
        readout = perf_counter()
        repeats = {}
        if held == 0:
            again, remap, blocks = self.vision(sample, verify=True)
            require(remap == mapping, 'fresh query preparation changed')
            replay, checks, fields, _ = route(again.visual_tokens, blocks, bank, held, one, bool(absent))
            require(evidence == fields and diagnostics == checks
                    and trajectory == digest({a: order.tolist() for a, order in replay.items()}),
                    'reverse-order routing differs')
            for arm in reversed(fresh):
                answer = self.infer(sample, again, arm, replay[arm])
                validate_replay(answer, outputs[arm], arm)
                repeats[arm] = digest(answer)
            trace_identity(self.engine, again, self.base, remap)
        remaining = references[:held] + references[held + 1:]
        return dict(mapping=mapping, library=bank.signature, bank=bank.hash, held=held,
                    membership=keyset(remaining), template=remaining[0]['id'],
                    excluded=dict(id=sample['id'], group_id=sample['group_id'], merger_rows=[held * 576, (held + 1) * 576],
                                  block_rows=[held * 2304, (held + 1) * 2304]),
                    sources=dict(p1=one_rec['sha'], p5=five_rec['sha']), trajectory=trajectory,
                    outputs=outputs, equal_sets=equal_sets, diagnostics=diagnostics,
                    evidence=evidence, missing=absent, repeats=repeats,
                    timings=dict(input=prepared - start, routing=routed - prepared,
                                 readout=readout - routed, reverse=perf_counter() - readout,
                                 by_arm=duration, **timers))

    @torch.inference_mode()
    def run(self, task):
        start = time()
        job, key, fp = (task[k] for k in ('job', 'key', 'fingerprint'))
        require(fp == digest(job) and self.protocol == plan.check(), 'changed P16 task')
        group = plan.check_job(job, key, self.protocol)
        ds, cat = job['dataset'], job['category']
        all_refs = plan.groups()[ds, cat]
        folder = Path(task['attempt'])
        torch.cuda.reset_peak_memory_stats()
        bank = self.load_bank(ds, cat)
        require(bank.signature == job['reference']['bank'], 'wrong library')
        # Every B1 call receives the precomputed order from its own reduced library.
        self.engine.bank = None
        rows = []
        for offset, sample in enumerate(group):
            tick = time()
            held = job['start'] + offset
            entry = recover(folder, offset, sample, fp)
            if entry is None:
                result = self.score(sample, bank, all_refs, held)
                row = dict(fingerprint=fp, experiment=self.protocol, run=job['run'], phase=job['phase'],
                           **{key: sample[key] for key in SAME_INPUT}, image=sample['sha256'],
                           physical=task['physical'], uuid=task['uuid'], start=tick, end=time(), **result)
                entry = save_row(folder, offset, row, fp)
            else:
                old = read_row(entry)
                require(old['held'] == held and old['image'] == sample['sha256']
                        and old['experiment'] == self.protocol and old['run'] == job['run']
                        and old['library'] == bank.signature and old['missing'] == job['missing'],
                        'recovery row identity')
            rows.append(entry)
            print('normal', key, held, len(all_refs), entry['sha'][:12], round(time() - tick, 3),
                  time(), flush=True)
        torch.cuda.synchronize()
        require(self.protocol == plan.check() and plan.check_job(job, key, self.protocol) == group
                and [rec['id'] for rec in rows] == [s['id'] for s in group], 'changed normal job')
        put(folder / 'done.json', dict(key=key, fingerprint=fp, experiment=self.protocol, run=job['run'],
                                      dataset=ds, category=cat, phase=job['phase'], start=start, end=time(),
                                      physical=task['physical'], uuid=task['uuid'], pid=os.getpid(), rows=rows,
                                      bank=bank.signature, keys=keyset(group), images=len(group),
                                      peak_allocated=torch.cuda.max_memory_allocated(),
                                      peak_reserved=torch.cuda.max_memory_reserved()))
