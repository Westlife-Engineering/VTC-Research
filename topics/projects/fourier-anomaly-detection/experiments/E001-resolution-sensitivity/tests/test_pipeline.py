"""Exercise campaign boundaries without devices, true predictions or experimental labels."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest

from fad import devices, evaluate, run, worker
from fad.assets import dump, sha
from fad.components import inspect
from fad.geometry import geometry
from fad.protocol import Treatment, digest, verify_gate
from fad.timing import order


def fake_rows():
    image = Image.new('RGB', (56, 56))
    mask = np.zeros((56,56), bool)
    mask[0,0] = True
    examples = {}
    for n, role in enumerate(['ref'] + ['cal'] * 19 + ['dev'] * 2 + ['confirm'] * 2):
        key = str(n)
        label = int(n in (21, 23))
        examples[key] = dict(id=key, dataset='a2', category='fabric', role=role, group=key,
                            label=label, tiny=bool(label), mask_pixels=label, lighting='standard',
                            width=56, height=56, image_path=key, image_member=None, rgb_sha256=key, file_sha256=key)
    return examples, image, mask


def fake_config():
    stages = {}
    for stage in ('P1','P2a','P2b','P3'):
        full = stage in ('P2b','P3')
        ids = ['22','23'] if stage == 'P3' else ['20','21']
        cases = [asdict(Treatment(a)) for a in ('L','M','H','U')]
        spec = dict(stage=stage, category='fabric', dataset='a2', queries=ids, timed=ids, cal=list(map(str,range(1,20))),
                    refs={'ref':'0'}, layers=[16], cases=cases, language=['L','M','H','U'] if full else [])
        stages[stage] = {'fabric':spec}
    return dict(stages=stages)


def test_components_geometry_and_8_connectivity():
    rgb = np.zeros((56, 56, 3), dtype=np.uint8)
    rgb[0, 0] = rgb[1, 1] = 80
    rgb[2, 5] = 255
    mask = rgb[:, :, 0] > 0
    entries = inspect(Image.fromarray(rgb), mask, ['N', 'Half', 'U'])
    assert len(entries) == 2 and entries[0]['area'] == 2 and entries[0]['touches_edge']
    assert entries[0]['source_contrast'] == pytest.approx(80*np.sqrt(3))
    assert entries[0]['arms']['N']['delta'] == 0
    assert entries[1]['arms']['Half']['vanished']
    full = inspect(Image.fromarray(rgb), np.ones_like(mask), ['N'])
    assert full[0]['source_contrast'] is None and full[0]['arms']['N']['delta'] is None


def test_device_selection_never_polls_or_uses_occupied_cards(monkeypatch):
    monkeypatch.setattr(devices.socket,'gethostname',lambda:'gpu41')
    calls = []
    def query(kind, fields):
        calls.append(kind)
        if kind == 'compute-apps':
            return [['GPU-2','99']]
        return [[str(i), f'GPU-{i}', 'NVIDIA GeForce RTX 3090', '24576', used, util, 'test']
                for i,(used,util) in enumerate([('4','0'),('4','50'),('4','0'),('2700','0')])]
    monkeypatch.setattr(devices, 'query', query)
    assert [c['index'] for c in devices.idle_cards()] == [0]
    assert calls == ['gpu','compute-apps']
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-2')
    with pytest.raises(RuntimeError, match='other processes'):
        devices.exclusive('GPU-2')


def test_confirmation_blocked_on_drift():
    lock = dict(selected='M', source_sha='src', protocol_sha='cfg')
    prior = dict(stage='P2b', status='passed', source_sha='src', protocol_sha='cfg', lock_sha=digest(lock))
    verify_gate('P3', prior, lock, 'cfg','src')
    for wrong in [None, dict(lock, selected='H'), dict(lock, protocol_sha='other')]:
        with pytest.raises(ValueError):
            verify_gate('P3', prior, wrong, 'cfg','src')
    with pytest.raises(ValueError):
        verify_gate('P2b', prior, None, 'cfg','src')


def test_shards_are_label_free_disjoint_and_complete():
    rows, _, _ = fake_rows()
    config = fake_config()
    for stage, matrix in config['stages'].items():
        for count in (1,3,8):
            tasks = run.work_items(matrix, rows, count, 'quality')
            ids = [i for shard in tasks for unit in shard for i in unit['ids']]
            assert Counter(ids) == Counter(matrix['fabric']['cal']+matrix['fabric']['queries'])
            assert not any('label' in r or 'mask_path' in r or 'tiny' in r
                           for shard in tasks for unit in shard for r in unit['rows'].values())
            if stage != 'P3':
                assert not set(ids) & {'22', '23'}
    assert order(['L','M']) == [['L','M'],['M','L']]*2


def synthetic_launch(task, path):
    path.mkdir()
    dump(path/'task.json', task)
    dump(path/'exit.json', dict(gpu_hours=0, code=0))
    for work in task['work']:
        spec, ids = work['spec'], work['ids']
        target = path/spec['category']
        target.mkdir()
        dump(target/'done.json', dict(ids=ids,card=task['card'],allocated=42,seconds=1.0))
        kind, mode = task['kind'], task['mode']
        if kind == 'probe':
            dump(target/('largest.json' if mode=='vision' else 'positions.json'), {})
            continue
        if kind in ('timing','profile'):
            dump(target/'timing.json',dict(arms=['L','M','H','U']))
        for arm, keys in evaluate.expected(spec).items():
            if kind == 'profile':
                dump(target/f'profile-{arm}.json', dict(kernels=['synthetic']))
                continue
            meta = geometry(56,56,arm)
            for i in ids:
                value = float(i in ('21','23'))
                common = dict(id=i,arm=arm,seconds=0.001)
                if kind == 'quality' and mode == 'vision':
                    name = f'{arm}-{i}.npz'
                    grid = np.full(meta.grid_shape(14), value, dtype=np.float32)
                    np.savez(target/name, **{k:grid for k in keys})
                    worker.append(target/'vision.jsonl',dict(**common,scores={k:[value,value] for k in keys},
                                                             file=name, sha256=sha(target/name)))
                elif kind == 'quality':
                    worker.append(target/'language.jsonl',dict(**common,yes_logit=value,no_logit=0.,margin=value,
                                  text='Yes.' if value else 'No.',answer=int(value),token_ids=[1]))
                else:
                    for r in range(4):
                        worker.append(target/'times.jsonl',dict(**common,mode=mode,score=value,margin=value,token_ids=[1],
                                                     repetition=r,rows=meta.rows,allocated=8,reserved=16))


def test_offline_campaign_resume_and_reject_evidence_drift(monkeypatch,tmp_path):
    config = fake_config()
    rows, image, mask = fake_rows()
    cards = [dict(index=i,uuid=f'GPU-FAKE-{i}') for i in range(2)]
    monkeypatch.setattr(run,'idle_cards',lambda:cards)
    monkeypatch.setattr(run,'launch',synthetic_launch)
    monkeypatch.setattr(evaluate,'load_rgb',lambda row:image)
    monkeypatch.setattr(evaluate,'load_mask',lambda row:mask if row['label'] else np.zeros_like(mask))
    record = dict(working_tree_hash=digest(run.source_state()),config_hash=digest(config))
    run.run(tmp_path,config,rows,record)
    monkeypatch.setattr(run, 'idle_cards', lambda: pytest.fail('completed run redispatched'))
    run.run(tmp_path,config,rows,record)
    p3 = evaluate.read(tmp_path/'P3/accepted.json')
    root = tmp_path/'P3'/p3['scores']
    summary = evaluate.read(root/'summary.json')
    assert summary['selected'] == 'M'  # a single simulated class must not choose L/H
    assert summary['aggregate']['16/H-M']['by_dataset']['a2']['tiny_recall']['valid_resamples'] == 2000
    ET.parse(root/'fabric/curve.svg')
    assert 'P3' in (root/'REPORT.md').read_text()
    evidence = next(tmp_path.glob('P2b/quality-vision/*/*/fabric/vision.jsonl'))
    evidence.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='Evidence drift'):
        run.run(tmp_path,config,rows,record)


def test_partial_atomic_receipt_cannot_replace_existing(tmp_path):
    path = tmp_path/'accepted.json'
    with pytest.raises(ValueError):
        run.publish(path, dict(x=float('nan')))
    assert not path.exists()
    run.publish(path, dict(status='passed'))
    with pytest.raises(FileExistsError):
        run.publish(path,dict(status='changed'))
    assert json.loads(path.read_bytes()) == {'status':'passed'}


def test_worker_and_timing_optional_oom(monkeypatch,tmp_path):
    from fad import timing
    from itertools import count
    import torch

    rows, image, _ = fake_rows()
    spec = fake_config()['stages']['P1']['fabric']
    spec['cases'] = [asdict(Treatment(a)) for a in ('M','N')]
    spec['cal'] = []
    ids = spec['queries']
    class FakeVision:
        calls = 0
        fail_at = 1

        def encode(self, rgb, arm, layers, **kw):
            if arm == 'N':
                self.calls += 1
                if self.calls >= self.fail_at:
                    raise torch.cuda.OutOfMemoryError('synthetic OOM')
            return arm

    def fake_match(query, bank, **kw):
        grid = np.zeros(geometry(56,56,query).grid_shape(14), np.float32)
        return {16:(grid,0.,0.)}

    for module in (timing,worker):
        monkeypatch.setattr(module,'load_rgb',lambda row:image)
        monkeypatch.setattr(module,'match',fake_match)
        monkeypatch.setattr(module,'synchronized',count().__next__)
        monkeypatch.setattr(module,'peak',lambda:dict(allocated=100,reserved=200))
        monkeypatch.setattr(module,'exclusive',lambda uid:None)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda:None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    quality = tmp_path/'quality'
    quality.mkdir()
    model = FakeVision()
    worker.vision_quality(model, spec, rows, ids, quality)
    assert model.calls == 2
    dump(quality/'done.json',dict(ids=ids))
    predictions, gaps = evaluate.collect(spec, [quality], 'vision')
    assert len(gaps) == 2 and all(item['arm']=='N' for item in gaps)
    assert len(predictions) == 2
    # OOM after warm-up and one successful call. Discard the partial diagnostic series.
    model.calls, model.fail_at = 0, 7
    clock = tmp_path/'clock'
    clock.mkdir()
    timing.benchmark(model,dict(mode='vision',kind='timing',card={'uuid':'GPU-T'}),spec,rows,clock,0.5)
    valid = evaluate.timing_records(spec,'vision',clock,predictions)
    assert set(valid) == {'M'} and len(valid['M']) == 8
    assert evaluate.read(clock/'timing.json')['missing'] == ['N']


def test_main_output_and_timing_validation_reject_silent_drops(tmp_path):
    rows, _, _ = fake_rows()
    spec = fake_config()['stages']['P1']['fabric']
    ids = spec['cal'] + spec['queries']
    dump(tmp_path/'done.json',dict(ids=ids))
    (tmp_path/'vision.jsonl').write_text('')
    with pytest.raises(ValueError,match='Missing'):
        evaluate.collect(spec, [tmp_path], 'vision')
    dump(tmp_path/'timing.json',dict(arms=['L','M','H']))
    with pytest.raises(ValueError,match='coverage'):
        evaluate.timing_records(spec,'vision',tmp_path,{})


def test_real_matrix_ids_and_shape_contract():
    import json
    from fad.assets import HOME
    from fad.data import read_manifest
    from fad.protocol import resolve, DEV, CONFIRM
    lock = evaluate.read(run.LOCK)
    if not Path(lock['manifest']).is_file():
        pytest.skip('requires gpu41 frozen P0 files')
    rows = read_manifest(lock['manifest'],lock['manifest_sha'])
    config = resolve(rows)
    root = HOME/'p0'/lock['preflight_run']/'check'
    assert config == evaluate.read(root/'matrix.json')
    stages = config['stages']
    assert set(stages['P2b']) == set(DEV)
    assert set(stages['P3']) == set(CONFIRM)
    assert sum(len(s['queries']) for s in stages['P2a'].values()) == 398
    assert sum(len(s['queries']) for s in stages['P1'].values()) == 6
    for stage in ('P2b','P3'):
        assert sum(len(s['queries']) for s in stages[stage].values()) == 926
    for category in set(DEV)&set(CONFIRM):
        dev = stages['P2b'][category]
        confirm = stages['P3'][category]
        assert not set(dev['queries']) & set(confirm['queries'])
        assert dev['cal'] == confirm['cal'] and dev['refs'] == confirm['refs']
    for category, spec in stages['P2a'].items():
        full = stages['P2b'][category]
        assert spec['queries'] == full['queries']
        assert all(case in full['cases'] for case in spec['cases'])
    # Match the expected input processor audit independently of model outputs.
    checks = json.loads((root/'processor.json').read_bytes())
    for category, record in checks.items():
        for arm, value in record['images'].items():
            g = value['geometry']
            expect = config['shapes'][f"{g['width']}x{g['height']}"][arm]
            assert value['patch_rows'] == expect['patches'] == 4*g['rows']
            assert value['grid'] == [expect['grid_thw']]
