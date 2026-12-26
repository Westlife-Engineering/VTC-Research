from dataclasses import asdict

import pytest

import parallel_score as scheduler
from fad.protocol import LAYERS, STAGES, treatments


def test_gpu0_never_falls_back_to_another_card(monkeypatch):
    allowed = dict(index=0, uuid=scheduler.DEVICE)
    unrelated = [dict(index=2, uuid='another'), dict(index=0, uuid='replaced'),
                 dict(index=1, uuid=scheduler.DEVICE)]
    monkeypatch.setattr(scheduler.time, 'sleep', lambda sec: None)
    monkeypatch.setattr(scheduler.devices, 'idle_cards', lambda: unrelated)
    assert scheduler.gpu0() == []
    polls = iter([unrelated, unrelated+[allowed]])
    monkeypatch.setattr(scheduler.devices, 'idle_cards', lambda: next(polls))
    assert scheduler.gpu0() == [allowed]


def test_split_keeps_readouts_and_all_paired_endpoints_together():
    totals = {}
    for stage in ('P2b', 'P3'):
        n_vision = n_language = 0
        for category in STAGES[stage]:
            square = category in {'bottle_cap', 'mint', 'usb_adaptor'}
            cases = treatments(stage, category, square, {'ref', 'ref2', 'ref3'})
            language = list('LMHU') + (['S'] if category == 'sheet_metal' else [])
            spec = dict(stage=stage, category=category, cases=[asdict(c) for c in cases],
                        language=language, layers=list(LAYERS))
            parts = scheduler.partition(spec)
            targets = [key for part in parts for key in scheduler.keys(part)]
            pairs = [key for part in parts for key in scheduler.edges(part)]
            assert sorted(targets) == sorted(scheduler.keys(spec))
            assert sorted(pairs) == sorted(scheduler.edges(spec))
            assert sum(bool(p['language']) for p in parts) == 1
            assert sum(16 in p['layers'] for p in parts) == 1
            assert all(('merger' in p['layers']) == (32 in p['layers']) for p in parts)
            n_language += len(language)
            n_vision += len(targets) - len(language)
        totals[stage] = (n_vision, n_language)
    assert totals == {'P2b': (642, 29), 'P3': (468, 28)}


def test_refuses_unexpected_scope_and_avoids_parallel_disk_io(tmp_path):
    with pytest.raises(ValueError):
        scheduler.partition(dict(stage='P2a', layers=[16]))
    with pytest.raises(ValueError):
        scheduler.partition(dict(stage='P3', layers=[16]))
    assert scheduler.capacity(tmp_path) == 1


def test_schedule_equivalence_ignores_only_elapsed_time():
    def score(elapsed=2., ap=.8, sample=.1):
        return ({'M.M.ref.16': dict(pixel_seconds=elapsed, pixel_ap=ap)},
                {'16/H-M': {'draws': [sample]}})
    expected = scheduler.semantic_digest(score())
    assert scheduler.semantic_digest(score(elapsed=9.)) == expected
    assert scheduler.semantic_digest(score(ap=.81)) != expected
    assert scheduler.semantic_digest(score(sample=.10001)) != expected
