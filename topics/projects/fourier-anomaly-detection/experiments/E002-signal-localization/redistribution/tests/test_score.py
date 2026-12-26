"""Synthetic CPU checks for the trusted join. No GPU or project data."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from redistribution import score
from redistribution.pixel import _component_rates


def receipt():
    rows = [dict(uid='a', component=i, **_component_rates(n, 5000000, 4., 49999, 3,
            (n*3000000, 2*n, 0, 1))) for i, n in [(1, 10000), (2, 1)]]
    return dict(version=score.VERSION, images=1, regions=2, methods={'Q11': rows})


def test_exact_rank_replay_and_corrupt_order():
    data = receipt()
    expected = [('a', 1, 10000, 5000000), ('a', 2, 1, 5000000)]
    score.check_ranking(data, ['Q11'], expected)
    assert data['methods']['Q11'][0]['wins'] > 2**32
    for name, value in [('uid', 'b'), ('component', 2), ('bg_threshold', 3.), ('bg_equal', 0),
                        ('pixels', 20), ('auc', 0.75), ('top01', 0.1), ('wins', -1)]:
        bad = copy.deepcopy(data)
        bad['methods']['Q11'][0][name] = value
        with pytest.raises(AssertionError):
            score.check_ranking(bad, ['Q11'], expected)
    with pytest.raises(AssertionError):
        score.check_ranking(data, ['Q11'], expected[::-1])


def test_sparse_graph_audit_for_exact_half_region_and_untouched(monkeypatch):
    # The diagonal pixels form a single region. The reference window obtains exactly half.
    mask = np.zeros((64, 64), dtype=bool)
    mask[[4, 5, 63], [4, 5, 63]] = True
    gt = score.base.components(mask)
    locations = np.array([[0, 0, 10, 10, 5], [0, 0, 59, 59, 5], [9, 9, 15, 15, 5]])
    values, _, _ = score.base.visible_metrics(gt, locations)
    table = pd.DataFrame(locations, columns=['x1', 'y1', 'x2', 'y2', 'side'])
    for k, v in values.items():
        table[k] = v
    table['pixels'], table['regions'] = 3, 2
    assert table.coverage.tolist() == [0.5, 1., 0.]
    previous = score.audit.source_ids
    monkeypatch.setattr(score.audit, 'data', SimpleNamespace(load_mask=lambda r: r['mask']))
    with score.development_rows({'sample': {'mask': mask}}):
        assert score.audit.mask_check(('sample', table))['tiny_components'] == 2
    assert score.audit.source_ids is previous
