import csv
from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from audit_results import check_rank, predictions, tree
from check_real_ap import rank_ap
from export_results import csv_file, export_class, export_macro
from figures import curves, intervals, ORDER


def test_rank_and_pixel_crosscheck_handle_ties():
    # Positive 1 ties one negative, positive 2 outranks both negatives.
    auc, ap = check_rank(dict(a=.4, b=.7, c=.4, d=.2), dict(a=1, b=1, c=0, d=0))
    assert auc == pytest.approx(.875)
    assert ap == pytest.approx((1 + 2/3) / 2)
    assert rank_ap(np.array([.4, .7]), np.array([.4, .2])) == pytest.approx(ap)
    assert rank_ap(np.ones(4), np.ones(2)) == pytest.approx(4/6)
    assert check_rank({'a': 1.}, {'a': 1}) == (None, None)


def test_audit_rejects_duplicate_images_and_changes_tree_hash(tmp_path):
    root = tmp_path/'0'/'cat'
    root.mkdir(parents=True)
    path = root/'vision.jsonl'
    row = '{"id":"one","scores":{"M.M.ref.16":[0.4, 0.6]}}\n'
    path.write_text(row)
    old = tree(tmp_path)
    path.write_text(row*2)
    assert tree(tmp_path) != old
    spec = dict(category='cat', cal=[], queries=['one'], language=[])
    with pytest.raises(ValueError, match='duplicate'):
        predictions({'quality-vision': tmp_path}, spec)


def test_exports_distinguish_continuous_thresholds_and_answers(tmp_path):
    tables = defaultdict(list)
    tag = dict(stage='P3', dataset='real', category='demo')
    metrics = dict(delta=.1, base=.2, candidate=.3, ci=[-.2, .5], valid_resamples=1999, degenerate=False)
    pair = dict(metrics=dict(tiny_recall=metrics), base_only_ids=[], candidate_only_ids=[], common_ids=['one'],
                changes={k: dict(all=dict(wrong_to_right=v), tiny=None, normal=None, positive=None)
                         for k, v in [('threshold', 1), ('answer', 0)]})
    export_class(tables, tag, dict(metrics={}, comparisons={'lang/H-U': pair}))
    assert [(r['kind'], r['wrong_to_right']) for r in tables['changes']] == [('threshold',1), ('answer',0)]
    values = {'tiny_recall': dict(metrics, participants=['real/demo'])}
    combo = dict(by_dataset=dict(real=values), equal_dataset={}, equal_class=values)
    export_macro(tables, 'P3', {'aggregate': {'lang/H-U':combo}})
    csv_file(tmp_path/'macro.csv', tables['macro'])
    with (tmp_path/'macro.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and rows[0]['draws'] == '1999'
    assert rows[0]['scope'] == 'real' and rows[1]['scope'] == 'equal_class'


def test_svg_panels_with_zero_effects_and_missing_diagnostic(tmp_path):
    scores, times = [], []
    for stage, cats in ORDER.items():
        for cat in cats:
            for i,a in enumerate(['L','M','H','U','S','Half']):
                scores.append(dict(stage=stage, category=cat, arm=a, ref='M', layer=16, support='ref',
                                   tiny_recall=0, tiny_detected=0, tiny=3, false_positives=1, normal=3,
                                   pixel_ap=.3, status='passed'))
                times.append(dict(stage=stage, scope=cat, mode='vision', arm=a, p50=.1+i*.1))
    macros = [dict(stage='P3', pair=branch+'/'+pair, scope=scope, metric=metric, lo=0, hi=0, delta=0)
              for scope in ('a2','real','equal_dataset') for branch in ('16', 'lang')
              for pair in ('H-M','H-U','L-M') for metric in ('tiny_recall','fpr','pixel_ap','image_ap')]
    for name, records in [('scores', scores), ('timing', times), ('macro', macros)]:
        csv_file(tmp_path/(name+'.csv'), records)
    for stage in ORDER:
        curves(tmp_path, tmp_path, stage)
    intervals(tmp_path, tmp_path)
    assert len(list(tmp_path.glob('*.svg'))) == 4
    for figure in tmp_path.glob('*.svg'):
        root = ET.parse(figure).getroot()
        width, height = int(root.attrib['width']), int(root.attrib['height'])
        for item in root.findall('.//{*}text'):
            assert 0 <= float(item.attrib['x']) <= width and 0 <= float(item.attrib['y']) <= height


def test_independent_interval_weights_pair_the_same_scene():
    from check_intervals import counts
    from fad.stats import _bootstrap
    rows = {
        str(i): dict(group=g, mask_pixels=pixels, width=100, height=100)
        for i, (g,pixels) in enumerate([('c',0), ('a',1), ('a',3), ('b',6), ('d',0), ('e',29)])
    }
    weights = counts(rows, list(rows), 'a2', 'fabric')
    np.testing.assert_equal(weights[:,1], weights[:,2])
    strata = dict(a='tiny', b='tiny', c='normal', d='normal', e='other')
    source = _bootstrap(sorted(strata), strata, 'a2', 'fabric', 2000)
    np.testing.assert_equal(weights[1:], source[:,[2,0,0,1,3,4]])


def test_round_sensitivity_keeps_official_clocks_and_detects_interruption():
    from export_results import round_checks
    records = [dict(repetition=i, seconds=s) for i,s in enumerate((9, 1, 3, 2))]
    result = round_checks(records)
    assert result['p50'] == 2.5 and result['rep_0_p50'] == 9 and result['omit_0_p50'] == 2
    with pytest.raises(ValueError, match='unbalanced'):
        round_checks(records[:-1])
