"""Independent sklearn and direct enumeration checks of published point estimates."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from inputs import DATASETS, HERE, METHODS, dump, records
from evidence import RESULTS


def load(name):
    with (RESULTS / name).open() as handle:
        return list(csv.DictReader(handle))


def verify(root):
    rows = defaultdict(list)
    for r in records(root / 'joined.jsonl'):
        if r['split'] == 'test':
            rows[r['dataset'], r['category'], r['method']].append(r)
    errors = defaultdict(list)
    totals = defaultdict(list)
    for row in load('per_category.csv'):
        ds, cat, m = (row[k] for k in ('dataset', 'category', 'method'))
        group = rows[ds, cat, m]
        y = np.array([x['label'] for x in group], dtype=bool)
        tiny = np.array([x['tiny'] for x in group])
        a = np.array([x['alarm'] for x in group])
        score = np.array([x['score'] for x in group])
        fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
        # Highest positive count at each fixed FP count, using exact score ties.
        last = np.flatnonzero(np.r_[np.diff(fpr) != 0, True])
        tiny_tp = (score[tiny,None] >= thresholds[last]).sum(0)
        estimates = dict(
            macro_auroc_pct=100 * roc_auc_score(y,score),
            macro_ap_pct=100 * average_precision_score(y,score),
            recall_at_5fpr_pct=100*np.interp(.05, fpr[last],tpr[last]),
            tiny_recall_at_5fpr_pct=100*np.interp(.05, fpr[last],tiny_tp)/tiny.sum() if tiny.any() else None,
            tiny_recall_pct=100*a[tiny].mean() if tiny.any() else None,
            fpr_pct=100*a[~y].mean(), recall_pct=100*a[y].mean(),
        )
        for k,v in estimates.items():
            if v is None:
                assert row[k]==''
                continue
            errors[k].append(abs(float(row[k])-v))
            weight = (1 if k.startswith('macro') else int((~y).sum()) if k=='fpr_pct'
                      else int(tiny.sum()) if k.startswith('tiny') else int(y.sum()))
            totals[ds,m,k].append((v,weight))
        for k,z in dict(tp=y&a, fp=~y&a, tn=~y&~a, fn=y&~a, tiny_tp=tiny&a).items():
            assert z.sum() == int(row[k])
    assert len(rows) == 27*6
    main = load('main_results.csv')
    assert len(main) == 12
    for row in main:
        for k in errors:
            values,weights = zip(*totals[row['dataset'],row['method'],k])
            errors[k].append(abs(np.average(values,weights=weights)-float(row[k])))
    assert max(map(max,errors.values())) < 1e-8
    for ds in DATASETS:
        assert sum(int(r['n']) for r in load('branches.csv')
                   if r['dataset']==ds and r['split']=='test') == (2162 if ds=='VisA' else 1725)
    ci = load('confidence_intervals.csv')
    assert all(int(r['reps'])==2000 and int(r['seed'])==42 for r in ci)
    summary=dict(product_methods=len(rows),main_rows=len(main),max_abs_error_pp={k:max(v) for k,v in errors.items()},
                 intervals=len(ci),partial_intervals=sum(0<int(r['valid_reps'])<2000 for r in ci))
    if (root/'independent-check.json').exists():
        assert json.loads((root/'independent-check.json').read_bytes()) == summary
    else:
        dump(root/'independent-check.json',summary)
    print(summary)


if __name__=='__main__':
    verify(Path(json.loads((HERE/'resolved.json').read_bytes())['root']))
