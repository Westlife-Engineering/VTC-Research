"""Cross-check stage AP from restored maps with an in-memory negative-score sort.

Run on gpu41 after stage acceptance. Uses geometry and mask loading, no fad.pixel code.
Memory is bounded by the largest class at one readout and one arm at a time.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from audit_results import audit, lines, read, require, STAGES
from fad.data import load_mask
from fad.geometry import geometry, restore


def rank_ap(positives, negatives):
    """Only distinct positive scores contribute jumps to the exact AP sum."""
    thresholds, multiplicity = np.unique(positives, return_counts=True)
    negatives.sort()
    true = np.cumsum(multiplicity[::-1], dtype=np.int64)[::-1]
    false = len(negatives) - np.searchsorted(negatives, thresholds, side='left')
    return np.sum(multiplicity * (true / (true + false))) / len(positives)


def check_maps(data, rows, cat, arm):
    key = arm+'.M.ref.16'
    spec = data['specs'][cat]
    report = read(data['scores']/cat/'class.json')['metrics'][key]
    npix = report['pixel']['pixels']
    npos = report['pixel']['positives']
    pos = np.empty(npos, np.float32)
    neg = np.empty(npix-npos, np.float32)
    paths = {}
    for p in data['jobs']['quality-vision'].glob('*/'+cat+'/vision.jsonl'):
        for row in lines(p):
            if row['arm'] == arm and row['id'] in spec['queries']:
                require(row['id'] not in paths, 'duplicate map')
                paths[row['id']] = p.parent/row['file']
    require(set(paths) == set(spec['queries']), 'map coverage')
    a = b = 0
    for i in spec['queries']:
        r = rows[i]
        mask = load_mask(r)
        with np.load(paths[i], allow_pickle=False) as grids:
            scores = restore(grids[key], geometry(r['width'], r['height'], arm)).clip(0, 2)
        x, y = scores[mask], scores[~mask]
        pos[a:a+len(x)], neg[b:b+len(y)] = x, y
        a, b = a+len(x), b+len(y)
    require((a, b) == (len(pos), len(neg)), 'pixel denominator')
    independent = float(rank_ap(pos, neg))
    delta = independent - report['pixel_ap']
    require(abs(delta) < 1e-10, cat, arm, independent, report['pixel_ap'])
    return dict(stage=spec['stage'], category=cat, arm=arm, pixels=npix, positives=npos,
                pixel_ap=report['pixel_ap'], independent_ap=independent, difference=delta)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('campaign', type=Path)
    cli.add_argument('stage', choices=STAGES)
    cli.add_argument('out', type=Path)
    cli.add_argument('--arms', choices=list('LMHU'), nargs='+', default=['M'])
    args = cli.parse_args()
    rows, _, stages, _ = audit(args.campaign, args.stage)
    data = stages[args.stage]
    with args.out.open('x', encoding='utf-8', newline='') as f:
        writer = None
        for cat in data['specs']:
            for arm in args.arms:
                rec = check_maps(data, rows, cat, arm)
                if not writer:
                    writer = csv.DictWriter(f, fieldnames=list(rec), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(rec)
                f.flush()
                print(cat, arm, rec['difference'], flush=True)
