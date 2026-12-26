"""Identity-only replay of E001 P0 historical annotations, never a scoring input.

Reads only the P0 row audit, the release archive-name inventory and synchronized
source records. The output is accepted only at the three exact P0 file digests.
This does not reconstruct the original execution logs or re-verify ZIP streams.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys

from fad import audit, audit_history, audit_sources, data
from signalops.provenance import ROOT, HERE, checked, read, sha, write
from .sources import AUDIT, OUT, PARENT, PIN

PROJECTS = HERE.parents[2]
INDUSTRIAL = PROJECTS/'efficient-industrial-vtc/experiments'
BANK = INDUSTRIAL/'E001-lightweight-routing/realbank/sources.py'
QA = INDUSTRIAL/'E002-defect-context'
S0 = INDUSTRIAL/'E003-real-iad-scorer'
E010 = PROJECTS/'fourier-backbone-landscape/experiments/E010-defect-frequency-localization'
P0 = PARENT/'P0.md'
ROLES = OUT/'roles-without-history.jsonl'
EXPECTED = {
    'manifest': '1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8',
    'supports': 'a5d4b0e21e6af029d910cbffe08a4839cda3ea17eb0d6947274af358a94735cf',
    'confirmation': 'e1d794ae03c56fe02bc28b32159a5a318c4a8552fddab06d2f485d0d01c43d2b',
}


def _algorithms():
    # Import only deterministic sampling functions. The historical feature-bank
    # package entry point imports model code, so load its pure source selector alone.
    sys.path[:0] = [str(S0), str(QA)]
    try:
        from s0 import manifest
        from diagnostics import cohort
    finally:
        del sys.path[:2]
    assert Path(manifest.__file__) == S0/'s0/manifest.py'
    assert Path(cohort.__file__) == QA/'diagnostics/cohort.py'
    bank = runpy.run_path(str(BANK))
    assert bank['CATALOG_SHA'] == audit_history.S0_CATALOG_SHA256
    assert manifest.DATASET_REVISION == cohort.REVISION == bank['REVISION'] == audit_sources.REAL_REVISION
    return manifest, cohort, bank


def _catalog(rows, training, s0):
    """Project P0 fields into the S0 view schema and repeat realiad/freeze.py roles.

    E003/results/DATA.md reports just one linked pair of objects in the release,
    in button_battery and phone_battery. Neither is in this three-class subset.
    """
    grouped = defaultdict(list)
    for r in rows:
        if r['dataset'] != 'real':
            continue
        key = r['canonical_path']
        obj = key.rsplit('/',1)[0]
        assert obj == r['group'][5:] and key == r['image_member']
        state = ('visible' if r['mask_pixels'] else 'excluded' if r['label']
                 else 'normal' if r['object_code'] == 'OK' else 'invisible')
        grouped[obj].append(dict(
            view_id=key, image_member=key, object_id=obj, group_id=obj, category=r['category'],
            source_sha256=r['file_sha256'], rgb_sha256=r['rgb_sha256'], mask_sha256=r['mask_sha256'],
            mask_member=r['mask_member'], mask_pixels=r['mask_pixels'], official_split=r['official_pool'],
            camera=r['camera'], object_defect_code=r['object_code'], official_view_code=r['view_code'],
            visibility=state, visibility_evidence='P0 member, object and nonzero mask audit'))
    assert len(grouped) == 3067
    for obj, views in grouped.items():
        assert len(views) == 5 and len({r['camera'] for r in views}) == 5
        if not any(r['visibility'] == 'visible' for r in views):
            for r in views:
                if r['visibility'] == 'invisible':
                    r['visibility'] = 'excluded'
    for cat in data.REAL_CATEGORIES:
        def order(domain, objects):
            return sorted(objects, key=lambda obj:s0.hash_order(42,domain,obj))
        keys = order('object', [obj for obj in grouped if obj.split('/')[0] == cat])
        a, b = len(keys)*8//10, len(keys)*9//10
        dev = order('development', keys[b:])
        bank = set(order('bank', [obj for obj in keys[:a]
                   if all(r['visibility']=='normal' for r in grouped[obj])])[:32])
        for role, objects in [('train',keys[:a]), ('calibration',keys[a:b]),
                              ('design',dev[:len(dev)//2]), ('confirmation',dev[len(dev)//2:])]:
            for obj in objects:
                for r in grouped[obj]:
                    r['role'] = ('held-out' if cat not in training else 'bank' if obj in bank else role)
    return {r['view_id']:r for obj in sorted(grouped) for r in grouped[obj]}


def _sample(cat, catalog, training, s0, cohort, bank):
    # The 24 category queues are independent. Take the quota of this category
    # in each original round robin. E003 reports 4096 distinct training objects.
    # Both scoped categories have all three training strata and both design strata.
    index = training.index(cat)
    def quota(total):
        return total//24 + int(index < total%24)
    rows = [r for r in catalog.values() if r['category'] == cat]
    fields = ('view_id','object_id','category','role','source_sha256','rgb_sha256',
              'mask_sha256','visibility','visibility_evidence')
    views = (s0.View(**{k:r[k] for k in fields}) for r in catalog.values() if r['category'] in (cat,'mint'))
    m = s0.Manifest(views, dataset_revision=s0.DATASET_REVISION, training_categories=[cat], held_out=['mint'])
    assert len(s0.training_strata(m,seed=42)[cat]) == 3
    nested = s0.nested_samples(m, (quota(128),quota(4096)),seed=42)
    yield 'E003/smoke', nested[quota(128)]
    yield 'E003/train', nested[quota(4096)]

    # The 512-way design draw takes two states per category per round.
    # Within this subset a group cannot be both normal and visibly defective.
    count = quota(512//2)
    design = [r for r in rows if r['role']=='design']
    picked = {}
    for r in sorted(design,key=lambda r:s0.hash_order(42,'design-view',r['view_id'])):
        if r['visibility'] in ('normal','visible'):
            picked.setdefault(r['group_id'],r)
    selected = []
    for state in ('normal','visible'):
        part = [r for r in picked.values() if r['visibility']==state][:count]
        assert len(part) == count
        selected.extend(part)
    yield 'E003/design', [r['view_id'] for r in selected]

    def pairs(source, used=()):
        candidates, _ = cohort._pair_candidates(source,seed=42)
        pairs = cohort._pick_pairs(candidates,cohort.PAIR_LIMIT,seed=42,s0_groups=used)
        assert len(pairs) == 4
        return [r['view_id'] for pair in pairs for r in pair]

    ids = pairs(design, [r['group_id'] for r in selected])
    yield 'E002/real-design/design_images', ids
    if cat in sorted(training,key=lambda c:cohort.order_key(42,'category',c))[:cohort.PAIR_LIMIT]:
        yield 'E002/real-design/quick_images', ids[:2]
    # diagnostics/review.py::_select uses the same pair selector without S0 avoidance.
    yield 'E002/real-review/design_images', pairs([r for r in rows if r['role']=='confirmation'])
    calibration = cohort._calibration([r for r in rows if r['role']=='calibration'],seed=42)
    assert len(calibration) == 10
    yield 'E002/real-design/calibration_images', [r['view_id'] for r in calibration]
    excluded = {r['group_id'] for r in calibration}
    for role, label, domain in [('bank','references','bank'),
                                ('calibration','calibration','E001-realbank-merger-calibration')]:
        groups = defaultdict(dict)
        for r in rows:
            if r['role'] == role and r['group_id'] not in excluded and bank['normal'](r):
                groups[r['group_id']][r['camera']] = r
        chosen = bank['balanced_members'](groups,domain)
        assert len(chosen) == 32
        yield 'E001/'+label, [r['view_id'] for r in chosen]


def _jsonl(rows):
    return b''.join((json.dumps(r,sort_keys=True,allow_nan=False,ensure_ascii=False)+'\n').encode()
                    for r in rows)


def replay(out=None):
    if not __debug__:
        raise RuntimeError('identity replay requires assertions')
    checked(P0,'85e79c2b084825587b209a6e070dd669383b7211d0119fe54aaaef00697178c1')
    checked(S0/'results/DATA.md','a55c7370cabcf744fd566d103e2522ae2ee9ce5fd75bbfba213439855b84b1ab')
    checked(AUDIT/'sources.json',PIN)
    raw = audit._scan_rows(AUDIT)
    assert audit.duplicate_groups(raw) == (set(),[])
    groups, _ = audit.eligible_groups(raw,set())
    rows = data.read_manifest(ROLES)
    assert rows == audit.freeze_rows(groups,audit_history.Exposure())
    s0, cohort, bank = _algorithms()
    entries = audit_sources.release_entries(ROOT/'assets')
    classes = [Path(name).stem for name in entries if name.startswith('realiad_1024/')]
    assert len(classes) == 30
    training = sorted(classes, key=lambda c:s0.hash_order(42,'category',c))[:24]
    assert data.REAL_CATEGORIES - set(training) == {'mint'}
    exposure = audit_history.Exposure()
    # P0.md records prior catalog coverage of all real views. The exact P0
    # source audit supplies the hashes, without claiming a new 30-class audit.
    catalog = exposure.integrity_catalog = _catalog(raw,training,s0)
    with (S0/'results/s0/paired_category_visible.csv').open() as f:
        n_visible = {r['category']:int(r['visible_n']) for r in csv.DictReader(f)}
    assert set(n_visible) == set(training)
    for cat in sorted(data.REAL_CATEGORIES & set(training)):
        for label, ids in _sample(cat,catalog,training,s0,cohort,bank):
            if label == 'E003/design':
                assert len(ids) == 2*n_visible[cat]
            for key in ids:
                assert exposure._row('efficient-industrial/'+label,catalog[key])
    # E010/extension.py uses only positive test images. P0.md explicitly
    # traces 384 of 384 retained Real-IAD positives. All retained normals
    # have all-normal siblings. No historical image or feature is opened.
    positives = [r for r in rows if r['dataset']=='real' and r['label']]
    assert len(positives)==384 and all(r['official_pool']=='test' and r['mask_pixels'] for r in positives)
    assert all(r['object_code']=='OK' for r in rows if r['dataset']=='real' and not r['label'])
    for r in positives:
        assert exposure._add('fourier-backbone/E010/scored',r['image_member'],r['file_sha256'])
    for r in rows:
        exposure.annotate(r)
    data.validate_manifest(rows)
    payload = _jsonl(rows)
    observed = {k:hashlib.sha256(v).hexdigest() for k,v in {
        'manifest':payload, 'supports':_jsonl(r for r in rows if r['role'] not in ('dev','confirm')),
        'confirmation':_jsonl(r for r in rows if r['role']=='confirm')}.items()}
    if observed != EXPECTED:
        raise ValueError(f'P0 history did not match the frozen files: {observed}')
    sources = [P0, PARENT/'fad/audit_history.py', BANK, S0/'s0/manifest.py', S0/'realiad/freeze.py',
               S0/'realiad/audit.py', S0/'results/DATA.md', S0/'results/s0/paired_category_visible.csv',
               QA/'diagnostics/cohort.py', QA/'diagnostics/questions.py', QA/'diagnostics/review.py',
               E010/'extension.py', Path(__file__)]
    receipt = dict(sha256=observed, inventory=PIN, roles_sha256=sha(ROLES), rows=len(rows),
                   exposure=dict(Counter(r['historical_exposure'] for r in rows)),
                   sources={str(p.relative_to(PROJECTS)):sha(p) for p in sources},
                   scope='P0 metadata reconstruction only. No historical logs or ZIP bytes verified.')
    if out is not None:
        out.mkdir(mode=0o700,exist_ok=False)
        (out/'manifest.jsonl').write_bytes(payload)
        checked(out/'manifest.jsonl',EXPECTED['manifest'])
        write(out/'receipt.json',receipt)
    return receipt


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New private run directory for the verified replay')
    print(json.dumps(replay(parser.parse_args().out),sort_keys=True))
