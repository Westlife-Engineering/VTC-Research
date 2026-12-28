"""Frozen calibration, answer-position and image-dependence controls for Real-IAD."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

from .data import load_image, load_rows
from .data_build import (CAMERAS, DATA, LOCK, NONE, REV, ROOT, SEED, external_hashes, key,
                         render, require, uri, verify, write)
from .score_io import FIELDS, load_manifest

RECEIPT = '1d2eeaaa6b837daf928f498ef3e7b7f3c3042181ebf83408abf69539e343f928'
REFERENCE = ('support_view_ids', 'support_group_ids', 'supports', 'support_sha256s')
SHIFT = dict(vis=1, type=4, loc=2, binding=2)
VERSION = 'lt-control-v1'


def sources(root):
    """Read only accepted source panels, including the already fixed bank slots."""
    receipt = root / 'data-receipt.json'
    verify(receipt, RECEIPT)
    digests = json.loads(receipt.read_bytes())['outputs']
    panels, bank = {}, {}
    occupied = set()
    for name in ('warm', 'route', 'tune', 'dev1', 'dev2', 'dev3', 'pair_train', 'pair_dev'):
        path = root / (name + '.jsonl')
        verify(path, digests[path.name]['sha256'])
        records = load_rows(path)
        if name in ('dev1', 'dev2'):
            panels[name] = records
        for item in records:
            for r in ([item['left'], item['right']] if name.startswith('pair') else [item]):
                occupied.update([r['group_id'], r['object_id'], r['image_sha256'], r['rgb_sha256'],
                                 *r['support_group_ids'], *r['support_sha256s']])
                if r['role'] == 'design':
                    cell = r['category'], r['camera']
                    refs = {f: r[f] for f in REFERENCE}
                    require(r['support_role'] == 'bank' and bank.setdefault(cell, refs) == refs,
                            'inconsistent bank')
    require(len(bank) == 120, 'incomplete bank')
    return panels, bank, occupied


def control(row, name, *, anchor=None, mate=None, pair_id=None):
    """The photographed query owns every label. The anchor supplies only the menu."""
    source = anchor or row
    result = dict(row, questions={}, version=VERSION, control=name, pair_id=pair_id,
                  mate_view_id=mate and mate['view_id'])
    for field, q in source['questions'].items():
        old = row['questions'][field]
        truth = old['semantic_answer']
        menu = {val: q['options'][k] for k, val in q['option_ids'].items()}
        require(truth in menu and len(menu) == len(q['letters']), 'missing or ambiguous target')
        shift = SHIFT[field] if name.endswith('_rev') else 0
        options = list(menu)
        # Use the development stem for calibration while retaining its actual source role.
        body = {'view_id': row['view_id'], 'role': 'design', 'questions': {}}
        render(body, field, menu, options[shift:] + options[:shift], truth)
        item = body['questions'][field]
        item.update(question_id=key(VERSION, name, row['view_id'], field),
                    parent_question_id=old['question_id'], prompt_question_id=q['question_id'],
                    order_shift=shift)
        if not shift:
            require(item['prompt'] == q['prompt'], 'changed source prompt')
        result['questions'][field] = item
    return result


def matched(name, rows):
    """Maximum one-to-one matching inside exact product/camera cells, normals first."""
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cells[row['category'], row['camera']][row['visibility']].append(row)
    pairs = []
    for cell in cells.values():
        def ranked(state):
            return sorted(cell[state], key=lambda r: key('match', name, r['group_id']))
        for pos, neg in zip(ranked('visible'), ranked('normal') + ranked('invisible')):
            require(pos['group_id'] != neg['group_id'] and all(pos[k] == neg[k] for k in REFERENCE),
                    'invalid match')
            ident = key('pair', name, pos['view_id'], neg['view_id'])
            pairs.append((ident, pos, neg))
    for reverse in (False, True):
        stem = name + ('_pair_rev' if reverse else '_pair')
        panel = []
        for ident, pos, neg in sorted(pairs):
            kwargs = dict(anchor=pos, pair_id=ident)
            a = control(pos, stem, mate=neg, **kwargs)
            b = control(neg, stem, mate=pos, **kwargs)
            for field in FIELDS:
                yes, no = a['questions'][field], b['questions'][field]
                require(yes['prompt'] == no['prompt'] and yes['option_ids'] == no['option_ids']
                        and no['semantic_answer'] == ('No' if field == 'vis' else NONE)
                        and yes['answer'] != no['answer'], 'invalid counterfactual')
            panel.extend([a, b] if int(ident, 16) % 2 else [b, a])
        yield stem, panel


def eligible_calibration(occupied):
    verify(DATA / 'lock.json', LOCK)
    lock = json.loads((DATA / 'lock.json').read_bytes())
    require(lock['dataset_revision'] == REV, 'wrong release')
    path = DATA / 'catalog-calibration.jsonl'
    verify(path, lock['files'][path.name])
    prior = ROOT / 'E002/real-design/calibration_images.jsonl'
    verify(prior, '6582ef399e7b40dec0ea4b756fcc5e7cb0fcf16af51e4540fd6bce1e7dd04029')
    old = {r['group_id'] for r in load_rows(prior)}
    require(len(old) == 240, 'old calibration cohort mismatch')
    groups = defaultdict(dict)
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            g = r['group_id']
            require(r['role'] == 'calibration' and g == r['object_id'] and
                    not {g, r['source_sha256'], r['rgb_sha256']} & occupied,
                    'calibration overlaps prior query or support')
            if g not in old:
                require(r['camera'] not in groups[g], 'duplicate calibration camera')
                groups[g][r['camera']] = r
    by_product = defaultdict(list)
    for gid, views in groups.items():
        require(sorted(views) == CAMERAS, 'missing calibration camera')
        if all(v['visibility'] == 'normal' and v['official_view_code'] == v['object_defect_code'] == 'OK'
               and v['mask_member'] is None and v['mask_sha256'] is None for v in views.values()):
            by_product[views['C1']['category']].append(gid)
    require(len(by_product) == 24 and min(map(len, by_product.values())) >= 20, 'insufficient normals')
    print('available after prior exclusion', {k: len(v) for k, v in by_product.items()}, flush=True)
    return groups, by_product


def calibration(bank, occupied):
    groups, products = eligible_calibration(occupied)
    sources_external, rgb_external = external_hashes()
    choices = {cat: sorted(ids, key=lambda gid: key('cal', cat, gid))
               for cat, ids in products.items()}
    base = []
    fingerprints = set()
    # Two views per cell in each 240-object half, always from different objects.
    for half in (0, 1):
        for cat, camera in sorted(bank, key=lambda x: key('sequence', half, *x)):
            for j in (0, 1):
                gid = choices[cat][10 * half + 2 * CAMERAS.index(camera) + j]
                r = groups[gid][camera]
                raw = load_image(uri(r)).tobytes()
                require(sha256(b'1024x1024\n' + raw).hexdigest() == r['rgb_sha256'], 'RGB mismatch')
                require(r['source_sha256'] not in sources_external and sha256(raw).hexdigest() not in rgb_external,
                        'external duplicate')
                require(fingerprints.isdisjoint((r['source_sha256'], r['rgb_sha256'])), 'duplicate photo')
                fingerprints.update((r['source_sha256'], r['rgb_sha256']))
                row = {k: r[k] for k in ('group_id', 'object_id', 'view_id', 'category', 'camera',
                                          'visibility', 'official_split', 'rgb_sha256', 'mask_sha256')}
                row.update(bank[cat, camera], image=uri(r), image_sha256=r['source_sha256'],
                           support_role='bank', seed=SEED, scope='per-camera', mask_pixels=0,
                           quadrant_counts=[], positive_sibling=None, code=NONE, loc=NONE,
                           questions={}, role='design')
                first_yes = (int(key('cal-order', half, cat, camera), 16) + j) % 2
                render(row, 'vis', dict(Yes='Yes', No='No'),
                       ['Yes', 'No'] if first_yes else ['No', 'Yes'], 'No')
                row['role'] = 'calibration'
                row['questions']['vis']['question_id'] = None
                base.append(row)
    return base


def build(root, output):
    panels, bank, occupied = sources(root)
    generated = {}
    for name, rows in panels.items():
        stem = name + '_rev'
        generated[stem] = [control(r, stem) for r in rows]
        generated.update(matched(name, rows))
    normals = calibration(bank, occupied)
    for stem in ('cal', 'cal_rev'):
        generated[stem] = [control(r, stem) for r in normals]
    seen = set()
    for name, rows in generated.items():
        for row in rows:
            for q in row['questions'].values():
                require(q['question_id'] not in seen, 'duplicate control question')
                seen.add(q['question_id'])
        print(name, Counter(r['visibility'] for r in rows), flush=True)
        write(output, name, rows)
        for shot in (1, 2):
            load_manifest(output / (name + '.jsonl'), FIELDS, [], shot)
    print('control questions', len(seen), flush=True)


def vis_margin(question, logits):
    """Align by semantic option even when A/B are reversed."""
    options = [question['option_ids'][k] for k in question['letters']]
    require(len(logits) == len(options) == 2 and set(options) == {'Yes', 'No'}, 'expected vis logits')
    value = float(logits[options.index('Yes')]) - float(logits[options.index('No')])
    require(math.isfinite(value), 'non-finite visibility margin')
    return value


def thresholds(margins):
    """Largest admissible empirical upper tails, never breaking ties inside a bin."""
    values = sorted(map(float, margins), reverse=True)
    require(values and all(map(math.isfinite, values)), 'expected finite calibration margins')
    return {f'{pct}%': values[len(values) * pct // 100] for pct in (5, 10)}


def _scores(panel, role, arms, supports):
    rows, predictions = panel
    values = {}
    for r in rows:
        gid = r['group_id']
        require(gid not in values and r['role'] == role and r['support_role'] == 'bank',
                'group or split conflict')
        require(r['visibility'] in (('normal',) if role == 'calibration' else
                                    ('normal', 'visible', 'invisible')), 'wrong cohort')
        slot = tuple(r['support_view_ids'])
        cell = r['category'], r['camera']
        require(len(slot) in (1, 2) and supports.setdefault(cell, slot) == slot, 'bank drift')
        q = r['questions']['vis']
        qid = q['question_id']
        require(qid in predictions, 'missing vis prediction')
        p = predictions[qid]
        require(p['question_id'] == qid and p['group_id'] == gid and p['field'] == 'vis' and
                p['view_id'] == r['view_id'] and p['target'] == q['target'] and
                tuple(p['support_view_ids']) == slot and
                p['prompt_sha256'] == sha256(q['prompt'].encode()).hexdigest(), 'prediction mismatch')
        if 'option_order' in p:
            require(p['option_order'] == [q['option_ids'][k] for k in q['letters']], 'wrong order')
        arms.add((p['adapter'], p['route'], len(slot)))
        values[gid] = r, vis_margin(q, p['logits'])
    require(values, 'empty panel')
    return values


def _orders(original, reverse):
    require(original.keys() == reverse.keys(), 'missing order')
    for gid, (r, _) in original.items():
        s, _ = reverse[gid]
        a, b = r['questions']['vis'], s['questions']['vis']
        stable = ('view_id', 'image_sha256', 'mask_pixels', 'visibility',
                  'camera', 'category', 'support_view_ids')
        require(all(r[k] == s[k] for k in stable) and r.get('pair_id') == s.get('pair_id'),
                'image mismatch')
        if r.get('control'):
            require(s.get('control') == r['control'] + '_rev', 'wrong reversed control')
        if r['role'] == 'calibration':
            require(r.get('control') == 'cal', 'expected calibration first order')
        require(a['question_id'] != b['question_id'] and a['semantic_answer'] == b['semantic_answer']
                and a['prompt'].splitlines()[0] == b['prompt'].splitlines()[0]
                and [a['option_ids'][k] for k in a['letters']] == [b['option_ids'][k] for k in reversed(b['letters'])],
                'order is not reversed')
    return {'original': {g: x for g, (_, x) in original.items()},
            'reverse': {g: x for g, (_, x) in reverse.items()},
            'mean': {g: 0.5*x + 0.5*reverse[g][1] for g, (_, x) in original.items()}}


def calibration_table(cal, cal_rev, dev, dev_rev):
    """Each input is (manifest rows, one validated prediction arm keyed by question ID)."""
    arms, supports = set(), {}
    a, b = (_scores(panel, 'calibration', arms, supports) for panel in (cal, cal_rev))
    x, y = (_scores(panel, 'design', arms, supports) for panel in (dev, dev_rev))
    require(len(arms) == 1 and len(a) in (240, 480) and a.keys().isdisjoint(x), 'incompatible cohorts')
    adapter, route, shot = arms.pop()
    calibration, evaluation = _orders(a, b), _orders(x, y)
    table = []
    for mode, scores in calibration.items():
        for target, tau in thresholds(scores.values()).items():
            row = dict(adapter=adapter, route=route, shot=shot, mode=mode, target=target, threshold=tau)
            slices = {'cal': scores, 'normal': {}, 'invisible': {}, 'visible': {}, 'tiny': {}}
            for gid, value in evaluation[mode].items():
                r, _ = x[gid]
                state = r['visibility']
                slices[state][gid] = value
                if state == 'visible' and 0 < r['mask_pixels'] * 400 < 1024**2:
                    slices['tiny'][gid] = value
            for name, subset in slices.items():
                n = len(subset)
                hits = sum(value > tau for value in subset.values())
                suffix = 'recall' if name in ('visible', 'tiny') else 'fpr'
                row.update({name + '_n': n, name + '_alarms': hits,
                            name + '_' + suffix: hits / n if n else None})
            table.append(row)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    build(args.root, args.output or args.root)
