"""Recompute the E006 gpu41 ledger from process receipts using only the standard library."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile


EXPERIMENT = Path(__file__).resolve().parents[2]
REPO = EXPERIMENT.parents[4]
RAW = REPO / '.tmp/e006'
EXT = 'extension/'
FLEETS = {
    'original64': 'fleet',
    'F155': EXT + 'fleet',
    'P5': EXT + 'challengers/fleet',
    'P10': EXT + 'wide/fleet',
    'P16': EXT + 'expanded_normal/fleet',
    'P17': EXT + 'site_intervention/fleet',
    'P19': EXT + 'spatial_coverage/fleet',
    'P25': EXT + 'residual_scale/fleet',
}
# Some pools are accounted for in the same study but have separate receipts.
STAGES = [
    ('original64', 'original64', 'scheduled', FLEETS['original64'] + '/slots', 'g*-*'),
    ('preparation', 'replay', 'scheduled', EXT + 'replay', '[0-7]'),
    ('preparation', 'cal_support', 'scheduled', EXT + 'support', '[0-7]'),
    ('F155', 'main', 'scheduled', FLEETS['F155'] + '/slots', 'g*-*'),
    ('F155', 'adaptive_normal', 'scheduled', EXT + 'adaptive/response-fleet/slots', 'g*-*'),
    ('P5', 'main', 'scheduled', FLEETS['P5'] + '/slots', 'g*-*'),
    ('P10', 'main', 'scheduled', FLEETS['P10'] + '/slots', 'g*-*'),
    ('P16', 'main', 'scheduled', FLEETS['P16'] + '/slots', 'g*-*'),
    ('P17', 'main', 'scheduled', FLEETS['P17'] + '/slots', 'g*-*'),
    ('P19', 'main', 'scheduled', FLEETS['P19'] + '/slots', 'g*-*'),
    ('P25', 'main', 'scheduled', FLEETS['P25'] + '/slots', 'g*-*'),
    ('P17', 'dev_readback', 'readback', EXT + 'operations/replay-p17', '[0-7]'),
    ('P19', 'coverage_readback', 'readback', EXT + 'operations/replay-p19n', '[0-7]'),
    ('P19', 'coverage_readback', 'readback', EXT + 'operations/replay-p19n2', '[0-7]'),
    ('P19', 'coverage_readback', 'readback', EXT + 'operations/replay-p19m', '[0-7]'),
    ('P19', 'coverage_complement', 'handoff', EXT + 'operations/replay-p19tail', '[0-7]'),
]
EXPECTED_CARDS = {
    EXT + 'replay': set(range(8)),
    EXT + 'support': set(range(8)),
    EXT + 'operations/replay-p17': set(range(1, 8)),
    EXT + 'operations/replay-p19n': set(range(8)),
    EXT + 'operations/replay-p19n2': {3},
    EXT + 'operations/replay-p19m': set(range(8)),
    EXT + 'operations/replay-p19tail': set(range(8)),
}


def relative(path):
    return str(path.relative_to(REPO))


def utc(stamp):
    if stamp is not None:
        return datetime.fromtimestamp(stamp, timezone.utc).isoformat()


def read_receipt(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def process(folder, study, segment, category, inventory, issues):
    begin_path, end_path = (folder / name for name in ('start.json', 'end.json'))
    try:
        begin, begin_hash = read_receipt(begin_path)
    except FileNotFoundError:
        issues.append(f'Missing start receipt: {relative(begin_path)}')
        return None
    try:
        end, end_hash = read_receipt(end_path)
    except FileNotFoundError:
        end, end_hash = {}, None
    card = begin['physical']
    uuid = begin.get('uuid') or begin['state']['uuid']
    if inventory[str(card)]['uuid'] != uuid:
        raise ValueError(f'Physical GPU identity mismatch at {relative(begin_path)}')
    start, stop = begin['start'], end.get('end')
    if not isfinite(start) or (end_hash and (not isfinite(stop) or stop < start)):
        raise ValueError(f'Invalid interval at {relative(folder)}')
    if end.get('physical', card) != card or end.get('start', start) != start:
        raise ValueError(f'Inconsistent endpoints at {relative(folder)}')
    pid = begin.get('pid')
    if (folder / 'pid.json').is_file():
        pid = json.loads((folder / 'pid.json').read_bytes())['pid']
    rc = end.get('rc', end.get('code'))
    outcome = 'open'
    if end:
        if rc is None and 'success' not in end:
            raise ValueError(f'Missing outcome in {relative(end_path)}')
        outcome = 'failed' if rc not in (None, 0) or end.get('success') is False else 'closed'
    return dict(
        study=study, segment=segment, category=category, physical=card, uuid=uuid, pid=pid,
        start=start, end=stop, start_utc=utc(start), end_utc=utc(stop),
        seconds=None if stop is None else stop - start, union_seconds=None,
        outcome=outcome, rc=rc, reason=end.get('reason'),
        assignments=end.get('jobs'), completed_readback_rows=end.get('completed'),
        start_receipt=relative(begin_path), start_sha256=begin_hash,
        end_receipt=relative(end_path) if end else None, end_sha256=end_hash,
    )


def accounting(rows):
    """Allocate union time to the interval that opened each occupied segment."""
    overlaps = []
    active = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r['start'], r['start_receipt'])):
        if row['end'] is None:
            continue
        card = row['physical']
        start, end = row['start'], row['end']
        occupied = [r for r in active[card] if r['end'] > start]
        for prior in occupied:
            shared = min(end, prior['end']) - start
            if shared > 0:
                overlaps.append(dict(
                    physical=card, begin_utc=utc(start), end_utc=utc(start + shared),
                    seconds=shared, earlier=prior['start_receipt'], later=row['start_receipt'],
                ))
        previous_end = max((r['end'] for r in occupied), default=start)
        row['union_seconds'] = max(0, end - previous_end)
        active[card] = [*occupied, row]
    return overlaps


def aggregate(rows):
    closed = [r for r in rows if r['outcome'] != 'open']
    seconds = fsum(r['seconds'] for r in closed)
    union = fsum(r['union_seconds'] for r in closed)
    return dict(
        processes=len(rows), closed=len(closed), open=len(rows) - len(closed),
        failed=sum(r['outcome'] == 'failed' for r in closed),
        gpu_hours=seconds / 3600, gpu_hours_union=union / 3600,
        overlap_seconds=seconds - union,
        failed_process_gpu_hours=fsum(r['seconds'] for r in closed if r['outcome'] == 'failed') / 3600,
        completed_readback_rows=sum(r['completed_readback_rows'] or 0 for r in closed),
    )


def event_records(path):
    with path.open() as file:
        for line in file:
            # A live watcher can be between writes at EOF.
            if line.endswith('\n'):
                yield json.loads(line)


def fleet_evidence(study, directory, rows, issues):
    root = RAW / directory
    event_path = root / 'events.jsonl'
    resources_path = root / 'resources.jsonl'
    latest_resources = None
    if resources_path.is_file():
        for record in event_records(resources_path):
            latest_resources = record
    else:
        issues.append(f'Missing scheduler resource samples: {relative(resources_path)}')
    slot_map = {Path(r['start_receipt']).parent.name: r for r in rows}
    attempts, releases, handoffs, shutdowns, failures = [], [], [], [], []
    completions = {}
    if not event_path.is_file():
        issues.append(f'Missing scheduler event log: {relative(event_path)}')
    for event in event_records(event_path) if event_path.is_file() else ():
        kind, slot = event['event'], event.get('slot')
        if kind == 'launch':
            row = slot_map.get(slot)
            if row is None or row['pid'] != event['pid'] or row['physical'] != event['gpu']:
                issues.append(f'Launch event without matching process receipt: {relative(event_path)} {slot}')
        elif kind == 'release':
            releases.append(slot)
        elif kind == 'assign' and event['attempt'] != 'attempt-001':
            attempts.append({key: event[key] for key in ('key', 'attempt', 'slot', 'gpu', 'time')})
        elif kind == 'complete':
            completions[event['key']] = event['time']
        elif kind == 'failed':
            failures.append({key: event[key] for key in ('key', 'attempt', 'rc', 'gpu', 'time')})
        elif kind in ('start_handoff', 'handoff_complete'):
            handoffs.append(event)
        elif kind == 'shutdown':
            shutdowns.append(event)
    for attempt in attempts:
        completed = completions.get(attempt['key'])
        if completed is not None and completed >= attempt['time']:
            attempt['later_completion_time'] = completed
    for slot in releases:
        if slot not in slot_map or slot_map[slot]['end'] is None:
            issues.append(f'Release event without matching end receipt: {relative(event_path)} {slot}')
    return dict(
        study=study, source=relative(event_path), retries=attempts, failed_attempts=failures,
        handoff_events=handoffs, last_shutdown=shutdowns[-1] if shutdowns else None,
        resources_source=relative(resources_path), last_resource_sample=latest_resources,
    )


def prelaunch_handoffs():
    """The first complement invocations yielded while the primary process still owned the card."""
    results = []
    root = RAW / EXT / 'operations'
    for card in range(8):
        log = root / f'wc-readback-p19tail-{card}.log'
        rc = log.with_suffix('.rc')
        if log.is_file() and rc.is_file() and 'device already occupied, yielding' in log.read_text():
            results.append(dict(
                physical=card, source=relative(log), rc_source=relative(rc),
                rc=int(rc.read_text()), outcome='yielded_before_gpu_load',
            ))
    return results


def collect():
    issues, rows = [], []
    inventory, inventory_hash = read_receipt(RAW / 'fleet/inventory.json')
    original_summary = EXPERIMENT / 'results/gpu_summary.csv'
    with original_summary.open(newline='') as file:
        original_hours = float(next(csv.DictReader(file))['gpu_hours'])
    original_sessions = EXPERIMENT / 'results/gpu_sessions.csv'
    with original_sessions.open(newline='') as file:
        archived = {r['slot']: r for r in csv.DictReader(file)}
    for study, segment, category, directory, pattern in STAGES:
        folders = sorted(p for p in (RAW / directory).glob(pattern) if p.is_dir())
        if not folders:
            issues.append(f'No process receipts under {relative(RAW / directory)}')
        if directory in EXPECTED_CARDS:
            missing = EXPECTED_CARDS[directory] - {int(p.name) for p in folders}
            if missing:
                issues.append(f'Missing physical cards {sorted(missing)} under {relative(RAW / directory)}')
        for folder in folders:
            row = process(folder, study, segment, category, inventory, issues)
            if row is not None:
                rows.append(row)
    registered = {RAW / stage[3] for stage in STAGES}
    extension = RAW / EXT
    for pattern in ('*/fleet/slots', '*/response-fleet/slots', 'operations/replay-*'):
        for folder in sorted(extension.glob(pattern)):
            if folder not in registered and any(folder.glob('*/start.json')):
                issues.append(f'Unregistered process receipts under {relative(folder)}')
    originals = {Path(r['start_receipt']).parent.name: r for r in rows if r['study'] == 'original64'}
    if set(originals) != set(archived) or any(
        any(r[key] != float(archived[slot][key]) for key in ('physical', 'pid', 'start', 'end'))
        for slot, r in originals.items() if slot in archived
    ):
        issues.append(f'Raw original process receipts disagree with {relative(original_sessions)}')
    return rows, issues, original_hours, original_summary, inventory_hash


def write_output(path, writer):
    with NamedTemporaryFile(mode='w', newline='', encoding='utf-8', dir=path.parent,
                            prefix='.' + path.name + '.', delete=False) as file:
        try:
            writer(file)
            file.close()
            Path(file.name).replace(path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def write_csv(path, rows):
    def writer(file):
        output = csv.DictWriter(file, fieldnames=rows[0].keys())
        output.writeheader()
        output.writerows(rows)
    write_output(path, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='directory for ledger outputs')
    parser.add_argument('--partial', action='store_true', help='preview closed receipts and list open processes')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == RAW or RAW in output.parents:
        parser.error('output must be outside the raw evidence directory')

    rows, issues, original_hours, original_source, inventory_hash = collect()
    rows.sort(key=lambda r: (r['start'], r['study'], r['physical']))
    overlaps = accounting(rows)
    by_segment = defaultdict(list)
    by_category = defaultdict(list)
    by_card = defaultdict(list)
    for row in rows:
        by_segment[row['study'], row['segment'], row['category']].append(row)
        by_category[row['category']].append(row)
        by_card[row['physical']].append(row)
    summaries = [
        dict(study=study, segment=segment, category=category, **aggregate(by_segment[study, segment, category]))
        for study, segment, category in dict.fromkeys(stage[:3] for stage in STAGES)
    ]
    scheduled = by_category['scheduled']
    fleets = {
        study: fleet_evidence(study, root,
            [r for r in scheduled if r['study'] == study and r['segment'] in ('main', 'original64')], issues)
        for study, root in FLEETS.items()
    }
    fleets['adaptive_normal'] = fleet_evidence('adaptive_normal', EXT + 'adaptive/response-fleet',
        by_segment['F155', 'adaptive_normal', 'scheduled'], issues)

    original = summaries[0]['gpu_hours']
    if not isclose(original, original_hours, rel_tol=0, abs_tol=1e-9):
        issues.append('Original raw receipt GPU hours disagree with the published summary')
    cumulative = aggregate([r for r in scheduled if r['study'] != 'P25'])['gpu_hours']
    shutdown = fleets['P19']['last_shutdown']
    if shutdown is None or not isclose(cumulative, shutdown['hours'], rel_tol=0, abs_tol=1e-9):
        issues.append('Closed receipts through P19 disagree with historical P19 shutdown hours')
    p25 = fleets['P25']['last_shutdown']
    if p25 and not any(r['end'] is None for r in by_segment['P25', 'main', 'scheduled']):
        if not isclose(aggregate(scheduled)['gpu_hours'], p25['hours'], rel_tol=0, abs_tol=1e-9):
            issues.append('Closed scheduled receipts through P25 disagree with P25 shutdown hours')
    else:
        issues.append('P25 has no reconciled shutdown receipt')

    open_receipts = [r['start_receipt'] for r in rows if r['end'] is None]
    payload = dict(
        host='gpu41', gpu_model='RTX 3090', evidence_class='local-measurement',
        recorded_at_utc=utc(datetime.now(timezone.utc).timestamp()), partial=args.partial,
        status='complete' if not issues and not open_receipts else 'incomplete',
        method=dict(
            gpu_hours='Sum of closed GPU-assigned process receipt windows, divided by 3600.',
            gpu_hours_union='Per-physical-card union of closed windows. Overlap is assigned to the earlier-starting interval.',
            overlap='Launch and reap timestamps bound process windows. Timestamp overlap alone does not establish simultaneous CUDA execution.',
            scope='Includes startup, model loading, waits inside receipted windows, exit, and failed GPU process attempts. Idle gaps, CPU-only work and predecessor E005 are outside the GPU ledger.',
            auxiliary='Independent model readbacks and the P19 complement handoff have their own receipt windows. Auxiliary receipts identify the GPU UUID and physical card and omit worker PIDs.',
            open='Without an end receipt, hours are unset. Totals in an incomplete ledger cover closed receipts. The last watcher sample includes its own live booking estimate.',
        ),
        original_summary=dict(source=relative(original_source), hours=original_hours,
                              sha256=sha256(original_source.read_bytes()).hexdigest()),
        inventory=dict(source=relative(RAW / 'fleet/inventory.json'), sha256=inventory_hash),
        historical_scheduled_through_p19=dict(computed_gpu_hours=cumulative, recorded_gpu_hours=shutdown['hours'] if shutdown else None),
        totals=aggregate(rows), categories={key: aggregate(value) for key, value in by_category.items()},
        physical_cards={key: aggregate(value) for key, value in sorted(by_card.items())},
        segments=summaries, overlap_windows=overlaps, open_receipts=open_receipts,
        unmeasured_or_unreconciled=issues, fleet_evidence=fleets,
        prelaunch_handoff_attempts=prelaunch_handoffs(),
    )
    output.mkdir(parents=True, exist_ok=True)
    if rows:
        write_csv(output / 'gpu_processes.csv', rows)
    write_csv(output / 'gpu_ledger.csv', summaries)
    write_output(output / 'gpu_ledger.json', lambda f: print(json.dumps(payload, indent=2, allow_nan=False), file=f))

    total = payload['totals']
    print(f"{payload['status']}: {total['gpu_hours']:.6f} process GPU h, "
          f"{total['gpu_hours_union']:.6f} GPU h after interval union; {len(open_receipts)} open")
    for issue in issues:
        print(issue)
    return 0 if args.partial or payload['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
