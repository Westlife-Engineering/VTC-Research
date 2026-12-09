"""Find sampled GPU overlaps and retain invalidated attempt evidence."""
from bisect import bisect_left, bisect_right
import json
from pathlib import Path


def load_observations(paths):
    observations = {}
    for path in paths:
        if not path.is_file():
            continue
        with path.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    break
                for row in json.loads(line)['gpus']:
                    observations.setdefault(row['uuid'], []).append(row)
    return {uuid: (list(map(lambda row: row['timestamp'], ordered)), ordered)
            for uuid, rows in observations.items()
            for ordered in [sorted(rows, key=lambda row: row['timestamp'])]}


def overlapping_applications(evidence, observations):
    times, rows = observations.get(evidence['gpu_uuid'], ([], []))
    start = evidence['start_unix_ns'] / 1e9
    end = evidence['end_unix_ns'] / 1e9
    return [dict(timestamp=row['timestamp'], used_mib=row['used_mib'], apps=foreign)
            for row in rows[bisect_left(times, start):bisect_right(times, end)]
            for foreign in [[app for app in row['apps'] if app['pid'] != evidence['pid']]]
            if foreign]


def reconcile(root, method, observations, record):
    invalidated = 0
    for marker in sorted((root / method).glob('*/*/done.json')):
        accepted = json.loads(marker.read_text())
        raw = Path(accepted['evidence'])
        evidence = json.loads(raw.read_text())
        overlaps = overlapping_applications(evidence, observations)
        if not overlaps:
            continue
        # Keep the original approval and timings with the rejected attempt.
        rejected = raw.parent / 'invalidated-done.json'
        marker.replace(rejected)
        (raw.parent / 'interference.json').write_text(json.dumps(overlaps, indent=2) + '\n')
        record('case-invalidated', method=method, card=evidence['gpu_index'], case=str(marker.parent),
               attempt=str(raw.parent), overlap=overlaps)
        invalidated += 1
    if invalidated:
        method_done = root / f'{method}.done'
        if method_done.exists():
            method_done.unlink()
    return invalidated
