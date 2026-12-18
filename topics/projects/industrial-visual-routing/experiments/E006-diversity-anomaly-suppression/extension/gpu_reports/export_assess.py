"""Export signed E006 assessment CSVs without running an assessment."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re


EXTENSION = Path(__file__).resolve().parents[1]
DATASETS = ('VisA', 'MVTec', 'KSDD2')
STAGES = {
    'P17': ('site_intervention', 'site-assessment-', 'assessment.json'),
    'P19': ('spatial_coverage', 'coverage-assessment-', 'assessment.json'),
    'P25': ('residual_scale', 'residual-scale-assessment-', 'static-assessment.json'),
}
LIMIT = 4_800_000
INDEX = 'index.csv'
SOURCE_FIELDS = ('source_rows', 'source_bytes', 'source_sha256', 'run_id', 'source', 'receipt_sha256')
FIELDS = ('table', 'part', 'shard', 'rows', 'bytes', 'shard_sha256') + SOURCE_FIELDS


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(raw):
    return sha256(raw).hexdigest()


def _marker(path):
    _require(not path.stat().st_mode & 0o222, f'Unsealed receipt: {path}')
    raw = path.read_bytes()
    return json.loads(raw), _hash(raw)


def _receipt(stage, dataset, folder, seal_path):
    seal, _ = _marker(seal_path)
    definition = seal['definition']
    encoded = json.dumps(definition, allow_nan=False, separators=(',', ':'), sort_keys=True).encode()
    stamp = seal['stamp']
    _require(_hash(encoded) == stamp, f'Assessment seal changed: {seal_path}')

    config, config_hash = _marker(folder / 'config.json')
    draws, draws_hash = _marker(folder / 'accepted.json')
    report, report_hash = _marker(folder / 'report' / 'accepted.json')
    scope = config['scope']
    design = scope['design']
    sources = definition['sources' if stage == 'P25' else 'files']
    _require(config['tag'] == STAGES[stage][1] + dataset
             and config['run'] == draws['run'] == folder.name
             and draws['registered'] == config_hash and draws['config'] == design
             and design['dataset'] == dataset and design['arms'] == definition['arms']
             and scope['coordinator'] == sources['../draw_run.py']
             and design['hash'] == sources['../route_statistics.py']
             and design['stamp'] == report['stamp'] == stamp,
             f'Assessment Run, seal or draw receipt mismatch: {folder.name}')
    if stage == 'P25':
        _require(report['inputs'] == {'draws': draws_hash, 'config': config_hash}
                 and config['authorization'] == definition['authorization'],
                 f'P25 report input receipt mismatch: {folder.name}')
    else:
        _require(report['source'] == draws_hash, f'Report draw receipt mismatch: {folder.name}')
    return report['files'], report_hash


def _source(stage, dataset):
    from common6 import R, run_dir

    directory, prefix, seal_name = STAGES[stage]
    folder = run_dir(prefix + dataset)
    _require(folder.resolve().parent == R / 'runs', f'Unexpected assessment Run path: {folder}')
    files, signature = _receipt(stage, dataset, folder, R / 'extension' / directory / seal_name)
    return folder / 'report', files, signature


def _destination(stage, dataset):
    _require(stage in STAGES and dataset in DATASETS, f'Unknown assessment: {stage} {dataset}')
    return EXTENSION / STAGES[stage][0] / 'results' / 'evaluation' / dataset


def _records(raw):
    """Yield the raw bytes of each logical CSV record, including any embedded newlines."""
    lines = io.StringIO(raw.decode('utf-8'), newline='')
    pending = []

    def physical_lines():
        for line in lines:
            pending.append(line)
            yield line

    for row in csv.reader(physical_lines(), strict=True):
        yield ''.join(pending).encode('utf-8'), row
        pending.clear()


def _split(raw):
    records = _records(raw)
    header, columns = next(records, (b'', []))
    _require(len(header) < LIMIT and columns and len(columns) == len(set(columns)), 'Invalid CSV header')
    part = bytearray(header)
    rows = 0
    for record, fields in records:
        _require(len(fields) == len(columns), 'CSV row width differs from header')
        _require(len(header) + len(record) < LIMIT, 'CSV row exceeds the shard size limit')
        if len(part) + len(record) >= LIMIT:
            yield bytes(part), rows
            part, rows = bytearray(header), 0
        part.extend(record)
        rows += 1
    yield bytes(part), rows


def _prepare(stage, report, files, receipt_hash):
    _require(files and all(re.fullmatch(r'[A-Za-z0-9_]+', key) and key != 'index' for key in files),
             'Invalid assessment table inventory')
    _require({path.name for path in report.glob('*.csv')} == {key + '.csv' for key in files},
             f'Report table inventory differs from receipt: {report}')
    run_id = report.parent.name
    index = io.StringIO(newline='')
    writer = csv.DictWriter(index, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    shards = {}
    for key, expected in sorted(files.items()):
        path = report / (key + '.csv')
        if stage == 'P25':
            _require(not path.stat().st_mode & 0o222, f'Unsealed P25 table: {path}')
        raw = path.read_bytes()
        _require(len(raw) == expected['bytes'] and _hash(raw) == expected['sha256'],
                 f'Table differs from receipt: {path}')
        parts = list(_split(raw))
        _require(sum(rows for _, rows in parts) == expected['rows'], f'Table row count differs: {path}')
        for number, (part, rows) in enumerate(parts, 1):
            name = path.name if len(parts) == 1 else f'{key}.part{number:04d}.csv'
            shards[name] = part
            writer.writerow(dict(
                table=key, part=number, shard=name, rows=rows, bytes=len(part), shard_sha256=_hash(part),
                source_rows=expected['rows'], source_bytes=expected['bytes'], source_sha256=expected['sha256'],
                run_id=run_id, source=f'runs/{run_id}/report/{path.name}', receipt_sha256=receipt_hash,
            ))
    shards[INDEX] = index.getvalue().encode('utf-8')
    _require(len(shards[INDEX]) < LIMIT, 'Assessment index exceeds the shard size limit')
    return shards


def _publish(destination, shards):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    created = []
    try:
        for name, raw in shards.items():
            path = destination / name
            with path.open('xb') as stream:
                created.append(path)
                stream.write(raw)
    except BaseException:
        for path in created:
            path.unlink()
        destination.rmdir()
        raise


def read(stage, dataset, key):
    """Return the requested exported table as ordered string-valued dictionaries."""
    destination = _destination(stage, dataset)
    with (destination / INDEX).open(newline='', encoding='utf-8') as stream:
        parts = [row for row in csv.DictReader(stream) if row['table'] == key]
    if not parts:
        raise KeyError(key)

    original = bytearray()
    rows = []
    header = None
    first = parts[0]
    for number, part in enumerate(parts, 1):
        expected_name = key + '.csv' if len(parts) == 1 else f'{key}.part{number:04d}.csv'
        _require(part['part'] == str(number) and Path(expected_name).name == part['shard'] == expected_name
                 and all(part[field] == first[field] for field in SOURCE_FIELDS),
                 f'Unexpected shard order or provenance for {key}')
        raw = (destination / expected_name).read_bytes()
        _require(len(raw) == int(part['bytes']) < LIMIT and _hash(raw) == part['shard_sha256'],
                 f'Shard differs from index: {expected_name}')
        records = _records(raw)
        part_header, names = next(records)
        if header is None:
            header = part_header
            original.extend(header)
        _require(part_header == header, f'Shard header differs: {expected_name}')
        previous_rows = len(rows)
        for record, values in records:
            _require(len(names) == len(values), f'Shard row width differs: {expected_name}')
            original.extend(record)
            rows.append(dict(zip(names, values)))
        _require(len(rows) - previous_rows == int(part['rows']), f'Shard row count differs: {expected_name}')
    _require(len(rows) == int(first['source_rows']) and len(original) == int(first['source_bytes'])
             and _hash(original) == first['source_sha256'], f'Reconstructed table differs: {key}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()

    destination = _destination(args.stage, args.dataset)
    shards = _prepare(args.stage, *_source(args.stage, args.dataset))
    if args.verify:
        _require({path.name for path in destination.iterdir()} == shards.keys(),
                 f'Exported file inventory differs: {destination}')
        for name, raw in shards.items():
            _require((destination / name).read_bytes() == raw, f'Export differs: {destination / name}')
    else:
        _publish(destination, shards)
    action = 'Verified' if args.verify else 'Exported'
    print(f'{action} {args.stage} {args.dataset}: {len(shards) - 1} shards in {destination}')


if __name__ == '__main__':
    main()
