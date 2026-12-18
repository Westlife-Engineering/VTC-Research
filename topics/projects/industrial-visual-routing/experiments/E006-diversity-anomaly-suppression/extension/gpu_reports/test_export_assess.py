"""Synthetic coverage of assessment provenance, lossless sharding and readback."""

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import export_assess as export


class AssessmentExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / 'runs' / 'example-run'
        self.report = self.run / 'report'
        self.report.mkdir(parents=True)

    def marker(self, path, data):
        if path.exists():
            path.chmod(0o600)
        raw = json.dumps(data, separators=(',', ':'), sort_keys=True).encode()
        path.write_bytes(raw)
        path.chmod(0o400)
        return export._hash(raw)

    def table(self, name, raw, rows):
        path = self.report / (name + '.csv')
        path.write_bytes(raw)
        path.chmod(0o400)
        return dict(rows=rows, bytes=len(raw), sha256=export._hash(raw))

    def test_all_receipt_formats_bind_run_and_inputs(self):
        for stage, dataset in zip(export.STAGES, export.DATASETS):
            with self.subTest(stage=stage, dataset=dataset):
                sources = {'../draw_run.py': 'coordinator', '../route_statistics.py': 'statistics'}
                definition = dict(arms=['reference', 'route'])
                definition['sources' if stage == 'P25' else 'files'] = sources
                if stage == 'P25':
                    definition['authorization'] = 'current'
                stamp = export._hash(json.dumps(definition, separators=(',', ':'), sort_keys=True).encode())
                seal = self.root / 'seal.json'
                self.marker(seal, dict(stamp=stamp, definition=definition))
                design = dict(dataset=dataset, stamp=stamp, arms=definition['arms'], hash='statistics')
                config = self.marker(self.run / 'config.json', dict(
                    tag=export.STAGES[stage][1] + dataset, run=self.run.name, authorization='current',
                    scope=dict(design=design, coordinator='coordinator'),
                ))
                draws_path = self.run / 'accepted.json'
                record = dict(run=self.run.name, config=design, registered=config)
                draws = self.marker(draws_path, record)
                files = {'quality': dict(rows=1, bytes=2, sha256='table')}
                receipt = dict(stamp=stamp, files=files)
                if stage == 'P25':
                    receipt['inputs'] = dict(config=config, draws=draws)
                else:
                    receipt['source'] = draws
                signature = self.marker(self.report / 'accepted.json', receipt)
                self.assertEqual(export._receipt(stage, dataset, self.run, seal), (files, signature))
                self.marker(draws_path, dict(record, sealed=123.45))
                with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
                    export._receipt(stage, dataset, self.run, seal)

    def test_export_read_verify_and_refuse_overwrite(self):
        caption = '材,"quoted"\r\n' + 'a' * 920
        escaped = caption.replace('"', '""')
        table = 'id,text\r\n' + '\r\n'.join(f'{i},"{escaped}"' for i in range(6))
        raw = table.encode()
        files = {'quality': self.table('quality', raw, 6),
                 'controls': self.table('controls', b'id,value\n1,2\n', 1)}
        with patch.object(export, 'EXTENSION', self.root), patch.object(export, 'LIMIT', 2500), \
                patch.object(export, '_source', return_value=(self.report, files, 'receipt')):
            destination = export._destination('P17', 'VisA')
            cli = ['export_assess.py', 'P17', 'VisA']
            with patch.object(sys, 'argv', cli + ['--verify']):
                with self.assertRaises(FileNotFoundError):
                    export.main()
            self.assertFalse(destination.parent.exists())
            with patch.object(sys, 'argv', cli):
                export.main()
                with self.assertRaises(FileExistsError):
                    export.main()
            with patch.object(sys, 'argv', cli + ['--verify']):
                export.main()
            self.assertEqual(export.read('P17', 'VisA', 'quality'),
                             [{'id': str(i), 'text': caption} for i in range(6)])
            self.assertEqual(export.read('P17', 'VisA', 'controls'), [{'id': '1', 'value': '2'}])
            with self.assertRaises(KeyError):
                export.read('P17', 'VisA', 'missing')
            index = list(csv.DictReader(io.StringIO((destination / export.INDEX).read_text())))
            parts = [part for part in index if part['table'] == 'quality']
            self.assertEqual([part['rows'] for part in parts], ['2', '2', '2'])
            self.assertTrue(all(path.stat().st_size < export.LIMIT for path in destination.iterdir()))
            header = b'id,text\r\n'
            original = header + b''.join((destination / part['shard']).read_bytes()[len(header):]
                                         for part in parts)
            self.assertEqual(original, raw)
            (destination / parts[1]['shard']).write_bytes(header + b'damaged')
            with self.assertRaisesRegex(ValueError, 'Shard differs'):
                export.read('P17', 'VisA', 'quality')
            with patch.object(sys, 'argv', cli + ['--verify']), self.assertRaisesRegex(ValueError, 'Export differs'):
                export.main()

    def test_validate_every_table_before_creating_output(self):
        files = {'controls': self.table('controls', b'id\n1\n', 1),
                 'quality': self.table('quality', b'id\n2\n', 1)}
        files['quality']['sha256'] = 'damaged'
        with patch.object(export, 'EXTENSION', self.root), \
                patch.object(export, '_source', return_value=(self.report, files, 'receipt')), \
                patch.object(sys, 'argv', ['export_assess.py', 'P25', 'KSDD2']):
            with self.assertRaisesRegex(ValueError, 'Table differs'):
                export.main()
            self.assertFalse(export._destination('P25', 'KSDD2').parent.exists())

    def test_exact_limit_requires_another_shard(self):
        with patch.object(export, 'LIMIT', 6):
            self.assertEqual(list(export._split(b'x\na\nb\n')), [(b'x\na\n', 1), (b'x\nb\n', 1)])
            with self.assertRaisesRegex(ValueError, 'CSV row exceeds'):
                list(export._split(b'x\nabc\n'))


if __name__ == '__main__':
    unittest.main()
