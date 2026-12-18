"""Local CPU checks for compact replay, including original P33 worker dispatch."""

import ast
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import compact_draws as compact

P33 = Path(__file__).resolve().parents[1] / 'tri_everywhere' / 'te_bootstrap.py'


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def encoded(record):
    return json.dumps(record, sort_keys=True).encode()


def fixed(path, record, verify):
    if not verify and not path.exists():
        path.write_bytes(encoded(dict(record, sealed=1)))
    actual = json.loads(path.read_bytes())
    del actual['sealed']
    compact._require(actual == record, 'changed receipt')


def make_boot(folder):
    """Load the original worker routing functions without initializing research inputs."""
    name = '_test_compact_' + folder.name.replace('-', '_')
    boot = ModuleType(name)
    boot.__file__ = str(P33)
    source = ast.parse(P33.read_text())
    methods = {'relative', 'batches', 'build', 'read', 'run', 'check'}
    source.body = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    exec(compile(source, str(P33), 'exec'), vars(boot))
    boot.WIDTH = 2048
    boot.ROOT = folder
    boot.t = SimpleNamespace(K='KSDD2')
    boot.draw = SimpleNamespace(DRAWS=2001)
    boot.spec = lambda d: {'dataset': d}
    boot.load = lambda p: json.loads(p.read_bytes())
    boot.hashfile = hashfile
    boot.digest = lambda r: sha256(encoded(r)).hexdigest()
    boot.require = compact._require
    boot.run_dir = lambda _: folder
    boot.tag = lambda d: 'compact-test-' + d
    boot.s = SimpleNamespace(rs=SimpleNamespace(fixed=fixed))
    boot.alerts = SimpleNamespace(compute=Mock(side_effect=lambda _, sub, __: sub.copy()))
    boot.precision = boot.alerts
    return boot


class CompactDraws(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix='compact-draws-test-')
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.file = self.folder / 'groups' / 'test.zst'

    def test_exact_roundtrip_both_dtypes(self):
        fp_bits = np.array([0, 1 << 63, 0x7ff8000000000001, 0x7ff8000000000002,
                            0x7ff0000000000000, 0xffffffffffffffff], dtype=np.uint64)
        for words in (fp_bits, fp_bits.astype(np.uint32)):
            dtype = np.float64 if words.dtype == np.uint64 else np.uint32
            values = np.broadcast_to(words, (9, len(words))).copy()
            values[2] = words[::-1]
            values[3] = (words << 1)
            values = values.view(dtype)
            path = self.file.with_name(f'{np.dtype(dtype).name}.zst')
            receipt = compact.write_tile(path, values)
            output = compact.read_tile(path, receipt, values.shape, values.dtype)
            self.assertEqual(receipt['unique_rows'], 3)
            self.assertEqual(receipt['raw_sha256'], sha256(values.tobytes()).hexdigest())
            self.assertEqual(output.tobytes(), values.tobytes())
            self.assertTrue(output.flags.c_contiguous and output.flags.aligned)
            self.assertFalse(output.flags.writeable)
            self.assertTrue(path.stat().st_mode & 0o444)
            self.assertFalse(path.stat().st_mode & 0o222)

    def test_delta_modular_overflow(self):
        words = np.arange(128 * 19, dtype=np.uint32).reshape(128, 19) - np.uint32(400)
        unique, inverse = compact._unique_rows(words)
        payload = compact._encode(unique, inverse, delta=True)
        self.file.parent.mkdir()
        self.file.write_bytes(payload)
        record = dict(unique_rows=len(words), transform='row-delta+byte-shuffle',
                      data=sha256(payload).hexdigest(), raw_sha256=compact.raw_sha256(words))
        decoded = compact.read_tile(self.file, record, words.shape, words.dtype)
        np.testing.assert_array_equal(decoded, words)

    def test_reject_payload_digest_raw_digest_and_trailing_frame(self):
        values = np.zeros((9, 100), dtype=np.uint32)
        record = compact.write_tile(self.file, values)
        self.file.chmod(0o600)
        data = self.file.read_bytes()
        self.file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'compressed SHA-256'):
            compact.read_tile(self.file, record, values.shape, values.dtype)
        self.file.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'raw SHA-256'):
            compact.read_tile(self.file, dict(record, raw_sha256='0' * 64), values.shape, values.dtype)
        appended = data + data
        self.file.write_bytes(appended)
        with self.assertRaisesRegex(ValueError, 'frame size'):
            compact.read_tile(self.file, dict(record, data=sha256(appended).hexdigest()),
                              values.shape, values.dtype)

    def test_orphan_keeps_existing_frame(self):
        values = np.zeros((9, 20), dtype=np.uint32)
        receipt = compact.write_tile(self.file, values)
        self.assertEqual(compact.write_tile(self.file, values), receipt)
        values[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'compressed SHA-256'):
            compact.write_tile(self.file, values)
        self.assertEqual(hashfile(self.file), receipt['data'])
        self.assertEqual(list(self.file.parent.iterdir()), [self.file])

    def test_private_stage_restart_verify_and_signed_joint_read(self):
        stages = [make_boot(self.folder / name) for name in ('compact', 'untouched')]
        boot, untouched = stages
        boot.ROOT.mkdir()
        old_build, old_read = untouched.build, untouched.read
        untouched.__name__ = 'te_bootstrap'
        with patch.dict(sys.modules, {x.__name__: x for x in stages}):
            with self.assertRaisesRegex(ValueError, 'private'):
                compact.install(untouched)
            compact.install(boot)
            installed = boot.build
            compact.install(boot)
            self.assertIs(boot.build, installed)
            self.assertIs(untouched.build, old_build)
            self.assertIs(untouched.read, old_read)
            self.assertNotIn('compact_draws', untouched.spec('VisA'))
            dataset = 'VisA'
            design = boot.spec(dataset)
            self.assertEqual(design['compact_draws'], compact.signature())
            stamp = boot.digest(design)
            tiles = np.arange(4, dtype=np.uint32)[:, None] * np.ones((1, 2001), dtype=np.uint32)
            args = (dataset, [0, 1], [tiles, tiles], [0, 1], boot.ROOT, stamp)
            boot.JOB = (*args, False)
            tasks = boot.batches([4, 4])
            with patch.object(compact.shutil, 'disk_usage', return_value=SimpleNamespace(free=20 * 2**30)):
                with mp.get_context('fork').Pool(2) as pool:
                    completed = pool.map(boot.build, tasks)
            self.assertEqual(boot.alerts.compute.call_count, 0)
            marks = {loc: digest for loc, digest, _ in completed}
            self.assertEqual(boot.build(tasks[0])[:2], completed[0][:2])
            self.assertEqual(boot.alerts.compute.call_count, 0)

            tile_proof = (boot.ROOT / completed[0][0]).with_suffix('.json')
            tile_proof.unlink()
            with patch.object(compact.shutil, 'disk_usage', return_value=SimpleNamespace(free=20 * 2**30)):
                self.assertEqual(boot.build(tasks[0])[:2], completed[0][:2])
            self.assertEqual(boot.alerts.compute.call_count, 1)
            boot.JOB = (*args, True)
            self.assertEqual(boot.build(tasks[0])[:2], completed[0][:2])
            self.assertEqual(boot.alerts.compute.call_count, 2)
            tiles[0, 0] ^= np.uint32(1)
            with self.assertRaisesRegex(ValueError, 'recomputed raw'):
                boot.build(tasks[0])
            tiles[0, 0] ^= np.uint32(1)

            denominator = np.ones((2, 2001), dtype=np.int32)
            den_path = boot.ROOT / 'roc_denominator.npy'
            np.save(den_path, denominator, allow_pickle=False)
            config = boot.ROOT / 'config.json'
            config.write_text('{}')
            accepted = dict(spec=design, blocks=marks, sizes=[4, 4], den=hashfile(den_path),
                            config=hashfile(config), run=boot.ROOT.name)
            (boot.ROOT / 'accepted.json').write_bytes(encoded(accepted))
            tables, den = boot.read(dataset)
            np.testing.assert_array_equal(den, denominator)
            for table in tables:
                np.testing.assert_array_equal(table[0], tiles)
                self.assertFalse(table[0].flags.writeable)
            tile_proof.write_bytes(tile_proof.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'signed tile'):
                boot.read(dataset)


if __name__ == '__main__':
    unittest.main(verbosity=2)
