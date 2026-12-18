"""Verify P31 replay interval, bitmap, native count and archive invariants."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import rg_extract as ex


class TestReplay(unittest.TestCase):
    def test_segments_allow_compound_policy_at_outer_state(self):
        size = 4
        segments = np.array([[0, 0, 0, 3], [0, ex.RAW, 0, 2], [0, ex.FULL, 0, 1],
                             [0, ex.FULL, 3, 3], [1, ex.RAW, 2, 2]], dtype=np.uint16)
        axis = {'joint': np.array([-2., 1., 4., np.inf]), 'fixed': np.array([0, 1, 2, 3])}
        counts = np.zeros((2, len(ex.PANEL)), np.uint16)
        counts[0, [0, ex.RAW, ex.FULL]] = [4, 3, 3]
        counts[1, ex.RAW] = 1
        runs = (counts > 0).astype(np.uint16)
        runs[0, ex.FULL] = 2
        totals = dict(zip(ex.PANEL, counts.sum(0), strict=True), states=8)
        raw, full = 1 << ex.RAW, 1 << ex.FULL
        bitmap = np.array([[1 | raw | full, 1 | raw | full, 1 | raw, 1 | full],
                           [0, 0, raw, 0]], dtype=np.uint32)
        ex.verify_segments(segments, counts, runs, bitmap, axis, 2, totals)
        np.testing.assert_array_equal(ex.interval_points(segments, size, ex.FULL), [0, 1, 3])
        points = np.arange(2 * size)
        np.testing.assert_array_equal(ex.contains(segments, size, ex.FULL, points),
                                      [True, True, False, True, False, False, False, False])
        with self.assertRaisesRegex(ValueError, 'fixed bitmap'):
            ex.verify_segments(segments, counts, runs, bitmap ^ 1, axis, 2, totals)
        split = np.array([[0, 0, 0, 1], [0, 0, 2, 3], *segments[1:]], dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, 'maximality'):
            ex.verify_segments(split, counts, runs, bitmap, axis, 2, totals)

    def test_native_encoding_restarts_each_line_and_matches_fingerprint(self):
        steps = np.array([0, 2, 4, 7], dtype=np.int32)
        values = np.array([[0], [1], [1], [2]], dtype=np.int16)
        length = ex.verify_encoding(steps, values, 2, 4, np.int16, 1)
        np.testing.assert_array_equal(length, [2, 2, 3, 1])
        dense = np.repeat(values, length, axis=0).reshape(2, 4, 1)
        target = np.array([[[0], [0], [1], [1]], [[1], [1], [1], [2]]], np.int16)
        saved = {'dense': ex.fingerprint(target)}
        ex.verify_fingerprint(saved, 'dense', dense)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            ex.verify_fingerprint(saved, 'dense', dense + 1)
        with self.assertRaisesRegex(ValueError, 'run encoding'):
            ex.verify_encoding(steps + [0, 0, 1, 0], values, 2, 4, np.int16, 1)
        values[1] = values[0]
        with self.assertRaisesRegex(ValueError, 'maximality'):
            ex.verify_encoding(steps, values, 2, 4, np.int16, 1)

    def test_joint_axis_keeps_ties_and_repeated_fixed_states(self):
        scores = {'cal': np.array([-2., 0.5, 0.5]), 'test': np.array([0.5, 4.])}
        axis = {}
        lengths = {}
        for phase, d in ex.t.SPLITS:
            key = f'{phase}-{d}'
            axis[key] = scores[phase]
            axis[key + '-concentrated'] = np.ones(len(axis[key]), bool)
            lengths[key] = len(axis[key])
            axis[d] = np.array([-2., 0.5, 4., np.inf])
        axis['joint'] = axis[ex.DS[0]]
        axis['thresholds'] = np.asarray(ex.t.LEVELS)
        axis['fixed'] = np.searchsorted(axis['joint'], axis['thresholds'])
        masks = [axis[key] for key in ex.MASK_FIELDS]
        spec = dict(rule='absolute', threshold=0.5, concentrated=sum(int(a.sum()) for a in masks),
                    bits=ex.t.digest([ex.t.sha(a.tobytes()) for a in masks]), shared=4,
                    states=4 * len(ex.ACTIONS), **dict.fromkeys(ex.DS, 4))
        native = ex.verify_axes(axis, spec, lengths)
        np.testing.assert_array_equal(native[ex.DS[0]], [0, 1, 2, 3])
        np.testing.assert_array_equal(axis['fixed'], [1, 1, *([2] * 9)])
        axis[ex.MASK_FIELDS[0]][0] = False
        with self.assertRaisesRegex(ValueError, 'concentration bit hash'):
            ex.verify_axes(axis, spec, lengths)

    def test_native_joint_projection_matches_dense_reference(self):
        axis = {
            'joint': np.array([-2., 0., 1., 4., np.inf]),
            ex.V: np.array([-2., 1., np.inf]),
            ex.M: np.array([0., 4., np.inf]),
            ex.K: np.array([1., 4., np.inf]),
        }
        shapes = {ex.V: 5, ex.M: 5, ex.K: 2}
        pattern = {ex.V: [[1, 0, 1], [0, 1, 1]], ex.M: [[1, 1, 0], [0, 1, 1]],
                   ex.K: [[1, 0, 1], [1, 1, 1]]}
        dense = {d: np.repeat(np.asarray(pattern[d], np.uint32)[..., None], shapes[d], axis=2)
                 * ex.t.ev.FULL for d in ex.DS}
        native = {d: ex.t.p.compressed_runs(dense[d]) for d in ex.DS}
        indexes = {d: np.searchsorted(axis[d], axis['joint']) for d in ex.DS}
        packed = {d: ex.t.p.pack(dense[d], d) for d in ex.DS}
        modes = ex.t.p.joined(packed, indexes).transpose(1, 2, 0)
        raw = dense[ex.K][:, indexes[ex.K], 0].copy()
        for d in (ex.V, ex.M):
            raw &= dense[d][:, indexes[d], 0] & dense[d][:, indexes[d], 3]
        first, values = ex.t.p.compressed_runs(np.concatenate((modes, raw[..., None]), axis=2))
        archive = dict(joint_first=first, joint_values=values)
        ex.verify_joint_projection(archive, axis, native)
        values[0, 2] ^= 1
        with self.assertRaisesRegex(ValueError, 'joint projection'):
            ex.verify_joint_projection(archive, axis, native)

    def test_check_binds_the_full_manifest(self):
        design = {'fixture': True}
        source_paths = {name: name + '-source' for name in ex.NAMES}
        grid = {
            name: dict(states=1, source=dict(receipt=source_paths[name], risk_scores=risk,
                                             concentration=[code, rule, threshold]))
            for name, (risk, code, rule, threshold) in zip(ex.NAMES, ex.t.SETTINGS, strict=True)
        }
        stats = {'spare_iso_omit': len(grid)}
        accepted = dict(stats=stats, signals=source_paths)
        receipt = dict(design=design, stats=stats, source='parent-hash', grid=grid)
        with TemporaryDirectory(dir='/tmp') as folder:
            root = Path(folder)
            path = root / 'accepted.json'
            with patch.object(ex, 'DEST', root), patch.object(
                ex, 'authenticate', return_value=(None, design, accepted, 'parent-hash', None)
            ) as authenticate:
                path.write_text(json.dumps(receipt), encoding='utf-8')
                self.assertEqual(ex.check(), (root, receipt))
                authenticate.assert_called_once_with(True)
                grid['RG0002']['source']['risk_scores'] = 'wrong'
                path.write_text(json.dumps(receipt), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'factorization'):
                    ex.check()

    def test_read_binds_receipt_and_file(self):
        with TemporaryDirectory(dir='/tmp') as folder:
            root = Path(folder)
            name = 'RG0001'
            design = {'fixture': True}
            arrays = {key: np.array([1]) for key in ex.FIELDS}
            design_hash = ex.t.digest(design)
            path = root / (name + '.npz')
            np.savez_compressed(path, **arrays)
            row = dict(source={}, sha256=ex.hashfile(path), bytes=path.stat().st_size, states=1, segments=1)
            header = path.with_suffix('.json')
            header.write_text(json.dumps(dict(**row, name=name, design=design_hash)), encoding='utf-8')
            receipt = dict(design=design, grid={name: dict(**row, receipt=ex.hashfile(header))})
            with patch.object(ex, 'DEST', root):
                self.assertEqual(tuple(ex.read(name, receipt, ('state', 'first', 'last'))),
                                 ('state', 'first', 'last'))
                self.assertEqual(tuple(ex.read(name, receipt)), ex.FIELDS)
                with path.open('ab') as output:
                    output.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'archive hash'):
                    ex.read(name, receipt)
                header = path.with_suffix('.json')
                header.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'receipt hash'):
                    ex.read(name, receipt)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
