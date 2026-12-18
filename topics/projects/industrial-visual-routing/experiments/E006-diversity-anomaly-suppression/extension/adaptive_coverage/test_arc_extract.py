"""Exercise P32 parameter binding, source coverage, and authenticated readback."""

import json
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import arc_extract as ex


def manifest_grid():
    return {
        name: dict(states=1, source=dict(receipt=name + '-source', risk_scores=risk,
                                        concentration=[code, threshold]))
        for name, (risk, code, _, threshold) in zip(ex.NAMES, ex.t.SETTINGS, strict=True)
    }


class TestAdaptiveExtraction(unittest.TestCase):
    def test_archive_contract_and_isolated_worker(self):
        self.assertEqual(ex.FIELDS, ex.replay.FIELDS)
        self.assertEqual(ex.PIECE_FIELDS, ex.replay.PIECE_FIELDS)
        self.assertEqual(ex.NATIVE_HASHES, ex.replay.NATIVE_HASHES)
        self.assertEqual((len(ex.NAMES), len(ex.ACTIONS), len(ex.PANEL)), (912, 800, 21))
        self.assertEqual(ex.NAMES[0], 'AC0001')
        self.assertEqual(ex.NAMES[-1], 'AC0912')
        self.assertEqual(ex.CHUNKS[-1], (768, 800))
        self.assertEqual(ex.KEYS, {str(i) for i in range(0, 800, 64)})
        self.assertIs(ex.build.__globals__['ACTIONS'], ex.ACTIONS)
        self.assertIs(ex.build.__globals__['CHUNKS'], ex.CHUNKS)
        self.assertIs(ex.build.__globals__['read_piece'], ex.replay.read_piece)
        self.assertEqual(len(ex.replay.build.__globals__['ACTIONS']), 540)
        self.assertEqual(ex.replay.NAMES[0], 'RG0001')
        self.assertIsNot(ex.worker.__globals__, ex.replay.worker.__globals__)
        self.assertIs(ForkingPickler.loads(ForkingPickler.dumps(ex.worker)), ex.worker)

    def test_axis_binds_p32_direction_count_and_endpoint(self):
        scores = {'cal': np.array([-2., 0.5, 0.5]), 'test': np.array([0.5, 4.])}
        joint = np.array([-2., 0.5, 4., np.inf])
        thresholds = np.array(ex.t.LEVELS)
        axis = dict(joint=joint, thresholds=thresholds, fixed=np.searchsorted(joint, thresholds),
                    **dict.fromkeys(ex.DS, joint))
        lengths = {}
        for phase, dataset in ex.t.SPLITS:
            key = f'{phase}-{dataset}'
            axis[key] = scores[phase]
            lengths[key] = len(axis[key])
            axis[key + '-concentrated'] = np.ones(lengths[key], bool)
        masks = [axis[key] for key in ex.MASK_FIELDS]
        spec = dict(rule='endpoint', threshold=0., concentrated=sum(lengths.values()),
                    bits=ex.t.digest([ex.t.sha(mask.tobytes()) for mask in masks]),
                    shared=4, states=4 * 800, **dict.fromkeys(ex.DS, 4))
        native = ex.verify_axes(axis, spec, lengths)
        np.testing.assert_array_equal(native[ex.V], [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, 'joint axis'):
            ex.verify_axes(axis, dict(spec, states=4 * 540), lengths)
        with self.assertRaisesRegex(ValueError, 'constant concentration endpoint'):
            ex.verify_axes(axis, dict(spec, threshold=2.), lengths)
        masks[0][0] = False
        with self.assertRaisesRegex(ValueError, 'concentration bit hash'):
            ex.verify_axes(axis, spec, lengths)

    def test_factorization_detects_score_and_cut_drift(self):
        grid = manifest_grid()
        ex.verify_factorization(grid)
        grid['AC0002']['source']['concentration'] = 'wrong cut'
        with self.assertRaisesRegex(ValueError, 'factorization AC0002'):
            ex.verify_factorization(grid)
        grid = manifest_grid()
        grid['AC0005']['source']['risk_scores'] = 'wrong risk'
        with self.assertRaisesRegex(ValueError, 'factorization AC0005'):
            ex.verify_factorization(grid)

    def test_numeric_cut_factorization_across_threshold_provenance(self):
        settings = (('MS0296', 'CP31', 'prior', 0.5), ('MS0296', 'CP31', 'pooled', 0.5))
        with patch.object(ex, 'NAMES', ('AC0001', 'AC0002')), patch.object(ex.t, 'SETTINGS', settings):
            grid = manifest_grid()
            ex.verify_factorization(grid)
            grid['AC0002']['source']['concentration'] = 'wrong cut'
            with self.assertRaisesRegex(ValueError, 'factorization AC0002'):
                ex.verify_factorization(grid)

    def test_check_requires_full_receipt_and_signed_signal_coverage(self):
        design = {'fixture': True}
        grid = manifest_grid()
        stats = {'spare_iso_omit': len(grid)}
        accepted = dict(stats=stats, signals={name: row['source']['receipt'] for name, row in grid.items()})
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
                grid['AC0002']['source']['receipt'] = 'wrong receipt'
                path.write_text(json.dumps(receipt), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'extraction directory receipt'):
                    ex.check()

    def test_read_filters_fields_and_checks_bytes(self):
        with TemporaryDirectory(dir='/tmp') as folder:
            root = Path(folder)
            name = 'AC0001'
            design = {'fixture': True}
            arrays = {key: np.array([1]) for key in ex.FIELDS}
            path = root / (name + '.npz')
            np.savez_compressed(path, **arrays)
            row = dict(source={}, sha256=ex.hashfile(path), bytes=path.stat().st_size, states=1, segments=1)
            manifest = path.with_suffix('.json')
            manifest.write_text(json.dumps(dict(**row, name=name, design=ex.t.digest(design))), encoding='utf-8')
            receipt = dict(design=design, grid={name: dict(**row, receipt=ex.hashfile(manifest))})
            fields = ('line', 'state', 'first', 'last', ex.V + '_minimum', ex.M + '_minimum')
            with patch.object(ex, 'DEST', root):
                self.assertEqual(tuple(ex.read(name, receipt, fields)), fields)
                self.assertEqual(tuple(ex.read(name, receipt, 'fixed')), ('fixed',))
                self.assertEqual(tuple(ex.read(name, receipt)), ex.FIELDS)
                with path.open('ab') as output:
                    output.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'archive hash'):
                    ex.read(name, receipt, 'fixed')
                manifest.write_text('{}', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'receipt hash'):
                    ex.read(name, receipt)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
