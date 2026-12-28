"""CPU-only negative and boundary tests for the frozen question generator."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

from lt.data import load_rows, read_member
from lt.data_build import NONE, labels, questions


class DataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def mask(self, left, right):
        buf = BytesIO()
        im = Image.new('L', (1024, 1024))
        for offset, length in ((0, left), (512, right)):
            for i in range(length):
                im.putpixel((offset+i, 0), 1)
        im.save(buf, 'PNG')
        path = self.root / f'{left}-{right}.zip'
        with ZipFile(path, 'w') as z:
            z.writestr('m.png', buf.getvalue())
        return dict(visibility='visible', visibility_evidence='positive', object_defect_code='HS',
                    official_view_code='HS', defect_type='scratch', mask_member='m.png',
                    mask_sha256=sha256(buf.getvalue()).hexdigest(), archive_path=str(path),
                    mask_pixels=left+right, object_id='X', view_id='X/C1')

    def test_quadrant_boundary_nonzero_gray(self):
        self.assertEqual(labels(self.mask(6, 4), {})[:2], ('HS', 'upper-left'))
        self.assertIsNone(labels(self.mask(5, 5), {}))
        with self.assertRaises(ValueError):
            labels(self.mask(0, 0), {})
        with self.assertRaises(ValueError):
            labels(self.mask(3, 1) | dict(object_defect_code='AK'), {})

    def test_negative_requires_same_object(self):
        r = dict(visibility='invisible', visibility_evidence='OK view', object_defect_code='HS',
                 official_view_code='OK', mask_member=None, mask_sha256=None, object_id='X')
        pos = self.mask(1, 1)
        self.assertEqual(labels(r, {'C1': pos}), (NONE, NONE, [], 'X/C1'))
        with self.assertRaises(ValueError):
            labels(r, {'C1': pos | dict(object_id='Y')})
        with self.assertRaises(ValueError):
            labels(r | dict(visibility='normal'), {})

    def test_reader_checks(self):
        with self.assertRaises(ValueError):
            read_member(f"zip://{self.mask(1, 0)['archive_path']}!m.png#bad")
        path = self.root / 'manifest.jsonl'
        path.write_text('{"group_id":"x"}\n' * 2)
        with self.assertRaises(ValueError):
            load_rows(path)

    def test_menu_balance_and_binding(self):
        counts = Counter()
        for i in range(45):
            pos = dict(role='design', questions={}, view_id=f'p{i}', code='AK', loc='upper-left')
            neg = dict(role='design', questions={}, view_id=f'n{i}', code=NONE, loc=NONE)
            questions(pos, neg, counts)
            p, n = [r['questions']['binding'] for r in (pos, neg)]
            self.assertEqual(p['prompt'], n['prompt'])
            self.assertNotEqual(p['target'], n['target'])
            self.assertEqual(len(p['letters']), 5)
        for kind, size in [('vis', 2), ('loc', 5), ('type', 9), ('binding', 5)]:
            self.assertEqual({counts[kind, i] for i in range(size)}, {90 // size})


if __name__ == '__main__':
    unittest.main()
