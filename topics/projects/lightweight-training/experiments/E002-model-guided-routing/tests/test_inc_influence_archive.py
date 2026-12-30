import tempfile
from pathlib import Path
import unittest

import torch

from e002 import inc_influence as w
from e002.runlog import tensor_digest


class NativeTap(unittest.TestCase):
    def test_archive(self):
        z = torch.arange(576*4*1280).reshape(4,576,1280).transpose(0,1).bfloat16()
        h = tensor_digest(z)
        t = dict(taps=dict(h16=h))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            path = p/(h+".bf16")
            for _ in range(2):
                w.keep_h16(p,dict(h16=z),t)
                self.assertEqual(w.digest(path),h)
                raw = torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.bfloat16)
                self.assertTrue(torch.equal(raw.reshape(z.shape),z))
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"collision"):
                w.keep_h16(p,dict(h16=z),t)
            with self.assertRaisesRegex(ValueError,"bytes"):
                w.keep_h16(p,dict(h16=z.neg()),t)
