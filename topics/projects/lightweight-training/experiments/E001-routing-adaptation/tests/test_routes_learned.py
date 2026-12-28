"""Supervised heads: input isolation, geometry, checkpoint and identity tests."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from lt.routes import Routes
from lt.routes_learned import (_channels, _candidates, _inputs, _metric_predict, _weights,
                              descriptors, learned_evidence, load_scorer)


def image():
    return dict(hw=(16, 16), z=torch.randn(256, 48), h16=torch.randn(256, 4, 32))


class LearnedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.q, self.r = image(), image()

    def test_descriptors(self):
        run = Routes(self.q, [self.r])
        x = descriptors(run)
        self.assertEqual(x.shape, (256, 27))
        self.assertEqual(x[:, 0].tolist(), run.wide)
        self.assertEqual(x[:, 4].tolist(), run.deviation)
        # In the query-only control, reference substitutions must be irrelevant.
        y = descriptors(Routes(self.q, [image()]))
        self.assertTrue(torch.equal(_inputs(x, "query"), _inputs(y, "query")))
        # Corner has three neighbors, with no zero padding.
        torch.testing.assert_close(x[0, 15], x[0, 0] - x[[1, 16, 17], 0].mean())
        with self.assertRaises(ValueError):
            descriptors(Routes(self.q, [self.r, self.r]))

    def test_candidates(self):
        # One group per quadrant. Stable lexicographic order even for ties.
        data = torch.zeros(1, 256, 2)
        data[..., 1] = torch.arange(256)
        picks = _candidates(data)
        self.assertEqual(picks.shape, (1, 4, 8, 2))
        self.assertEqual(picks[0, :, 0, 1].tolist(), [0., 8., 128., 136.])
        data[0, :, 0] = torch.rand(256)
        picks = _candidates(data)
        for i, g in enumerate(picks[0]):
            corner = (i//2)*128 + (i%2)*8
            ids = [corner + y*16 + x for y in range(8) for x in range(8)]
            expected = sorted(ids, key=lambda j: -float(data[0, j, 0]))[:8]
            self.assertEqual(g[:, 1].tolist(), expected)

    def test_identity_metric(self):
        pair = Routes(self.q, [self.r])
        x = _channels(pair)
        self.assertEqual(x[:, 0].tolist(), pair.wide)
        torch.testing.assert_close(x[:, 0], x[:, 1:].sum(-1))
        p = dict(theta=torch.zeros(32), center=0., scale=1., bias=0.)
        m = dict(params=p, format="lt-weak-v1", mode="metric")
        self.assertTrue(torch.equal(_metric_predict(x, m), x[:, 0]))
        p["theta"] = torch.randn(32)
        self.assertTrue((_weights(p["theta"]) > 0).all())
        torch.testing.assert_close(_weights(p["theta"]).mean(), torch.tensor(1.))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            torch.save(m, path)
            with self.assertRaises(ValueError):
                load_scorer(path, "0"*64)
            loaded = load_scorer(path, sha256(path.read_bytes()).hexdigest())
            score, field = learned_evidence(pair, loaded)
            torch.testing.assert_close(field, x[:, 1:] @ _weights(p["theta"]))
            torch.testing.assert_close(score, field.topk(2).values.mean())
