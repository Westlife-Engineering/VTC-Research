"""U20 synthetic CPU checks. No experiment payloads, model or GPU needed."""

import os
import unittest

import numpy as np
import torch

import two_cell_host as host


WIDTH = 1280
EPS = 1.e-8


def reference(query, raw):
    """FP64 cosine oracle over the exact BF16 input values."""
    def normalized(rows):
        x = rows.double().numpy()
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)

    q = normalized(query)
    maxima = np.full(len(q), -np.inf)
    for part in raw.split(251):
        scores = q @ normalized(part).T
        maxima = np.maximum(maxima, scores.max(axis=1))
    return maxima


def random_rows(n, generator):
    return torch.randn((n, WIDTH), generator=generator).bfloat16()


class TwoCellTest(unittest.TestCase):
    def check(self, query, raw):
        values = host.maxima(query, raw)
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual(values.shape, (len(query),))
        target = reference(query, raw)
        np.testing.assert_allclose(values, target, atol=2.e-6, rtol=0)
        np.testing.assert_array_equal(values, host.maxima(query, raw))
        return values

    def test_random_tails_and_query_overlap(self):
        generator = torch.Generator().manual_seed(42)
        for n in (1, 3, 8, 13, 31, 256, 1029, 4 * 2304 + 3):
            q = random_rows(8, generator)
            bank = random_rows(n, generator)
            bank.mul_(torch.linspace(.1, 2., n).bfloat16()[:, None])
            expected = self.check(q, bank)
            np.testing.assert_array_equal(expected[:2], self.check(q[:2], bank))
            np.testing.assert_array_equal(expected, host.maxima(q, bank.flip(0)))
            np.testing.assert_array_equal(expected[::-1], host.maxima(q.flip(0), bank))

    def test_real_layer_size_different_winners(self):
        n = 24 * 2304
        raw = torch.zeros(n, WIDTH, dtype=torch.bfloat16)
        q = torch.zeros(8, WIDTH, dtype=torch.bfloat16)
        for i, j in enumerate((0, 1, n//4-1, n//4, n//2+3, n*3//4, n-2, n-1)):
            q[i, i] = 1.
            raw[j, i] = 3.
            raw[j, 100+i] = i
        expected = 3. / np.sqrt(9. + np.arange(8) ** 2)
        result = self.check(q, raw)
        np.testing.assert_allclose(result, expected, atol=1.e-7, rtol=0)
        np.testing.assert_array_equal(result[[0, 7]], host.maxima(q[[0, 7]], raw))

    def test_negative_scores_and_zeros(self):
        q = torch.zeros(2, WIDTH, dtype=torch.bfloat16)
        q[0, 0], q[1, 1] = 1., 1.
        raw = torch.zeros(13, WIDTH, dtype=torch.bfloat16)
        raw[:, :2] = -1.
        raw[0, 1], raw[-1, 0] = -3., -4.
        scores = self.check(q, raw)
        np.testing.assert_allclose(scores, [-1./np.sqrt(10.), -1./np.sqrt(17.)], atol=1.e-7)
        self.assertTrue((scores < 0).all())
        raw[6].zero_()
        np.testing.assert_array_equal(self.check(q, raw), np.zeros(2))
        np.testing.assert_array_equal(self.check(q.zero_(), raw.zero_()), np.zeros(2))
        q[:, 0], raw[:, 0] = 1.e-10, 1.e-9
        scores = self.check(q, raw)
        self.assertTrue(((scores > 0) & (scores < .01)).all())

    def test_no_clamping_and_unaligned_views(self):
        generator = torch.Generator().manual_seed(73)
        def shifted(n):
            return torch.randn(1 + n * WIDTH, generator=generator).bfloat16()[1:].view(n, WIDTH)
        above_one = False
        for _ in range(6):
            q, raw = shifted(8), shifted(21)
            raw[-8:].copy_(q)
            before = [t.clone() for t in (q, raw)]
            result = self.check(q, raw)
            above_one |= bool((result > 1.).any())
            self.assertTrue(torch.equal(q, before[0]) and torch.equal(raw, before[1]))
        self.assertTrue(above_one)

    def test_affinity_and_process_settings(self):
        affinity = os.sched_getaffinity(0)
        omp, torch_threads = os.environ.get("OMP_NUM_THREADS"), torch.get_num_threads()
        self.assertEqual(host.native()._name, str(host.SO))
        self.assertEqual(host.thread_count(), min(8, len(affinity)))
        x = torch.ones(8, WIDTH, dtype=torch.bfloat16)
        self.check(x, x)
        self.assertEqual(os.sched_getaffinity(0), affinity)
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), omp)
        self.assertEqual(torch.get_num_threads(), torch_threads)

    def test_invalid(self):
        q = torch.ones(8, WIDTH, dtype=torch.bfloat16)
        raw = torch.ones(17, WIDTH, dtype=torch.bfloat16)
        for x in (None, np.zeros((2, WIDTH)), q.float(), q.half(), q.long()):
            with self.assertRaises(TypeError):
                host.maxima(x, raw)
            with self.assertRaises(TypeError):
                host.maxima(q, x)
        for x in (q[0], q[:0], q[:, :-1].contiguous(), q[::2], q[:, None],
                  torch.empty(8, WIDTH, dtype=torch.bfloat16, device="meta")):
            with self.assertRaises(ValueError):
                host.maxima(x, raw)
            with self.assertRaises(ValueError):
                host.maxima(q, x)
        for n in (1, 3, 4, 7):
            with self.assertRaises(ValueError):
                host.maxima(q[:n], raw)
        for value in (np.nan, np.inf, -np.inf, 1.e30):
            bad = raw.clone()
            bad[-1, -1] = value
            for count in (2, 8):
                with self.assertRaises(ValueError):
                    host.maxima(q[:count], bad)
                with self.assertRaises(ValueError):
                    host.maxima(bad[-count:], raw)


if __name__ == "__main__":
    unittest.main()
