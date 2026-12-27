import unittest

import numpy as np

from referencecodec.codec import ARMS, pooled, solo19, width, library, pack, packet_size, shared, unpack


class CodecTest(unittest.TestCase):
    def test_rest(self):
        rng = np.random.default_rng(2026)
        x, w = (rng.normal(size=(196,2048)).astype(np.float16) for _ in range(2))
        bank = pooled([x,w])
        _, _, vh = np.linalg.svd(np.vstack([x,w]).astype(np.float64),full_matrices=False)
        sv = np.linalg.svd(vh[:width(2048)] @ bank[0].T,compute_uv=False)
        np.testing.assert_allclose(sv, 1, rtol=.001)
        raw, n = pack(x, bank)
        self.assertEqual((len(raw),n), (49368,49232))
        with self.assertRaises(AssertionError):
            unpack(raw[:-1] + b"X", bank, 2048)
        code, z = solo19(x)
        self.assertEqual(len(code),85272)
        u,s,v = np.linalg.svd(x.astype(np.float64),full_matrices=False)
        approx = (u[:,:19]*s[:19]) @ v[:19]
        self.assertLess(np.linalg.norm(z-approx)/np.linalg.norm(approx),.001)

    def test_payload_only(self):
        rng = np.random.default_rng(715)
        for d in (2048, 3584):
            x, w = (rng.normal(size=(196,d)).astype(np.float16) for _ in range(2))
            own, wrong = library(x), library(w)
            err = {}
            for arm in ARMS[1:]:
                ref = shared(arm, own, wrong)
                raw, n = pack(x, ref)
                self.assertEqual(len(raw), packet_size(d))
                self.assertGreaterEqual(n, packet_size(d)-391)
                z = unpack(raw, ref, d)
                err[arm] = np.linalg.norm(x.astype(np.float64)-z)
                with self.assertRaises(AssertionError):
                    unpack(raw[1:], ref, d)
            self.assertLess(err["basis"], err["solo"])
            self.assertLess(err["add"], err["wrong_add"])


if __name__ == "__main__":
    from common import save
    t = unittest.main(exit=False)
    assert t.result.wasSuccessful()
    save("summary.json", dict(tests=t.result.testsRun))
