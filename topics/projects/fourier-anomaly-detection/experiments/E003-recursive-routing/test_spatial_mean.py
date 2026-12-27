"""R24 synthetic CPU tests for the spatial nearest and mean controls."""
import unittest

import torch

from spatial_mean import MODES, Reference, direct


def bf(values):
    return torch.tensor(values, device="cpu", dtype=torch.bfloat16)


def synthetic():
    g = torch.Generator(device="cpu").manual_seed(42)
    return torch.randint(-20, 21, (6, 24, 11), generator=g, device="cpu").bfloat16()


class SpatialTest(unittest.TestCase):
    def expect(self, raw, q, expected, omit=None):
        y = torch.tensor(expected, dtype=torch.float32, device="cpu")
        for result in (Reference(raw).maps(q, omit), direct(q, raw, omit)):
            self.assertEqual(result.dtype, torch.float32)
            self.assertEqual(result.device, q.device)
            self.assertEqual(result.shape, (4, len(q)//4))
            torch.testing.assert_close(result, y, rtol=0, atol=1e-6)

    def test_by_hand(self):
        self.assertEqual(MODES, ("aligned_nn","shift_nn","aligned_mean","shift_mean"))
        x, y, neg = [2,0], [0,4], [-9,0]
        raw = bf([[x]*4+[y]*4, [x]*3+[neg]+[x]*4])
        q = bf([x]*4+[y]*4)
        # Cell zero's last angle disagrees. Reduce across references per
        # angle and only then take the most distant of the four angles.
        self.expect(raw, q, [[0,0], [0,1], [1,.5], [.5,1]])
        self.expect(raw, q, [[2,1], [0,1]]*2, omit=0)
        self.expect(raw, q, [[0,0], [1,1]]*2, omit=1)

    def test_half_turn_preserves_corner(self):
        q = torch.eye(4, device="cpu").repeat(4,1).bfloat16()
        q[2*4+3].neg_()
        grid = [[0,0,0,0], [2,0,2,0]]
        self.expect(q.unsqueeze(0), q, grid*2)
        self.expect(q.unsqueeze(0), q.roll(8,0), grid[::-1]*2)

    def test_no_mean_renormalization(self):
        raw = bf([[[1,0]]*8, [[8,0]]*8, [[-5,0]]*8])
        # The mean unit vector has length 1/3. Re-normalizing it would
        # turn the mean distance into zero, just like the nearest one.
        self.expect(raw, raw[0], [[0,0]]*2+[[2/3,2/3]]*2)
        self.expect(raw, torch.zeros_like(raw[0]), [[1,1]]*4)
        self.expect(torch.zeros_like(raw), raw[0], [[1,1]]*4)

    def test_patchwise_nearest(self):
        plus, minus = [1], [-1]
        raw = bf([[plus,minus]*4, [minus,plus]*4])
        # Neither individual reference matches the four corners at once.
        self.expect(raw, bf([plus]*8), [[0,0]]*2+[[1,1]]*2)

    def test_excluding_whole_image(self):
        data = synthetic()
        raw = data[:5].clone()
        ref = Reference(raw)
        for i in range(len(raw)):
            q = raw[i].clone()
            kept = torch.cat((raw[:i], raw[i+1:]))
            changed = raw.clone()
            changed[i] = data[-1]
            y = ref.maps(q, i)
            self.assertTrue(torch.equal(y, Reference(changed).maps(q, i)))
            self.assertTrue(torch.equal(direct(q, raw, i), direct(q, changed, i)))
            torch.testing.assert_close(y, direct(q, kept), rtol=0, atol=1e-6)
            torch.testing.assert_close(y, Reference(kept).maps(q), rtol=0, atol=1e-6)
        self.assertTrue(torch.equal(raw, data[:5]))

    def test_direct_agreement_and_autocast(self):
        data = synthetic()
        ref, q = Reference(data[:-1]), data[-1]
        for omit in (None, 0, 2, 4):
            expected = direct(q, data[:-1], omit)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                observed = ref.maps(q, omit)
            self.assertTrue(torch.all((observed >= 0) & (observed <= 2)))
            torch.testing.assert_close(observed, expected, rtol=0, atol=1e-6)

    def test_validation(self):
        raw = synthetic()
        bad = raw.clone()
        bad[0,0,0] = torch.inf
        for x in (raw.float(), raw[0], raw[:0], raw[:,:0], raw[:,:12], raw[:,:7],
                  raw[:,:,:0], bad):
            with self.assertRaises(ValueError):
                Reference(x)
        ref = Reference(raw)
        for q in (raw[0].float(), raw[0,:8], raw[0,:,:2], raw, bad[0]):
            with self.assertRaises(ValueError):
                ref.maps(q)
        for x, omit in ((raw[:1],0), (raw,-1), (raw,len(raw)), (raw,True), (raw,1.0)):
            with self.assertRaises(ValueError):
                Reference(x).maps(raw[0], omit)
            with self.assertRaises(ValueError):
                direct(raw[0], x, omit)


if __name__ == "__main__":
    unittest.main()
