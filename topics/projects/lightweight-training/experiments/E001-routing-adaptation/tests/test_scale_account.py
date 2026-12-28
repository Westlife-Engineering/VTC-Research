from unittest import TestCase
from unittest.mock import patch

from lt import scale_account as a


class TrainingExposure(TestCase):
    def setUp(self):
        def counts(t):
            return {**dict.fromkeys(a.FIELDS, 0), "objects":3072, "images":3072, "qids":9216,
                    "events":t*8, "questions":t*24, "semantic":9216, "query_tokens":t*24*64,
                    "ref_tokens":t*24*16, "input_trace":str(t)}
        self.summary = dict(label="sample", arch="m512", lr=1e-4, schedule="constant", trainable=10,
                            steps=288, full_steps=672, full_nonzero_lr=672, step_s=576,
                            full_step_s=1500, measured_changes=288, gpu_s=610)
        self.evidence = dict(segments=[dict(gpu_s=610)], full_exposure=counts(672),
                             prefixes={str(t):counts(t) for t in (384,480,576,672)})
        self.steps = [dict(step=t, seconds=2, lr=1e-4, grad=10., update_norm=.5) for t in range(385,673)]

    def export(self):
        with patch.object(a, "read_steps", return_value=self.steps):
            return list(a.group("sample", dict(summary=self.summary, evidence=self.evidence), 576))

    def test_shared_cost(self):
        rows = self.export()
        self.assertEqual([r["suffix_gpu_s"] for r in rows], [None, None, None, 610])
        self.assertEqual([r["selected"] for r in rows], [0, 0, 1, 0])
        self.assertEqual(rows[2]["full_step_s"], 1500-96*2)
        self.assertEqual(rows[0]["suffix_step_s"], 0)
        self.assertEqual(rows[1]["suffix_update_length"], 48)

    def test_missing_update(self):
        self.steps[10]["step"] -= 1
        with self.assertRaisesRegex(ValueError, "step sequence"):
            self.export()

    def test_zero_lr(self):
        self.steps[12]["lr"] = 0
        with self.assertRaisesRegex(ValueError, "invalid update"):
            self.export()

    def test_mixed_prefix(self):
        self.evidence["prefixes"]["480"]["events"] -= 1
        with self.assertRaisesRegex(ValueError, "unexpected exposure"):
            self.export()

    def test_inconsistent_end(self):
        self.evidence["full_exposure"]["objects"] += 1
        with self.assertRaisesRegex(ValueError, "final exposure"):
            self.export()

