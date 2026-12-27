import unittest
from timing_abort import fail_on_flag,HealthError


class Early(unittest.TestCase):
    def test_exhaustive_mask(self):
        for r in range(2048):
            sample=dict(uuid="GPU-dummy",index=2,pid=11,seq=16,temperature=58,reasons=r)
            if r&232:
                with self.assertRaises(HealthError) as error:
                    fail_on_flag(sample)
                v=error.exception.summary
                self.assertEqual(v["status"],"rejected")
                self.assertEqual(v["first_flag"],16)
                self.assertEqual(v["reasons"],r)
                self.assertEqual(v["uuid"],sample["uuid"])
            else:
                self.assertIsNone(fail_on_flag(sample))


if __name__=="__main__":
    unittest.main()
