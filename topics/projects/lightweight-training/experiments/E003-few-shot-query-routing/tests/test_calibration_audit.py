import unittest
import torch
import calibration_audit as audit
import engine
import routing


class CalibrationIntegrationTest(unittest.TestCase):
    def test_evaluation_matches_scoring_and_replays(self):
        rng=torch.Generator().manual_seed(39)
        feat=dict(z=torch.randn(256,3,generator=rng),h16=torch.randn(256,4,8,generator=rng))
        q=routing.prepare(feat['h16'],relations=False)
        ids=['cam0a','cam0b']
        refs=[routing.prepare(torch.randn(256,4,8,generator=rng),relations=False) for _ in ids]
        values,chosen=[],[]
        for mode in audit.MODES.values():
            raw,out=engine.routed(feat,refs,ids,mode,16)
            self.assertTrue(torch.equal(engine.match(q,refs,ids,mode,k=16),out))
            self.assertTrue(torch.equal(feat['z'][raw['idx']],raw['z']))
            if mode=='r5':
                penalty=raw['normal_penalty']
            values.append(out)
            chosen.append(raw['idx'].tolist())
        audit.verify_scores(values[0],penalty,*values[1:],ids,chosen)
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            audit.verify_scores(values[0],penalty+1,*values[1:],ids,chosen)
