"""CPU integration checks against the pinned data on gpu41. No live E006 test inputs."""
from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import unittest

import numpy as np
import torch

from common6 import (ALL, DS, HISTORY, R, SELECTORS, cohort, hashfile, keyset, load, p,
                     put, run_dir, digest)
from contract6 import pack_edges, unpack_edges, packet, unpack, read_row, recover, save_row, worklist
from history6 import Archive, filtered
from fleet6 import is_free
from worker6 import trace_positions, validate_replay
from features6 import tensor_hash
import industrial6
from expert_maps import area_map, descending_order


class Contract(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(ALL),64)
        self.assertEqual(len(SELECTORS),54)
        self.assertEqual(filtered('dev')['ST@4'],('ST',4.))
        self.assertNotIn('ST@2',filtered('dev'))
        self.assertNotIn('DY@1',filtered('dev'))
        keys=set()
        replay=0
        for phase in ('smoke','dev','cal','test'):
            for ds in (DS if phase in ('cal','test') else ['KSDD2']):
                for samples in worklist(ds,phase,'quality').values():
                    for s in samples:
                        self.assertNotIn(s['id'],keys)
                        keys.add(s['id'])
                if phase!='dev':
                    replay+=sum(map(len,worklist(ds,phase,'replay').values()))
        self.assertEqual(len(keys),17030)
        self.assertEqual(replay*5,640)
        self.assertEqual(len(keys)*len(ALL),1089920)
        self.assertEqual([s['gold'] for s in cohort('KSDD2','smoke')[1]],[0]*8+[1]*8)

    def test_position_reconstruction(self):
        from transformers import Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
        cfg=Qwen2_5_VLConfig.from_pretrained(Path(os.environ['DATA'])/'Qwen2.5-VL-7B-Instruct')
        arch=Archive()
        for s in cohort('KSDD2','smoke')[1]:
            row=arch.get(s)
            x=row['mapping']
            pos,_=Qwen2_5_VLForConditionalGeneration.get_rope_index(
                SimpleNamespace(config=cfg),torch.tensor([x['input_ids']]),
                image_grid_thw=torch.tensor(x['grid']))
            self.assertEqual(tensor_hash(pos),x['position_hash'])
            trace_positions(SimpleNamespace(position_ids=pos),row)
        incorrect=pos.clone()
        incorrect[2,0,0]+=1
        with self.assertRaisesRegex(ValueError,'M-RoPE'):
            trace_positions(SimpleNamespace(position_ids=incorrect),row)

    def test_replay_rejects_float_drift(self):
        a=Archive().get(cohort('KSDD2','smoke')[1][0])['arms']['ST']
        validate_replay(a,a,'ST')
        with self.assertRaisesRegex(ValueError,'mismatch'):
            validate_replay(dict(a,s=np.nextafter(a['s'],np.inf)),a,'ST')
        with self.assertRaisesRegex(ValueError,'order'):
            validate_replay(dict(a,selection_order=list(reversed(a['selection_order']))),a,'ST')

    def test_directed_edges(self):
        source=torch.arange(576*576,dtype=torch.float32).reshape(576,576)/(576*576)
        before=source.clone()
        near=unpack_edges(pack_edges(source))
        self.assertEqual(near.shape,(576,8))
        self.assertTrue(near.flags['C_CONTIGUOUS'])
        self.assertTrue(torch.equal(before,source))
        for j in range(576):
            y,x=divmod(j,24)
            indices=[ny*24+nx for ny in range(max(y-1,0),min(y+2,24))
                     for nx in range(max(x-1,0),min(x+2,24)) if (ny,nx)!=(y,x)]
            self.assertEqual(near[j][near[j]!=0].tolist(),source[j,indices].tolist())
        self.assertEqual(near[0,4],source[0,1])
        self.assertEqual(near[575,0],source[575,550])
        self.assertFalse(near[23,4])
        with self.assertRaisesRegex(ValueError,'neighborhood'):
            unpack_edges(pack_edges(torch.full_like(before,1.3)))

    def test_packets_and_recovery(self):
        for dtype in (np.float32,np.float64):
            v=np.linspace(-3,3,576,dtype=dtype)
            self.assertTrue(np.array_equal(unpack(packet(v)),v))
        with self.assertRaises(ValueError):
            packet(np.full(576,np.nan))
        with tempfile.TemporaryDirectory(dir=R/'runs') as tmp:
            d=Path(tmp)
            a=d/'attempt-001'
            a.mkdir()
            row=dict(id='sample',fingerprint='identity',foo=12.0)
            receipt=save_row(a,3,row,'identity')
            self.assertEqual(read_row(receipt),row)
            self.assertEqual(recover(d/'attempt-002',3,row,'identity'),receipt)
            with self.assertRaises(ValueError):
                recover(d/'attempt-002',3,row,'drift')
            with self.assertRaises(ValueError):
                read_row(dict(receipt,sha='corrupted'))
            Path(receipt['path']).unlink()
            self.assertIsNone(recover(d/'attempt-002',3,row,'identity'))
            self.assertTrue((d/'attempt-002/rejected-attempt-001-0003.json').exists())

    def test_gpu_guard(self):
        self.assertTrue(is_free(dict(used=2,free=24574,pids=[])))
        self.assertFalse(is_free(dict(used=2,free=24574,pids=[1234])))
        self.assertFalse(is_free(dict(used=1400,free=23176,pids=[])))

    def test_expert_alignment(self):
        for s in cohort('KSDD2','smoke')[1]:
            x,y,item=industrial6.lookup(s,'smoke')
            self.assertEqual(len(x),3)
            self.assertEqual(len(item['scores']),2)
            self.assertEqual(set(x),set(y))
            for k in x:
                self.assertEqual(x[k].tolist(),sorted(range(576),key=lambda i:-y[k][i])[:192])

    def test_expert_separate_k1(self):
        s=run_dir('expert-smoke')
        meta=load(s/'accepted.json')
        root=s/meta['attempt']/'out/upstream-regression'
        report=load(root/'verification.json')
        for i,row in enumerate(report['checks']):
            with np.load(root/f'pc-upstream-{i:04d}.npz',allow_pickle=False) as z:
                solo=z['patchcore_1nn']
                joint=z['patchcore_5nn'][:,:,0]
                x=descending_order(area_map(solo))
                y=descending_order(area_map(joint))
                print('separate k1 vs joint k5 first column',i,'order_equal',np.array_equal(x,y),
                      'retained_overlap',len(set(x)&set(y)),'max_abs',float(abs(solo-joint).max()))
                self.assertLessEqual(float(abs(solo-joint).max()),1e-5)
                np.testing.assert_array_equal(x,y)
                self.assertEqual(float(joint.max()),row['scores_adapter']['PatchCore224'])


if __name__=='__main__':
    unittest.main()
