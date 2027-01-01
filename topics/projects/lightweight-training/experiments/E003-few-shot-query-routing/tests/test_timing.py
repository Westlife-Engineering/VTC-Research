from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import timing


class TimingTest(unittest.TestCase):
    def test_2_and_4_shot_score_paths_are_identical(self):
        import design
        import matrix
        import routing_extra
        rng=torch.Generator().manual_seed(919)
        feat=dict(z=torch.randn(256,16,generator=rng),h16=torch.randn(256,4,8,generator=rng))
        refs=[timing.routing.prepare(torch.randn(256,4,8,generator=rng)) for _ in range(4)]
        head=routing_extra.R3Head().eval()
        with torch.no_grad():
            head.network[-1].weight.fill_(.5)
        for mode in ('wide','global','mixed','average','r2','r2_mean','r2_shuffle','r2_shuffle_s4201','r3_r2','r3_r2_center','r3_wide'):
            which='ABCD' if mode in ('global','wide','r2') else 'AB'
            arm=SimpleNamespace(mode=mode,which=which,weight=.25)
            n=len(which)
            use=timing.uses_relations(arm)
            q=timing.routing.prepare(feat['h16'],relations=use)
            loaded=refs[:n] if use else [timing.routing.Prepared(v.blocks,None,None) for v in refs[:n]]
            actual=timing.e.match(q,loaded,list(which),mode,head=head)
            raw,expected=timing.e.routed(feat,refs[:n],list(which),mode,16,head=head)
            self.assertTrue(torch.equal(expected,actual),mode)
            self.assertTrue(torch.equal(raw['idx'],timing.routing.select(actual,16)),mode)
            conf=design.timing_spec([matrix.arm(16,'arm',dict(native=True),mode,which)])
            self.assertEqual('train64-4shot-warmup.jsonl' in conf['files'],n==4)
            self.assertEqual('dev1-seed42-4shot-router.jsonl' in conf['files'],n==4)

    def test_reference_policies_match_and_only_materialize_used_components(self):
        host = SimpleNamespace(device='cpu')
        row = dict(refs=[('u1','A','h1'),('u2','B','h2')], support_view_ids=['A'])
        a2 = torch.arange(16, dtype=torch.float32).reshape(4,4,1)
        sources = {'A':a2, 'B':a2+1}
        first = dict(z=torch.ones(16,2),idx=torch.arange(16))
        bank = {vid:(timing.routing.prepare(h16),first) for vid,h16 in sources.items()}
        for mode, which, weight, encoded in [('full','',.25,['A']), ('wide','B',.25,['A','B']),
                                              ('wide','AA',.25,['A']), ('r2','AB',0.,['A','B']),
                                              ('r2','AB',.25,['A','B'])]:
            arm = SimpleNamespace(mode=mode,which=which,weight=weight)
            called = []

            def online(_, tensor):
                called.append('A' if tensor is a2 else 'B')
                return dict(h16=tensor)

            with patch.object(timing.e, 'online', online), patch.object(timing.e, 'pooled', return_value=first):
                for policy in ('resident','upload','cold'):
                    a, refs, ids, entries = timing.reference(host,bank,row,arm,policy,sources)
                    self.assertEqual(ids, list(which))
                    self.assertEqual(list(entries), encoded)
                    self.assertTrue(torch.equal(a['z'], first['z']))
                    for ref, vid in zip(refs, ids, strict=True):
                        self.assertTrue(torch.equal(ref.blocks, bank[vid][0].blocks))
                        if phase := (mode == 'r2' and weight > 0):
                            self.assertTrue(torch.equal(ref.relations, bank[vid][0].relations))
                        else:
                            self.assertIsNone(ref.relations)
                        self.assertEqual(ref.mask is not None, phase)
                self.assertEqual(called, encoded)

    def test_segment_accounting_keeps_endpoint_fence_in_total(self):
        ticks = count(1_000_000, 100_000)

        class Event:
            def record(self, stream):
                self.ns = next(ticks)

            def elapsed_time(self, end):
                return (end.ns-self.ns)/1e6

        with (patch.object(timing.torch.cuda,'current_stream',return_value='stream'),
              patch.object(timing.torch.cuda,'Event',side_effect=lambda **kw:Event()),
              patch.object(timing,'perf_counter_ns',side_effect=lambda:next(ticks))):
            segments = timing.Segments()
            start = timing.perf_counter_ns()
            segments.reset()
            for stage in timing.STAGES:
                segments.mark(stage)
            end = timing.perf_counter_ns()
            summary = segments.finish(start,end)
        self.assertEqual(list(summary['stream_ms']), list(timing.STAGES))
        self.assertAlmostEqual(sum(summary['stream_ms'].values()), summary['span_ms'])
        self.assertAlmostEqual(sum(summary['host_ms'].values())+summary['lead_ms']+summary['fence_ms'],
                               (end-start)/1e6)
        self.assertGreater(summary['fence_ms'], 0)
