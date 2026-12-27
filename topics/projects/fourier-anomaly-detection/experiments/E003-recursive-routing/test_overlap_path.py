"""R94 CPU-only synthetic scheduling. No CUDA events or image files."""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import overlap_path as o


class Stream:
    def __init__(self, name):
        self.name = name
        self.events = []
        self.waits = []
        self.edges = []
        self.drained = 0

    def record_event(self):
        token = (self.name,len(self.events))
        self.events.append(token)
        return token

    def wait_event(self, event):
        self.waits.append(event)

    def wait_stream(self, other):
        self.edges.append(other.name)

    def synchronize(self):
        self.drained += 1


class Block:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, callback):
        self.hooks.append(callback)
        return NS(remove=lambda: self.hooks.remove(callback))


class Fixture:
    """Narrow synthetic blocks. Mock stream plumbing, keep Deferred, FP32 reductions and LF/UB."""
    def __init__(self, arm, low):
        self.main, self.copy, self.search = map(Stream, ("main", "copy", "search"))
        self.current = self.main
        self.references = []
        self.device = torch.device("cpu")
        self.vi = NS(blocks=[Block() for _ in range(32)])
        self.index = torch.arange(575,-1,-1)
        gen = torch.Generator().manual_seed(94)

        def raw(n,d):
            return torch.randn((n,d),generator=gen).bfloat16()
        self.raw = {"merger":raw(576,5), **{key:raw(576,3) for key in o.MIDDLE}}
        self.blocks = {t:raw(2304,3) for t in o.TAP}
        self.query = raw(576,5)
        self.cut = np.float64(16. if low else 0.)
        self.source = o._Host.__new__(o._Host)
        self.source.raw, self.source.arm, self.source.cut = self.raw, arm, self.cut
        common = dict.fromkeys(o.r69.TRACE,"fixture")
        common["tensor_bytes"] = sum(x.nbytes for x in self.raw.values())
        self.source.metadata = dict(common,parent=o.PARENT,early_upload=o.RULE[arm][0],early_search=o.RULE[arm][1])
        self.calls = 0
        self.fail_at = None

    def inverse(self, shape):
        assert shape == (24,24)
        return self.index

    def prompt(self):
        return NS(shape=(24,24),blocks=dict(self.blocks),inverse=self.index,query=self.query)

    def prepare(self, host, rgb, taps, *, edge):
        assert self is host and self.current is self.main and edge == 672 and taps == (8,16,24)
        self.calls += 1
        for t in taps:
            block = self.vi.blocks[t-1]
            for callback in block.hooks:
                assert callback(block, (), self.blocks[t]) is None
            if t == self.fail_at:
                raise RuntimeError("failed preparation")
        return self.prompt()

    @staticmethod
    def patches(x, count, device, inverse):
        assert x.shape == (2304,3) and count == 576 and x.device == device
        return x.view(576,4,3).index_select(0,inverse).reshape(2304,3)

    @contextmanager
    def switch(self, stream):
        prior, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = prior

    @contextmanager
    def mock(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda,"stream",self.switch))
            stack.enter_context(patch.object(torch.cuda,"current_stream",lambda device:self.current))
            stack.enter_context(patch.object(o,"prepare",self.prepare))
            stack.enter_context(patch.object(o,"_patches",self.patches))
            stack.enter_context(patch.object(o.r69.base,"_patches",self.patches))
            stack.enter_context(patch.object(o,"_record",lambda x,s:self.references.append((id(x),s.name))))
            yield

    def reference(self):
        base = o.r69._Host.__new__(o.r69._Host)
        base.raw, base.cut, base.fields = self.raw, self.cut, o.r69.base.bg._online_fields()
        base.metadata = dict(self.source.metadata, cold={})
        return base.pick(self.prompt(),inspect=True)

    def run(self, inspect=True):
        self.request = o._Request(self.source,self.device,self.main,self.copy,self.search,inspect)
        return self.source._run(self, object(), 192, self.request)


class Overlap(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(o.ARMS,["r94_00","r94_10","r94_01","r94_11"])
        for key in o.ARMS:
            self.assertEqual(o.needs(key), ((8,16,24),("merger",)))
            self.assertEqual(o.RULE[key],tuple(i=="1" for i in key[-2:]))
        with self.assertRaises(KeyError):
            o.needs("r94_12")

    def test_all_schedules_and_directions(self):
        for low in (True,False):
            for arm,(upload,search) in o.RULE.items():
                f = Fixture(arm,low)
                with self.subTest(arm=arm,low=low), f.mock(), torch.inference_mode():
                    expected, anchor = f.reference()
                    p, order, info = f.run()
                    self.assertEqual(f.calls,1)
                    self.assertEqual(info["branch"],"L" if low else "H")
                    np.testing.assert_array_equal(order,expected)
                    for key in set(anchor)-{"cold"}:
                        self.assertEqual(info[key],anchor[key],key)
                    self.assertEqual(info["direction_sha"] is not None,low)
                    self.assertEqual(info["nn_sha"] is not None,low)
                    self.assertEqual(info["upload_count"],4)
                    self.assertEqual(info["merger_queries"],1)
                    self.assertEqual(info["hook_layers"],[8,16,24] if search else [])
                    self.assertEqual(info["search_order"],[8,16,24])
                    self.assertEqual(info["search_joined"],search)
                    self.assertEqual(info["parent"],"r69_mad")
                    consume = [*o.UPLOAD] if search else ["merger",*o.MIDDLE]
                    self.assertEqual(info["consume_order"],consume)
                    self.assertEqual(info["upload_order"],list(o.UPLOAD) if upload else consume)
                    self.assertFalse(p.blocks)
                    self.assertTrue(all(not block.hooks for block in f.vi.blocks))
                    audit = dict(info["overlap_audit"])
                    t = audit.pop("timeline")
                    self.assertFalse(any(audit.values()))
                    self.assertEqual(t.index("send_merger") < t.index("prepare"),upload)
                    self.assertEqual(t.index("search_8") < t.index("prepared"),search)
                    self.assertEqual(t.index("search_24") < t.index("merger"),search)
                    self.assertEqual(f.search.edges,["main"]*3 if search else [])
                    self.assertEqual(f.main.edges,["search"] if search else [])
                    self.assertEqual(len(f.copy.events),4*int(upload))
                    self.assertEqual(f.search.waits,f.copy.events[:3] if search else [])
                    self.assertEqual(f.main.waits,f.copy.events[3:]+([] if search else f.copy.events[:3]))
                    self.assertEqual(len(f.references),4*int(upload)+9*int(search))
                    if search:
                        self.assertLess(t.index("merger"),t.index("join"))
                        for block in f.blocks.values():
                            self.assertIn((id(block),"search"),f.references)
                    self.assertFalse(any(s.drained for s in (f.main,f.copy,f.search)))

    def test_new_request_and_failure_cleanup(self):
        f = Fixture("r94_11", False)
        with f.mock(), torch.inference_mode():
            f.fail_at = 16
            with self.assertRaisesRegex(RuntimeError,"failed preparation"):
                f.run()
            for s in (f.copy,f.search,f.main):
                self.assertEqual(s.drained,1)
            self.assertFalse(f.request.pending or f.request.maps or f.request.blocks)
            self.assertTrue(all(not block.hooks for block in f.vi.blocks))
            f.fail_at = None
            _, order, first = f.run(inspect=False)
            _, next_order, second = f.run(inspect=False)
            np.testing.assert_array_equal(order,next_order)
            self.assertEqual(first,second)
            self.assertEqual(f.calls,3)
            self.assertEqual(len(f.copy.events),12)
            for key in ("maps_sha","gram_sha","nn_sha","direction_sha","overlap_audit","cold"):
                self.assertNotIn(key,first)
            self.assertTrue(all(not block.hooks for block in f.vi.blocks))


if __name__ == "__main__":
    unittest.main()
