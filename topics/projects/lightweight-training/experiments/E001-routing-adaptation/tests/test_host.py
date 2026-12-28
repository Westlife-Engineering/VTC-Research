"""No CUDA access. Check exact chat, token positions, residuals and optimizer semantics."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from transformers import AutoConfig
from lt.data import load_rows, load_image
from lt.locks import ROOT, MODEL, verify
from lt.host import Adapter, BF, Text, AutoProcessor, Qwen2_5_VLForConditionalGeneration, WIDTH


class TestHost(unittest.TestCase):
    def test_text(self):
        verify()
        proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        stub = SimpleNamespace(config=AutoConfig.from_pretrained(MODEL, local_files_only=True))
        stub.get_rope_index = lambda *a, **kw: Qwen2_5_VLForConditionalGeneration.get_rope_index(stub, *a, **kw)
        t = Text(proc, stub, 448)
        for name in ('warm', 'tune', 'dev1', 'dev2'):
            row = load_rows(ROOT / f'manifests/{name}.jsonl')[0]
            for s in (1, 2):
                ims = [load_image(url).resize((448, 448)) for url in row['supports'][:s]+[row['image']]]
                for q in row['questions'].values():
                    ids, pos, spans, opts, raw = t.encode(q['prompt'], tuple(q['letters']), s)
                    b = proc(text=[raw], images=ims, return_tensors='pt')
                    self.assertTrue(torch.equal(ids, b.input_ids[0]))
                    self.assertEqual(len(spans), s + 2)
                    self.assertEqual(pos.shape, (3, len(ids)))
                    self.assertEqual([proc.tokenizer.decode([i]) for i in opts], q['letters'])

    def test_architectures(self):
        for name in ['m512', 'm128', 'm1536', 't320']:
            torch.manual_seed(42)
            m = Adapter(name)
            inp = torch.randn(16, WIDTH).to(BF)
            out = m(inp)
            self.assertTrue(torch.equal(inp, out))
            (out.float().square().mean()).backward()
            self.assertGreater(m.up.weight.grad.norm(), 0)
            self.assertEqual(m.down.weight.grad.norm(), 0)
            print(name, sum(p.numel() for p in m.parameters()), flush=True)

    def test_accumulation(self):
        torch.manual_seed(42)
        a, b = Adapter('m128'), Adapter('m128')
        b.load_state_dict(a.state_dict())
        # Unequal fields per object, then equal objects per update.
        x = [torch.randn(n, WIDTH) for n in (2, 3, 1)]
        def objective(model, z):
            return (model(z) - 1).square().mean()
        torch.stack([objective(a, z) for z in x]).mean().backward()
        for z in x:
            (objective(b, z) / len(x)).backward()
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)
        for m in [a, b]:
            torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.).step()
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q)


if __name__ == '__main__':
    unittest.main()
