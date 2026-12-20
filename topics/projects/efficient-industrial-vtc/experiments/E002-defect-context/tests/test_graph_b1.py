"""CPU fixtures for CUDA graph inputs, stopping, and exact result verification."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from diagnostics import graph_b1 as graph
from ivt.spec import read


class GraphTests(unittest.TestCase):
    def test_eos_and_generation_limit(self):
        eos = {151643, 151645}
        for candidates, limit, expected in (
            ([151643, 17, 18], 32, [151643]),
            ([17, 151645, 18], 8, [17, 151645]),
            ([17, 18, 151643], 32, [17, 18, 151643]),
            ([17, 18, 19], 3, [17, 18, 19]),
            ([17, 18, 19], 8, None),
        ):
            self.assertEqual(graph._prefix(candidates, limit, eos), expected)

    def test_prefill_decode_and_variable_original_positions(self):
        caches, decodes = [], []

        def new_cache(config):
            cache = SimpleNamespace(key_cache=[], value_cache=[])
            caches.append(cache)
            return cache

        def prefill(q, lm, x, pos, mask, cache, start, end):
            self.assertEqual((start, end), (0, 28))
            self.assertTrue(torch.equal(mask, torch.ones(1, 4, dtype=torch.long)))
            self.assertEqual(pos.shape, (3, 1, 4))
            cache.key_cache = [x.new_empty((1, 4, 4, 128)) for _ in range(28)]
            cache.value_cache = [x.new_empty((1, 4, 4, 128)) for _ in range(28)]
            return x

        def decode(*, inputs_embeds, attention_mask, position_ids, past_key_values, use_cache, cache_position):
            token = inputs_embeds.item()
            position = position_ids[0, 0, 0].item()
            self.assertIsNone(attention_mask)
            self.assertTrue(use_cache)
            self.assertIs(past_key_values, caches[-1])
            torch.testing.assert_close(position_ids, torch.full((3, 1, 1), position), check_stride=True)
            torch.testing.assert_close(cache_position, torch.tensor([past_key_values.key_cache[0].shape[-2]]))
            decodes.append((token, position, cache_position.item()))
            for name in ("key_cache", "value_cache"):
                rows = getattr(past_key_values, name)
                setattr(past_key_values, name, [torch.cat((x, x.new_empty((1, 4, 1, 128))), dim=2) for x in rows])
            logits = torch.zeros((1, 1, 20), dtype=torch.bfloat16)
            logits[0, 0, token + 1] = 9
            return SimpleNamespace(logits=logits)

        decode.lm_head = lambda hidden: hidden
        decode.get_input_embeddings = lambda: lambda token: token
        host = SimpleNamespace(q=SimpleNamespace(_new_dynamic_cache=new_cache), model=decode,
                               lm=SimpleNamespace(config=None, norm=lambda hidden: hidden))
        hidden = torch.zeros((1, 4, 20), dtype=torch.bfloat16)
        pos = torch.arange(4).expand(3, 1, 4).clone()
        mask = torch.ones((1, 4), dtype=torch.long)
        with patch.object(graph, "masked_forward", prefill):
            hidden[0, -1, 2] = 9
            ids, first = graph._forward(host, hidden, mask, pos)
            self.assertEqual(ids.tolist(), [2, 3, 4])
            self.assertEqual(first.argmax().item(), 2)
            hidden[0, -1, 8] = 10
            pos.add_(80)
            ids, other = graph._forward(host, hidden, mask, pos)
            self.assertEqual(ids.tolist(), [8, 9, 10])
            self.assertEqual(other.argmax().item(), 8)
            self.assertEqual(first.argmax().item(), 2)
        self.assertEqual(decodes, [(2, 4, 4), (3, 5, 5), (8, 84, 4), (9, 85, 5)])
        self.assertIsNot(caches[0], caches[1])

    def test_each_binding_copies_all_inputs_to_static_storage(self):
        capture = object.__new__(graph._Replay)
        original = (torch.zeros(3), torch.ones(4, dtype=torch.long), torch.arange(6))
        capture.inputs = tuple(torch.empty_like(x) for x in original)
        pointers = tuple(t.data_ptr() for t in capture.inputs)
        capture._bind(original)
        after = tuple(x + 4 for x in original)
        capture._bind(after)
        self.assertEqual(tuple(t.data_ptr() for t in capture.inputs), pointers)
        for actual, expected in zip(capture.inputs, after, strict=True):
            torch.testing.assert_close(actual, expected)

    def test_unsupported_backend_dispatches_original_host(self):
        host = SimpleNamespace(device=torch.device("cpu"), lm=SimpleNamespace(config=SimpleNamespace(sliding_window=None)),
                               answer=Mock(return_value="original"))
        route = graph.GraphB1(host)
        prompt = SimpleNamespace(ref_n=0)
        self.assertEqual(route.answer(prompt, None, "last", limit=8, check=True), "original")
        self.assertEqual(route.routes, {"unsupported": 1})
        host.answer.assert_called_once_with(prompt, None, "last", limit=8, check=True)

    def test_result_fingerprint_detects_first_logits_or_position_changes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sample = {"question_id": "fixture", "path": "full"}
            result = dict(first_hash="a" * 64, position_hash="b" * 64, generated_ids=[3, 10])
            graph._compare(result, dict(result), sample, folder)
            self.assertFalse((folder / "mismatch.json").exists())
            other = result | {"first_hash": "c" * 64, "position_hash": "d" * 64}
            with self.assertRaises(ValueError):
                graph._compare(result, other, sample, folder)
            mismatch = read(folder / "mismatch.json")
            self.assertEqual(mismatch["fields"], ["first_hash", "position_hash"])
            self.assertEqual(mismatch["sample"], sample)


if __name__ == "__main__":
    unittest.main()
