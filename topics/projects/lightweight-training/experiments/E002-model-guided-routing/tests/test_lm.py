"""Acceptance of e002.lm and e002.qwen on the probe pair. The GPU class needs E002_GPU_TESTS=1."""
from __future__ import annotations

from dataclasses import replace
import math
import os
import time
import unittest

from PIL import Image
import torch
import transformers
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from e002 import signals
from e002.config import NO, QWEN_DIR, YES, load_pilot, run_dir
from e002.lm import EdgeBlock, LM, _LogProb
from e002.qwen import CELLS, EDGE, LETTERS, QwenHost, TAPS
from e002.runlog import write_json

QUESTIONS = {
    "binary": ("Does this image show a defective product or surface? Answer yes or no only.", 32, [YES, NO]),
    "type": ("What type of visible defect, if any, is present in the image?\nA. Pit\nB. Deformation\n"
             "C. Scratch\nD. No visible defect\nAnswer with one option letter only.", 8, LETTERS[:4]),
    "location": ("Which quadrant of the image contains most of the visible defect, if any?\nA. Upper left\n"
                 "B. Lower right\nC. No visible defect\nAnswer with one option letter only.", 8, LETTERS[:3]),
}
BANDS = dict(zip(("1-7", "8-14", "15-21", "22-28"), (slice(0, 7), slice(7, 14), slice(14, 21), slice(21, 28))))
LAYERS = frozenset(range(15, 22))
MASK_NAME = "e002_test_mask"
ANSWERS = {YES: "Yes", NO: "No", **{c: chr(33 + c) for c in LETTERS}}


def gap(a, b) -> float:
    return float((a.float() - b.float()).abs().max())


def spearman(a, b) -> float:
    rank = lambda x: torch.argsort(torch.argsort(x.float().reshape(-1))).float()
    x, y = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    return float((x * y).sum() / (x.norm() * y.norm()))


def overlap(a, b, k) -> int:
    return len(set(a[:k].tolist()) & set(b[:k].tolist()))


def _mask_path(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, is_causal=None, **_):
    """Whole-sequence additive causal mask through SDPA at the listed layers: the non-surgical alternative."""
    if module.layer_idx + 1 not in LAYERS or query.shape[2] == 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, is_causal)[0], None
    length = query.shape[2]
    mask = torch.zeros((1, 1, length, length), dtype=query.dtype, device=query.device)
    future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=query.device), 1)
    mask.masked_fill_(future[None, None], torch.finfo(query.dtype).min)
    return sdpa_attention_forward(module, query, key, value, mask, dropout, scaling, False)[0], None


class HeadLogProb(unittest.TestCase):
    def test_matches_plain_fp32_autograd(self):
        torch.manual_seed(3)
        weight = torch.randn(151, 16).to(torch.bfloat16)
        for chunk in (16, 64, 256):
            _LogProb.CHUNK = chunk
            hidden = torch.randn(16)
            leaf = hidden.clone().requires_grad_(True)
            got = _LogProb.apply(leaf, weight, 7)
            gradient = torch.autograd.grad(got, leaf)[0]
            value = hidden.clone().requires_grad_(True)
            logits = weight.float() @ value
            want = logits[7] - torch.logsumexp(logits, 0)
            self.assertEqual(got.item(), want.item())
            self.assertTrue(torch.allclose(gradient, torch.autograd.grad(want, value)[0], atol=1e-5))
        _LogProb.CHUNK = 16384


class Pick(unittest.TestCase):
    def test_bf16_tie_goes_to_fp32(self):
        first = torch.tensor([0.1, 2.0, 2.0, 1.0], dtype=torch.bfloat16)
        self.assertEqual(LM.pick(first, [1, 2], torch.tensor([-0.2, -0.5])), (1, 1, True))
        self.assertEqual(LM.pick(first, [1, 2], torch.tensor([-0.5, -0.2])), (2, 1, True))
        self.assertEqual(LM.pick(first, [0, 3], torch.tensor([-0.2, -0.5])), (1, 1, False))
        self.assertEqual(LM.pick(first, [], None), (1, 1, False))
        # The library's winner is not a candidate here, so a candidate equal to it is not a tie to settle.
        edge = torch.tensor([1.0, 2.0, 2.0], dtype=torch.bfloat16)
        self.assertEqual(LM.pick(edge, [0, 2], torch.tensor([-0.1, -0.3])), (1, 1, False))


@unittest.skipUnless(os.environ.get("E002_GPU_TESTS") == "1", "set E002_GPU_TESTS=1")
class HostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = run_dir()
        cls.out = cls.root / "tmp" / "lm"
        cls.out.mkdir(parents=True, exist_ok=True)
        cls.numbers = {}
        cls.host = QwenHost()
        cls.lm = cls.host.lm
        if cls.lm.prefix != load_pilot()["qa"]["prefix"]:
            raise AssertionError("prefix differs from pilot.json")
        load = lambda name: Image.open(cls.root / name).convert("RGB").resize((EDGE, EDGE), Image.Resampling.BICUBIC)
        cls.ref, cls.qry = load("probe_normal.png"), load("probe_visible.png")
        cls.px = {"ref": cls.host.pixels(cls.ref), "qry": cls.host.pixels(cls.qry)}
        cls.feat = {name: cls.host.features(*px) for name, px in cls.px.items()}
        cls.grid = cls.px["ref"][1].repeat(2, 1)
        ALL_ATTENTION_FUNCTIONS[MASK_NAME] = _mask_path

    @classmethod
    def tearDownClass(cls):
        cls.numbers["environment"] = dict(torch=torch.__version__, transformers=transformers.__version__,
                                          gpu=torch.cuda.get_device_name(0), taps=list(TAPS))
        write_json(cls.out / "acceptance.json", cls.numbers)

    def text(self, kind):
        return QUESTIONS[kind][0]

    def batch(self, kind):
        return self.host.stock_inputs(self.ref, self.qry, self.text(kind))

    def pack(self, kind, pooled=False, ref_rows=None, query_index=None, query_rows=None):
        """Both images in full, or given reference rows, plus all query rows or those at `query_index`."""
        text = self.text(kind)
        ids = self.lm.ids_for(self.lm.template(text), [CELLS, CELLS])
        reference, anchors = signals.pool_reference(self.feat["ref"]["z"], (24, 24))
        query = self.feat["qry"]["z"] if query_index is None else self.feat["qry"]["z"][query_index]
        packed = self.lm.assemble(ids, self.lm.positions(ids, self.grid),
                                  [ref_rows if ref_rows is not None else reference if pooled else self.feat["ref"]["z"],
                                   query if query_rows is None else query_rows],
                                  [None if ref_rows is not None else anchors if pooled else None, query_index], prompt=text)
        return packed, ids

    def stock_positions(self, kind):
        batch = self.batch(kind)
        pos, _ = self.host.model.model.get_rope_index(batch["input_ids"], batch["image_grid_thw"],
                                                     attention_mask=batch["attention_mask"])
        return batch, pos

    @staticmethod
    def outside(rows, length):
        visual = torch.zeros(length, dtype=torch.bool)
        visual[rows.tolist() if torch.is_tensor(rows) else list(rows)] = True
        return torch.nonzero(~visual).flatten()

    def logprob(self, packed, token):
        return float(torch.log_softmax(self.lm.first_logits(packed).float(), -1)[token])

    def test_01_ids_spans_positions(self):
        numbers = self.numbers.setdefault("ids", {})
        for kind, (text, _, candidates) in QUESTIONS.items():
            batch = self.batch(kind)
            ids = self.lm.ids_for(self.lm.template(text), [CELLS, CELLS])
            self.assertTrue(torch.equal(batch["input_ids"].cpu(), ids))
            self.assertTrue(bool(batch["attention_mask"].all()))
            self.assertEqual([b - a for a, b in self.lm.layout(ids)], [CELLS, CELLS])
            _, stock = self.stock_positions(kind)
            self.assertTrue(torch.equal(self.lm.positions(ids, self.grid).to(self.host.device), stock))
            spans = self.lm.text_spans(ids, text)
            decode = lambda rows: self.lm.tok.decode(ids[0, rows].tolist())
            self.assertEqual(spans.method, "pieces")
            self.assertTrue(decode(spans.stem).startswith(spans.stem_text))
            self.assertEqual(decode(spans.options), spans.options_text)
            self.assertEqual(len(decode(spans.stem)) - len(spans.stem_text), 0 if kind == "binary" else 1)
            # Every candidate must be exactly one new token after the generation prompt.
            template = self.lm.tok.encode(self.lm.template(text), add_special_tokens=False)
            self.assertTrue(all(self.lm.tok.encode(self.lm.template(text) + ANSWERS[c], add_special_tokens=False)
                                == template + [c] for c in candidates))
            numbers[kind] = dict(length=int(ids.numel()), stem_tokens=len(spans.stem), option_tokens=len(spans.options),
                                 first_yes_no_logits=self.host.stock_first_logits(batch, sequence=True)[[YES, NO]].float().tolist())

    def test_02_identity_replay(self):
        numbers = self.numbers.setdefault("identity", {})
        for kind in QUESTIONS:
            batch = self.batch(kind)
            stock = self.host.stock_first_logits(batch)
            self.assertTrue(torch.equal(stock, self.host.stock_first_logits(batch)))
            library = self.host.stock_first_logits(batch, sequence=True)
            packed, _ = self.pack(kind)
            vision = self.host.model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"])
            exact, _ = self.pack(kind, ref_rows=vision[0], query_rows=vision[1])
            numbers[kind] = dict(packed_stock_rows_vs_last_row=gap(self.lm.first_logits(exact), stock),
                                 packed_per_image_rows_vs_last_row=gap(self.lm.first_logits(packed), stock),
                                 packed_stock_rows_vs_library=gap(self.lm.first_logits(exact), library),
                                 library_vs_last_row=gap(library, stock))
            self.assertEqual(numbers[kind]["packed_stock_rows_vs_last_row"], 0.0)

    def test_03_pooled_reference(self):
        pooled, anchors = signals.pool_reference(self.feat["ref"]["z"], (24, 24))
        self.assertEqual(anchors.tolist(), [y * 24 + x for y in (0, 6, 12, 18) for x in (0, 6, 12, 18)])
        packed, ids = self.pack("binary", pooled=True)
        _, stock = self.stock_positions("binary")
        blocks = self.lm.layout(ids)
        original = [i for i in range(ids.numel()) if all(not a <= i < b for a, b in blocks)]
        kept = self.outside(torch.cat([packed.ref_rows, packed.query_rows]), packed.embeds.size(1)).tolist()
        self.assertEqual(packed.embeds.size(1), ids.numel() - CELLS + 16)
        self.assertTrue(torch.equal(packed.pos[:, :, kept], stock[:, :, original]))
        self.assertTrue(torch.equal(packed.pos[:, :, packed.ref_rows], stock[:, :, blocks[0][0] + anchors]))
        self.assertTrue(torch.equal(packed.pos[:, :, packed.query_rows], stock[:, :, blocks[1][0]:blocks[1][1]]))
        answer = self.lm.answer(packed, 32, candidates=[YES, NO])
        self.numbers["pooled"] = dict(ids=answer.ids, text=self.lm.tok.decode(answer.ids, skip_special_tokens=True),
                                      yes_no_logprob=answer.scores.tolist(), bf16_tie=answer.bf16_tie)

    def sparse_binary(self):
        """The binary question with the pooled reference and the 72 query cells of the merger deviation."""
        scores = signals.merger_deviation(self.feat["qry"]["z"], self.feat["ref"]["z"], (24, 24))
        index = torch.tensor(sorted(signals.topk_stable(scores, 72)), device=self.host.device)
        return self.pack("binary", pooled=True, query_index=index)[0], index

    def test_04_values_change_logits(self):
        packed, index = self.sparse_binary()
        rows = self.feat["qry"]["z"][index].clone()
        rows[5] = self.feat["ref"]["z"][index[5]]
        other, _ = self.pack("binary", pooled=True, query_index=index, query_rows=rows)
        self.assertEqual(int((packed.embeds != other.embeds).any(-1)[0].sum()), 1)
        self.assertFalse(torch.equal(self.lm.first_logits(packed), self.lm.first_logits(other)))
        self.numbers["values"] = dict(changed_cell=int(index[5]),
                                      max_abs_logit_change=gap(self.lm.first_logits(packed), self.lm.first_logits(other)))
        ids = self.lm.ids_for(self.lm.template(self.text("binary")), [CELLS, CELLS])
        pos = self.lm.positions(ids, self.grid)
        reference, anchors = signals.pool_reference(self.feat["ref"]["z"], (24, 24))
        for bad in (index.flip(0), torch.cat([index[:-1], index.new_tensor([CELLS])])):
            with self.assertRaises(ValueError):
                self.lm.assemble(ids, pos, [reference, self.feat["qry"]["z"][index]], [anchors, bad], prompt=self.text("binary"))

    def test_05_greedy_matches_generate(self):
        numbers = self.numbers.setdefault("greedy", {})
        for kind, (text, limit, candidates) in QUESTIONS.items():
            batch = self.batch(kind)
            packed, _ = self.pack(kind)
            length = batch["input_ids"].size(1)
            before = {name: (value.clone(), value.shape, value.dtype) for name, value in batch.items()}
            library = self.host.model.generate(**batch, do_sample=False, max_new_tokens=limit, repetition_penalty=1.0)
            default = self.host.model.generate(**batch, do_sample=False, max_new_tokens=limit)
            # Generating from the library inputs must leave them as the processor built them.
            self.assertTrue(all(torch.equal(value, before[name][0]) and (value.shape, value.dtype) == before[name][1:]
                                for name, value in batch.items()))
            answer = self.lm.answer(packed, limit, candidates=candidates)
            self.assertEqual(answer.ids, library[0, length:].tolist())
            self.assertEqual(answer.first_token, int(self.host.stock_first_logits(batch).argmax()))
            self.assertEqual(len(answer.decode_positions), len(answer.ids) - 1)
            numbers[kind] = dict(ids=answer.ids, text=self.lm.tok.decode(answer.ids, skip_special_tokens=True),
                                 library_default_config=default[0, length:].tolist(),
                                 library_token=answer.library_token, bf16_tie=answer.bf16_tie,
                                 candidate_logprob=dict(zip(answer.candidates, answer.scores.tolist())),
                                 top=[int(i) for i in answer.top[0]], top_logits=[round(v, 4) for v in answer.top[1]],
                                 stop=answer.stop)
        numbers["bf16_ties"] = sum(row["bf16_tie"] for kind, row in numbers.items() if kind in QUESTIONS)

    def test_06_attention_rows(self):
        packed, _ = self.pack("type")
        prediction_row = torch.tensor([packed.pred_row], device=self.host.device)
        rows = torch.cat([packed.stem_rows, packed.option_rows, prediction_row])
        probs, pv, hidden_gap = self.lm.attention(packed, rows, check=True)
        self.assertEqual(hidden_gap, 0.0)
        self.assertEqual(tuple(probs.shape), (self.lm.n_layers, len(rows), 28, packed.embeds.size(1)))
        self.assertTrue(torch.allclose(probs.sum(-1), torch.ones_like(probs.sum(-1)), atol=2e-4))
        future = torch.arange(packed.embeds.size(1), device=probs.device)[None, :] > rows[:, None]
        self.assertTrue((probs.permute(0, 2, 1, 3)[:, :, future.to(probs.device)] == 0).all())
        text = self.outside(torch.cat([packed.ref_rows, packed.query_rows]), packed.embeds.size(1)).to(probs.device)
        row = probs[:, -1].float().mean(1)
        self.numbers["attention"] = dict(
            rows=len(rows), pv_max_abs=max(v[0] for v in pv.values()), pv_max_relative=max(v[1] for v in pv.values()),
            pv_by_layer={str(k): [round(v[0], 6), round(v[1], 6)] for k, v in pv.items()},
            prediction_mass={band: dict(reference=float(row[cut].mean(0)[packed.ref_rows].sum()),
                                        query=float(row[cut].mean(0)[packed.query_rows].sum()),
                                        text=float(row[cut].mean(0)[text].sum())) for band, cut in BANDS.items()})

    def test_07_edge_block(self):
        packed, _ = self.pack("binary")
        stock = self.lm.first_logits(packed)
        prediction = torch.tensor([packed.pred_row], device=self.host.device)
        empty = torch.zeros(0, dtype=torch.long, device=self.host.device)
        mean = self.lm.attention(packed, prediction)[7:21, 0].float().mean(0).mean(0)[packed.query_rows]
        order = mean.argsort(descending=True)
        draw = torch.randperm(CELLS, generator=torch.Generator().manual_seed(0))[:4].to(mean.device)
        cells = dict(top=order[:4], low=order[-4:], random=draw)
        plain = self.lm.answer(packed, 32, candidates=[YES, NO])
        numbers = self.numbers["edge_block"] = dict(
            plain_ids=plain.ids, plain_scores=plain.scores.tolist(),
            cells={name: value.tolist() for name, value in cells.items()},
            attention={name: [float(v) for v in mean[value]] for name, value in cells.items()})

        def run(cols, recompute):
            block = EdgeBlock(LAYERS, prediction, packed.query_rows[cols], recompute)
            logits, answer = self.lm.first_logits(packed, block), self.lm.answer(packed, 32, block, [YES, NO])
            if cols.numel():
                self.assertEqual(sorted(self.lm.last_block), list(range(15, 22)))
            layers = self.lm.last_block
            return dict(logits=logits, ids_equal=answer.ids == plain.ids,
                        score_shift=[round(a - b, 5) for a, b in zip(answer.scores.tolist(), plain.scores.tolist())],
                        mass=max((m for m, _ in layers.values()), default=0.0),
                        row_change=max((g for _, g in layers.values()), default=0.0))

        for name, recompute in (("correction", False), ("recompute", True)):
            zero = run(empty, recompute)
            row = numbers[name] = dict(zero_vs_stock=gap(zero["logits"], stock),
                                       zero_equal_stock=bool(torch.equal(zero["logits"], stock)),
                                       replay_ids_equal=zero["ids_equal"])
            for label in cells:
                arm = run(cells[label], recompute)
                row[label] = dict(vs_zero=gap(arm["logits"], zero["logits"]), **{k: v for k, v in arm.items() if k != "logits"})
            # Blocks on the least attended cells move the rows by far less than one BF16 step. The logits
            # and scores still move: rounding in the later layers amplifies any rewrite. This is the floor
            # that a real block has to stand out from.
            row["floor"] = {str(k): {key: value for key, value in run(order[-k:], recompute).items() if key != "logits"}
                            for k in (1, 16)}
            if not recompute:
                self.assertTrue(row["zero_equal_stock"])
                self.assertTrue(row["replay_ids_equal"])
                self.assertLess(row["low"]["row_change"], 1e-3)
                self.assertLess(row["low"]["mass"], 1e-3)
                self.assertGreater(row["top"]["row_change"], 10 * row["low"]["row_change"])
                self.assertGreater(row["top"]["mass"], 0.01)
                self.assertNotEqual(row["top"]["score_shift"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            self.lm.first_logits(packed, EdgeBlock(LAYERS, prediction, torch.arange(packed.pred_row + 1, device=self.host.device)))
        with self.assertRaises(ValueError):
            self.lm.first_logits(packed, EdgeBlock(frozenset([29]), prediction, empty))
        with self.assertRaises(ValueError):
            self.lm.first_logits(packed, EdgeBlock(LAYERS, prediction, packed.query_rows[cells["top"].repeat(2)]))
        config = self.lm.text.config
        config._attn_implementation = MASK_NAME
        try:
            hidden = self.lm.text(inputs_embeds=packed.embeds, position_ids=packed.pos, use_cache=False,
                                  return_dict=True).last_hidden_state[:, -1:]
            numbers["mask_path_15_21_vs_stock"] = gap(self.host.model.lm_head(hidden)[0, 0], stock)
        finally:
            config._attn_implementation = "sdpa"

    def test_08_grad_x_act(self):
        packed, _ = self.pack("binary")
        answer = self.lm.answer(packed, 32, candidates=[YES, NO])
        choice = int(answer.scores.argmax())
        target = answer.candidates[choice]
        results = {}
        for mode in ("plain", "checkpoint", "math"):
            torch.cuda.synchronize(), torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                scores, value = self.lm.grad_x_act(packed, target, mode, [YES, NO])
                torch.cuda.synchronize()
                results[mode] = dict(scores=scores, value=value, seconds=round(time.perf_counter() - start, 3),
                                     peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
            except torch.cuda.OutOfMemoryError:
                results[mode] = dict(oom=True)
                torch.cuda.empty_cache()
        self.assertIn("scores", results["checkpoint"])
        base = results["checkpoint"]["scores"]
        self.assertTrue(bool(torch.isfinite(base).all()))
        self.assertAlmostEqual(results["checkpoint"]["value"], float(answer.scores[choice]), places=5)
        full = self.lm.grad_x_act(packed, target, "checkpoint")
        self.assertLess(full[1], results["checkpoint"]["value"])
        again = self.lm.grad_x_act(packed, target, "checkpoint", [YES, NO])[0]
        mean = self.lm.attention(packed, [packed.pred_row])[7:21, 0].float().mean(0).mean(0)[packed.query_rows].cpu()
        by_gradient, by_attention = base.abs().argsort(descending=True), mean.argsort(descending=True)
        plain = results["plain"].get("scores")
        # Response of the target to scaling one query row by e^a. The gradient is the slope at a = 0; the
        # forward is BF16, so small responses sit inside rounding noise. Three strongest rows and two fixed cells.
        cells = by_gradient[:3].tolist() + [0, 400]
        score = lambda embeds: float(self.lm.answer(replace(packed, embeds=embeds), 1, candidates=[YES, NO]).scores[choice])
        response = {}
        for row in cells:
            position = packed.query_rows[row]
            points = {}
            for a in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
                scaled = packed.embeds.clone()
                scaled[0, position] = (scaled[0, position].float() * math.exp(a)).to(torch.bfloat16)
                points[str(a)] = round(score(scaled) - score(packed.embeds), 5)
            response[row] = dict(gradient=float(base[row]), points=points,
                                 secant_half=round(points["0.5"] - points["-0.5"], 5),
                                 secant_quarter=round(points["0.25"] - points["-0.25"], 5))
        self.numbers["gradient"] = dict(
            target=target, target_logprob=results["checkpoint"]["value"], answer_score=float(answer.scores[choice]),
            whole_vocabulary_logprob=full[1],
            whole_vs_candidates=dict(spearman_magnitude=spearman(full[0].abs(), base.abs()),
                                     top10=overlap(full[0].abs().argsort(descending=True), by_gradient, 10)),
            modes={mode: dict(seconds=row.get("seconds"), peak_mib=row.get("peak_mib"), oom=row.get("oom", False))
                   for mode, row in results.items()},
            checkpoint_vs_plain=None if plain is None else dict(max_abs=float((base - plain).abs().max()),
                                                                spearman=spearman(base, plain)),
            checkpoint_repeat=dict(max_abs=float((base - again).abs().max()), spearman=spearman(base, again),
                                   top10=overlap(by_gradient, again.abs().argsort(descending=True), 10)),
            attention_vs_gradient=dict(spearman_magnitude=spearman(mean, base.abs()), spearman_signed=spearman(mean, base),
                                       top4=overlap(by_attention, by_gradient, 4), top10=overlap(by_attention, by_gradient, 10),
                                       top72=overlap(by_attention, by_gradient, 72)),
            top_cells=by_gradient[:8].tolist(), top_scores=base[by_gradient[:8]].tolist(), response=response)
        torch.cuda.empty_cache()

    def test_09_decode_positions(self):
        full, _ = self.pack("binary")
        sparse, _ = self.sparse_binary()
        a = self.lm.answer(full, 32, candidates=[YES, NO])
        b = self.lm.answer(sparse, 32, candidates=[YES, NO])
        base = int(full.pos.max()) + 1
        _, stock = self.stock_positions("binary")
        self.assertEqual([base] * 3, a.decode_positions[0])
        self.assertEqual(a.decode_positions[0], b.decode_positions[0])
        self.assertEqual((int(sparse.pos.max()) + 1, int(stock.max()) + 1), (base, base))
        self.assertEqual(a.decode_positions, [[base + step] * 3 for step in range(len(a.ids) - 1)])
        # The same steps one at a time with the cache, against every step re-read from the whole sequence.
        plain = self.lm.text(inputs_embeds=full.embeds, position_ids=full.pos, use_cache=False, return_dict=True)
        cached = self.lm.text(inputs_embeds=full.embeds, position_ids=full.pos, use_cache=True, return_dict=True)
        self.assertTrue(torch.equal(cached.last_hidden_state, plain.last_hidden_state))
        sequence, positions, cache, gaps = full.embeds, full.pos, cached.past_key_values, []
        for step, want in enumerate(a.ids[1:], 1):
            embeds = self.lm.vl.get_input_embeddings()(torch.tensor([[a.ids[step - 1]]], device=self.host.device))
            place = torch.full((3, 1, 1), base + step - 1, dtype=torch.long, device=self.host.device)
            step_hidden = self.lm.text(inputs_embeds=embeds, position_ids=place, past_key_values=cache, use_cache=True,
                                       cache_position=torch.tensor([full.embeds.size(1) + step - 1], device=self.host.device),
                                       return_dict=True).last_hidden_state[:, -1:]
            sequence, positions = torch.cat([sequence, embeds], 1), torch.cat([positions, place], 2)
            hidden = self.lm.text(inputs_embeds=sequence, position_ids=positions, use_cache=False,
                                  return_dict=True).last_hidden_state[:, -1:]
            # The library's own decode reads the cache one token at a time, which rounds differently
            # from reading the whole sequence again; both must name the same next token.
            whole, stepwise = self.host.model.lm_head(hidden)[0, 0], self.host.model.lm_head(step_hidden)[0, 0]
            gaps.append(dict(hidden_abs=gap(step_hidden, hidden),
                             hidden_relative=float((step_hidden.float() - hidden.float()).abs().max() / hidden.float().abs().max()),
                             logits=gap(stepwise, whole), token_equal=int(whole.argmax()) == int(stepwise.argmax())))
            self.assertEqual(int(stepwise.argmax()), want)
        self.numbers["decode"] = dict(full_ids=a.ids, sparse_ids=b.ids, first_decode_position=base,
                                      cached_step_vs_whole_sequence=gaps,
                                      sparse_yes_no_logprob=b.scores.tolist(), full_yes_no_logprob=a.scores.tolist())

    def test_10_vision_split(self):
        self.numbers["vision_split"] = self.host.vit_split_check(self.px["ref"], self.px["qry"])
        configs = [self.host.model.config, self.host.vi.config, self.lm.text.config]
        self.assertEqual([config._attn_implementation for config in configs], ["sdpa"] * 3)

    def test_11_timing(self):
        def timed(function, repeats=5):
            function()
            torch.cuda.synchronize(), torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(repeats):
                function()
            torch.cuda.synchronize()
            return dict(seconds=round((time.perf_counter() - start) / repeats, 4),
                        peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
        batch = self.batch("binary")
        packed, _ = self.pack("binary")
        prediction = torch.tensor([packed.pred_row], device=self.host.device)
        block = EdgeBlock(LAYERS, prediction, packed.query_rows[:4])
        answer = self.lm.answer(packed, 32, candidates=[YES, NO])
        target = answer.candidates[int(answer.scores.argmax())]
        timing = {
            "stock_sequence_forward": timed(lambda: self.host.stock_first_logits(batch, sequence=True)),
            "stock_last_row_forward": timed(lambda: self.host.stock_first_logits(batch)),
            "vision_one_image": timed(lambda: self.host.features(*self.px["qry"])),
            "packed_answer_binary": timed(lambda: self.lm.answer(packed, 32, candidates=[YES, NO])),
            "tap_attention_prediction_row": timed(lambda: self.lm.attention(packed, [packed.pred_row])),
            "surgical_block_answer": timed(lambda: self.lm.answer(packed, 32, block, [YES, NO])),
            "recompute_block_answer": timed(lambda: self.lm.answer(packed, 32, replace(block, recompute=True), [YES, NO])),
        }
        for mode in ("plain", "checkpoint", "math"):
            try:
                timing[f"grad_x_act_{mode}"] = timed(lambda: self.lm.grad_x_act(packed, target, mode, [YES, NO]), repeats=2)
            except torch.cuda.OutOfMemoryError:
                timing[f"grad_x_act_{mode}"] = dict(oom=True)
                torch.cuda.empty_cache()
        write_json(self.out / "timing.json", timing)
        self.numbers["timing"] = timing


if __name__ == "__main__":
    unittest.main()
