from types import SimpleNamespace
import unittest

import torch
from torch import nn
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

from lt.host import Host
import position
import position_extra as extra


def expected_order(count, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(4096):
        p = torch.randperm(count, generator=g)
        if all(i != j for i, j in enumerate(p.tolist())):
            return p
    raise AssertionError("no derangement")


class FixedPositionTests(unittest.TestCase):
    def test_derangement_no_fixed_slot(self):
        for n in (2, 16, 64, 256):
            for seed in (0, 42, 105, 2027):
                first = extra._permutation(torch.arange(n), seed)
                self.assertEqual(sorted(first.tolist()), list(range(n)))
                self.assertFalse((first == torch.arange(n)).any())
                self.assertTrue(torch.equal(first, expected_order(n, seed)))
        with self.assertRaises(ValueError):
            extra._permutation(torch.arange(4), 42, labels=torch.tensor([0,0,0,1]))


    def setUp(self):
        self.indices = torch.arange(256)
        self.start = 4
        self.end = self.start + len(self.indices)
        self.positions = torch.arange(self.end + 7).repeat(3, 1)
        self.positions[:, self.start:self.end] = torch.stack((
            torch.full_like(self.indices, 7),
            7 + self.indices // 16,
            7 + self.indices % 16,
        ))

    def test_fixed_shifts_change_the_promised_span_only(self):
        for mode, first, amount in (
            ("shift", self.start - 1, 2),
            ("shift26", self.start - 1, 26),
            ("text_shift", self.end + 1, 2),
            ("global_shift", 0, 2),
        ):
            with self.subTest(mode=mode):
                expected = self.positions.clone()
                expected[:, first:] += amount
                result = extra.intervene(self.positions, self.start, self.indices, mode)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_scale_and_shuffle_have_identical_grid_multisets(self):
        scaled = extra.intervene(self.positions, self.start, self.indices, "scale")
        shuffled = extra.intervene(self.positions, self.start, self.indices, "scale_shuffle")
        span = slice(self.start, self.end)
        torch.testing.assert_close(shuffled[:, :self.start], self.positions[:, :self.start])
        torch.testing.assert_close(shuffled[:, self.end:], self.positions[:, self.end:])
        torch.testing.assert_close(shuffled[0], self.positions[0])
        self.assertTrue(((scaled[1:, span] != shuffled[1:, span]).any(dim=0)).all())
        left, right = (p[1, span] * 1000 + p[2, span] for p in (scaled, shuffled))
        self.assertFalse(torch.equal(left, right))
        torch.testing.assert_close(left.sort().values, right.sort().values)
        stats = extra.collision_stats(scaled, self.start, len(self.indices))
        self.assertEqual(stats["duplicate"], 112)
        self.assertEqual(stats["shared"], 192)


class FeatureHintTests(unittest.TestCase):
    def setUp(self):
        self.indices = torch.tensor([0, 1, 17, 31, 32])
        rng = torch.Generator().manual_seed(21)
        self.adapted = torch.randn(len(self.indices), 3584, generator=rng).bfloat16()

    def test_p2_retains_the_trained_pilot_weight_interface(self):
        pilot = position.P2()
        with torch.no_grad():
            pilot.projection.weight.normal_(std=0.02)
        formal = extra.P2()
        formal.load_state_dict(pilot.state_dict(), strict=True)
        torch.testing.assert_close(formal(self.adapted, self.indices),
                                   pilot(self.adapted, self.indices), rtol=0, atol=0)
        hint = formal(self.adapted, self.indices, return_hint=True)[1]
        for input_mode in ("constant", "shuffled"):
            control = extra.P2(input_mode)
            control.load_state_dict(pilot.state_dict(), strict=True)
            result = control(self.adapted, self.indices, return_hint=True)[1]
            if input_mode == "constant":
                torch.testing.assert_close(result, result[:1].expand_as(result))
            else:
                permutation = expected_order(len(hint),42)
                torch.testing.assert_close(result, hint[permutation])

    def test_post_fit_controls_and_per_cell_intensity(self):
        head = extra.P2()
        with torch.no_grad():
            head.projection.weight.normal_(std=0.02)
        _, original = head(self.adapted, self.indices, return_hint=True)
        seed = 105
        for mode in ("zero", "shuffled", "mean", "random", "normal"):
            with self.subTest(mode=mode):
                vectors, hint = head(self.adapted, self.indices, output_mode=mode,
                                     seed=seed, return_hint=True)
                self.assertEqual(hint.dtype, torch.float32)
                torch.testing.assert_close(vectors, (self.adapted.float() + hint).bfloat16())
                if mode == "zero":
                    torch.testing.assert_close(vectors, self.adapted, rtol=0, atol=0)
                elif mode == "mean":
                    torch.testing.assert_close(hint, original.mean(0).expand_as(hint))
                elif mode == "shuffled":
                    expected = expected_order(len(hint),seed)
                    torch.testing.assert_close(hint, original[expected])
                elif mode == "random":
                    ratios = extra.hint_ratios(self.adapted, hint)
                    torch.testing.assert_close(ratios, extra.hint_ratios(self.adapted, original))
                    self.assertFalse(torch.equal(hint, original))
                    again = head(self.adapted, self.indices, output_mode=mode,
                                 seed=seed, return_hint=True)[1]
                    torch.testing.assert_close(again, hint, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(hint, original, rtol=0, atol=0)
        half = head(self.adapted, self.indices, strength=0.5, return_hint=True)[1]
        torch.testing.assert_close(half, original * 0.5)

    def test_dynamic_conditions_are_normalized_and_never_wrap(self):
        frequency = extra._frequencies()
        features = extra._dynamic_features(self.indices, frequency, "coords_dynamic", 42)
        locations = position._coordinates(self.indices) / 15
        expected = torch.tensor([2/3, 2/5, 3/8, 0, 1/5])
        torch.testing.assert_close(features[:, 16:18], locations - locations.mean(0))
        torch.testing.assert_close(features[:, 18], expected)
        no_conditions = extra._dynamic_features(self.indices, frequency, "coords", 42)
        torch.testing.assert_close(features[:, :16], no_conditions[:, :16])
        self.assertEqual(no_conditions[:, 16:].count_nonzero().item(), 0)
        shuffled = extra._dynamic_features(self.indices, frequency, "shuffled_dynamic", 42)
        permutation = expected_order(len(features),42)
        torch.testing.assert_close(shuffled[:, :16], features[:, :16])
        torch.testing.assert_close(shuffled[:, 16:], features[permutation, 16:])
        full = torch.arange(256)
        torch.testing.assert_close(extra._conditions(full, position._coordinates(full))[:, -1],
                                   torch.ones(len(full)))

    def test_p3_controls_share_parameters_and_can_learn(self):
        head = extra.P3()
        control = extra.P3("coords")
        control.load_state_dict(head.state_dict(), strict=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result, hint = head(self.adapted, self.indices, return_hint=True)
        torch.testing.assert_close(result, self.adapted, rtol=0, atol=0)
        self.assertEqual(hint.dtype, torch.float32)
        result.float().square().mean().backward()
        self.assertGreater(head.network[-1].weight.grad.norm().item(), 0)
        with torch.no_grad():
            head.network[-1].weight.normal_(std=0.03)
        control.load_state_dict(head.state_dict(), strict=True)
        regular = head(self.adapted, self.indices, return_hint=True)[1]
        shuffled = head(self.adapted, self.indices, return_hint=True, shuffle_conditions=True)[1]
        fixed = control(self.adapted, self.indices, return_hint=True)[1]
        self.assertFalse(torch.equal(regular, shuffled))
        self.assertFalse(torch.equal(regular, fixed))


class RotaryPositionTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(413)
            config = Qwen2_5_VLConfig(
                hidden_size=32, intermediate_size=48, vocab_size=19,
                num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
                pad_token_id=0, attn_implementation="sdpa",
                initializer_range=0.12, rope_theta=100,
                rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
            )
            self.host = Host.__new__(Host)
            self.host.device = torch.device("cpu")
            self.host.lm = Qwen2_5_VLModel(config).requires_grad_(False).eval()
            self.host.model = SimpleNamespace(lm_head=nn.Linear(32, config.vocab_size, bias=False)
                                              .requires_grad_(False).eval())
            self.embeddings = torch.randn(14, config.hidden_size)
        self.indices = torch.tensor([16, 34, 51, 78, 255])
        self.start = 5
        end = self.start + len(self.indices)
        self.positions = torch.arange(len(self.embeddings)).repeat(3, 1)
        self.positions[0, self.start:end] = 7
        self.positions[1:, self.start:end] = 7 + position._coordinates(self.indices).T

    def logits(self, positions):
        return self.host.logits([(self.embeddings, positions, None, None)])[0]

    def test_zero_and_integer_offsets_replay_frozen_original_sdpa(self):
        rotary = self.host.lm.rotary_emb
        native = rotary.forward
        baseline = self.logits(self.positions)
        offsets = torch.tensor([[2., -1.], [-1., 2.], [1., 0.], [0., 1.], [-2., -2.]])
        integer = self.positions.clone()
        integer[1:, self.start:self.start + len(self.indices)] += offsets.long().T
        expected = self.logits(integer)
        observed = []
        attention = self.host.lm.layers[0].self_attn
        handle = attention.register_forward_pre_hook(
            lambda _, args, kwargs: observed.append((kwargs["cache_position"], kwargs["attention_mask"])),
            with_kwargs=True,
        )
        try:
            with extra.differentiable_rope(self.host.lm):
                zero = extra.with_offsets(self.positions, self.start, torch.zeros_like(offsets))
                shifted = extra.with_offsets(self.positions, self.start, offsets)
                torch.testing.assert_close(self.logits(zero), baseline, rtol=0, atol=0)
                torch.testing.assert_close(self.logits(shifted), expected, rtol=0, atol=0)
                torch.testing.assert_close(shifted, integer.float(), rtol=0, atol=0)
        finally:
            handle.remove()
        self.assertEqual(rotary.forward, native)
        for cache_position, mask in observed:
            torch.testing.assert_close(cache_position, torch.arange(len(self.embeddings)))
            self.assertIsNone(mask)
        self.assertGreater((baseline - expected).abs().max().item(), 1e-6)

    def test_offset_gradient_matches_small_fp32_finite_difference(self):
        with extra.differentiable_rope(self.host.lm):
            offsets = torch.full((len(self.indices), 2), 0.3, requires_grad=True)

            def objective(values):
                positions = extra.with_offsets(self.positions, self.start, values)
                return self.logits(positions)[3]

            grad, = torch.autograd.grad(objective(offsets), offsets)
            self.assertTrue(torch.isfinite(grad).all())
            axis = grad.abs().flatten().argmax()
            perturbation = torch.zeros_like(grad)
            epsilon = 0.002
            perturbation.flatten()[axis] = epsilon
            plus = objective(offsets.detach() + perturbation)
            minus = objective(offsets.detach() - perturbation)
            finite_difference = (plus - minus) / (2 * epsilon)
            analytic = grad.flatten()[axis]
            self.assertGreater(analytic.abs().item(), 1e-6)
            print(f"FP32 position derivative analytic={analytic.item():.9g} "
                  f"central_difference={finite_difference.item():.9g} epsilon={epsilon}")
            torch.testing.assert_close(analytic, finite_difference, rtol=0.03, atol=2e-5)

    def test_p4_trainable_controls_preserve_phase_support(self):
        for input_mode in ("coords_dynamic", "coords", "global"):
            with self.subTest(input_mode=input_mode), extra.differentiable_rope(self.host.lm):
                head = extra.P4(input_mode)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    offsets = head(self.indices)
                self.assertEqual(offsets.dtype, torch.float32)
                self.assertEqual(offsets.count_nonzero().item(), 0)
                shifted = extra.with_offsets(self.positions, self.start, offsets)
                self.logits(shifted)[3].backward()
                target = head.offset if input_mode == "global" else head.network[-1].weight
                self.assertTrue(torch.isfinite(target.grad).all())
                self.assertGreater(target.grad.abs().max().item(), 1e-6)
                with torch.no_grad():
                    parameter = head.offset if input_mode == "global" else head.network[-1].bias
                    parameter.copy_(torch.tensor([3., -3.]))
                learned = head(self.indices)
                self.assertTrue((learned.abs() < 2).all())
                if input_mode == "global":
                    torch.testing.assert_close(learned, learned[:1].expand_as(learned))
        self.assertTrue(all(p.grad is None for p in self.host.lm.parameters()))
