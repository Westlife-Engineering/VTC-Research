"""Matched S0 training from verified BF16 cache entries, without loading the host."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import math

import torch

from .capture import CachedView, TRAIN_GRID
from .head import S0Head, mask_loss
from .manifest import ELIGIBLE, Manifest, check_training_subset, hash_order, nested_samples, training_strata


Cache = Callable[[str], CachedView]


@dataclass(frozen=True)
class Recipe:
    seed: int = 42
    batch_size: int = 8
    epochs: int = 5
    smoke_steps: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    positive_cap: float = 20.0

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for value in (self.batch_size, self.epochs, self.smoke_steps)
        ) or type(self.seed) is not int:
            raise ValueError("invalid S0 step recipe")
        if (
            self.smoke_steps > 100
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
            or not math.isfinite(self.positive_cap)
            or self.positive_cap <= 0
        ):
            raise ValueError("invalid S0 optimization recipe")


@dataclass(frozen=True)
class TrainingPlan:
    sample_ids: tuple[str, ...]
    batches: tuple[tuple[str, ...], ...]
    weight_ids: tuple[str, ...]
    recipe: Recipe


def _epoch_batches(ids: tuple[str, ...], epoch: int, recipe: Recipe):
    order = sorted(ids, key=lambda key: hash_order(recipe.seed, f"epoch-{epoch}", key))
    return [
        tuple(order[start : start + recipe.batch_size])
        for start in range(0, len(order), recipe.batch_size)
    ]


def smoke_plan(manifest: Manifest, *, recipe: Recipe = Recipe(), size: int = 128) -> TrainingPlan:
    samples = nested_samples(manifest, (size,), seed=recipe.seed)[size]
    per_epoch = math.ceil(size / recipe.batch_size)
    epochs = math.ceil(recipe.smoke_steps / per_epoch)
    sequence = [batch for epoch in range(epochs) for batch in _epoch_batches(samples, epoch, recipe)]
    return TrainingPlan(samples, tuple(sequence[: recipe.smoke_steps]), samples, recipe)


def learning_plans(
    manifest: Manifest, *, recipe: Recipe = Recipe(), sizes: tuple[int, int] = (512, 1024)
) -> dict[str, TrainingPlan]:
    if len(sizes) != 2:
        raise ValueError("the learning comparison needs two nested sample sizes")
    sets = nested_samples(manifest, sizes, seed=recipe.seed)
    small, large = (sets[size] for size in sizes)
    small_batches, large_batches = (
        tuple(batch for epoch in range(recipe.epochs) for batch in _epoch_batches(ids, epoch, recipe))
        for ids in (small, large)
    )
    # The small arm must never gain supervision from labels outside its own samples.
    return {
        "small": TrainingPlan(small, small_batches, small, recipe),
        "large": TrainingPlan(large, large_batches, small, recipe),
        "large-equal-steps": TrainingPlan(large, large_batches[: len(small_batches)], small, recipe),
    }


def small_only_plan(manifest: Manifest, *, recipe: Recipe = Recipe(), size: int = 512) -> TrainingPlan:
    """Predeclare the fallback when the 1,024-view arm cannot be populated."""
    samples = nested_samples(manifest, (size,), seed=recipe.seed)[size]
    batches = tuple(batch for epoch in range(recipe.epochs) for batch in _epoch_batches(samples, epoch, recipe))
    return TrainingPlan(samples, batches, samples, recipe)


def _view(manifest: Manifest, load: Cache, view_id: str, *, check_rows: bool):
    expected = manifest.require(view_id, "train")
    cached = load(view_id)
    if not isinstance(cached, CachedView):
        raise ValueError(f"expected validated cache entry for {view_id!r}")
    cached.validate(expected, TRAIN_GRID, check_rows=check_rows)
    return cached


@dataclass(frozen=True)
class FrequencyWeight:
    view_ids: tuple[str, ...]
    positive: int
    negative: int
    weight: float


def _valid_schedule(manifest: Manifest, plan: TrainingPlan):
    samples, weights = set(plan.sample_ids), set(plan.weight_ids)
    if (
        not samples
        or not weights
        or len(samples) != len(plan.sample_ids)
        or len(weights) != len(plan.weight_ids)
        or not weights.issubset(samples)
        or not plan.batches
        or any(
            not batch or len(batch) > plan.recipe.batch_size or len(set(batch)) != len(batch)
            for batch in plan.batches
        )
        or {key for batch in plan.batches for key in batch} != samples
    ):
        raise ValueError("S0 training schedule or weighting reference differs from its registered samples")
    check_training_subset(manifest, plan.sample_ids, training_strata(manifest, seed=plan.recipe.seed))


def _weight(keys, positive: int, recipe: Recipe) -> FrequencyWeight:
    negative = len(keys) * TRAIN_GRID.n - positive
    if not positive or not negative:
        raise ValueError("positive weighting requires both positive and negative training cells")
    return FrequencyWeight(keys, positive, negative, min(recipe.positive_cap, negative / positive))


def frequency_weight(manifest: Manifest, load: Cache, plan: TrainingPlan) -> FrequencyWeight:
    """Compute the weight solely from the pre-registered reference subset."""
    _valid_schedule(manifest, plan)
    positive = sum(
        int(torch.count_nonzero(_view(manifest, load, key, check_rows=False).coverage))
        for key in plan.weight_ids
    )
    return _weight(plan.weight_ids, positive, plan.recipe)


@dataclass(frozen=True)
class StratumCounts:
    category: str
    visibility: str
    views: int
    groups: int
    positive: int
    negative: int


@dataclass(frozen=True)
class TrainingCensus:
    view_ids: tuple[str, ...]
    groups: int
    positive: int
    negative: int
    strata: tuple[StratumCounts, ...]
    visibility_absent: tuple[str, ...]
    weight: FrequencyWeight


def training_census(manifest: Manifest, load: Cache, plan: TrainingPlan) -> TrainingCensus:
    """Check positive and negative support for this arm's actual full batch schedule."""
    _valid_schedule(manifest, plan)
    strata = defaultdict(list)
    reference = set(plan.weight_ids)
    positive = reference_positive = 0
    for key in plan.sample_ids:
        view = manifest.require(key, "train")
        count = int(torch.count_nonzero(_view(manifest, load, key, check_rows=False).coverage))
        strata[view.category, view.visibility].append((manifest.groups[key], count))
        positive += count
        if key in reference:
            reference_positive += count
    negative = len(plan.sample_ids) * TRAIN_GRID.n - positive
    if not positive or not negative:
        raise ValueError("the actual training arm must contain both positive and negative cells")
    distribution = []
    for (category, state), rows in sorted(strata.items()):
        p = sum(count for _, count in rows)
        groups = len({group for group, _ in rows})
        distribution.append(StratumCounts(category, state, len(rows), groups, p, len(rows) * TRAIN_GRID.n - p))
    states = {entry.visibility for entry in distribution}
    return TrainingCensus(
        plan.sample_ids, len({manifest.groups[key] for key in plan.sample_ids}), positive, negative,
        tuple(distribution), tuple(state for state in ELIGIBLE if state not in states),
        _weight(plan.weight_ids, reference_positive, plan.recipe),
    )


@dataclass
class FitResult:
    head: S0Head
    sample_ids: tuple[str, ...]
    batches: tuple[tuple[str, ...], ...]
    weight: FrequencyWeight
    step_losses: tuple[float, ...]
    soft: bool


def fit(
    manifest: Manifest,
    load: Cache,
    plan: TrainingPlan,
    weight: FrequencyWeight,
    kind: str,
    *,
    device: torch.device,
    soft: bool = False,
    resume: dict | None = None,
    on_step: Callable[[dict], None] | None = None,
    stop_at: int | None = None,
    census: TrainingCensus | None = None,
) -> FitResult:
    """Train one head from scratch and return its last step with an auditable schedule."""
    recipe = plan.recipe
    if census is None:
        census = training_census(manifest, load, plan)
    else:
        _valid_schedule(manifest, plan)
    if (
        census.view_ids != plan.sample_ids
        or census.positive <= 0
        or census.negative <= 0
        or census.weight != weight
        or weight.view_ids != plan.weight_ids
    ):
        raise ValueError("positive weight or census disagrees with this training arm")

    with torch.random.fork_rng(devices=[]):
        # Seed the CPU generator only. Moving the initialized head needs no RNG.
        torch.random.default_generator.manual_seed(recipe.seed)
        head = S0Head(kind)
    head = head.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay
    )

    limit = len(plan.batches) if stop_at is None else stop_at
    if type(limit) is not int or not 1 <= limit <= len(plan.batches):
        raise ValueError("stop step must be inside the frozen training schedule")
    step_losses, verified = [], set()
    if resume is not None:
        if set(resume) != {"losses", "head", "optimizer"}:
            raise ValueError("unrecognized training state")
        step_losses = list(resume["losses"])
        if not 0 < len(step_losses) < limit or not all(map(math.isfinite, step_losses)):
            raise ValueError("checkpoint step is outside the remaining training schedule")
        head.load_state_dict(resume["head"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        for group in optimizer.param_groups:
            if group["lr"] != recipe.learning_rate or group["weight_decay"] != recipe.weight_decay:
                raise ValueError("checkpoint optimizer settings disagree with the recipe")
        if any(not torch.isfinite(p).all() for p in head.parameters()):
            raise ValueError("nonfinite checkpoint parameters")

    prior = len(step_losses)
    for step, ids in enumerate(plan.batches[prior:limit], start=prior + 1):
        records = [
            _view(manifest, load, key, check_rows=key not in verified) for key in ids
        ]
        verified.update(ids)
        rows = torch.stack([record.rows for record in records]).to(device)
        coverage = torch.stack([record.coverage for record in records]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = mask_loss(head(rows, TRAIN_GRID), coverage, weight.weight, soft=soft)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite S0 loss at step {step}")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
            raise ValueError(f"nonfinite or missing S0 gradient at step {step}")
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in head.parameters()):
            raise ValueError(f"nonfinite S0 parameters after step {step}")
        step_losses.append(loss.detach().item())
        if on_step is not None:
            on_step(dict(losses=list(step_losses), head=head.state_dict(), optimizer=optimizer.state_dict()))

    return FitResult(head.eval(), plan.sample_ids, plan.batches, weight, tuple(step_losses), soft)
