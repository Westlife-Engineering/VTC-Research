"""Validation of an externally reviewed Real-IAD manifest and deterministic training subsets."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from typing import Iterable

ROLES = frozenset(("train", "bank", "calibration", "design", "confirmation", "held-out"))
ELIGIBLE = ("visible", "normal", "invisible")
DATASET_REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"


def _text(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class View:
    view_id: str
    object_id: str
    category: str
    role: str
    source_sha256: str
    visibility: str
    visibility_evidence: str
    mask_sha256: str | None = None
    related_ids: tuple[str, ...] = ()
    rgb_sha256: str | None = None

    def __post_init__(self):
        fields = (self.view_id, self.object_id, self.category, self.visibility_evidence)
        if not all(_text(value) for value in fields):
            raise ValueError("view IDs, object IDs, categories and evidence must be nonempty")
        if self.role not in ROLES or self.visibility not in (*ELIGIBLE, "excluded"):
            raise ValueError("unknown split role or visibility")
        if not is_digest(self.source_sha256) or (
            self.mask_sha256 is not None and not is_digest(self.mask_sha256)
        ) or (self.rgb_sha256 is not None and not is_digest(self.rgb_sha256)):
            raise ValueError("invalid source or mask SHA-256")
        if self.visibility == "visible" and self.mask_sha256 is None:
            raise ValueError("visible defects require an image-specific mask")
        if (
            type(self.related_ids) is not tuple
            or not all(_text(value) for value in self.related_ids)
            or len(set(self.related_ids)) != len(self.related_ids)
            or self.view_id in self.related_ids
        ):
            raise ValueError("duplicate, malformed or self-referential related view IDs")



def image_identity(view: View):
    if view.rgb_sha256 is not None:
        return "rgb", view.rgb_sha256
    return "source", view.source_sha256


class Manifest:
    """A trusted data adapter must supply verified object, image, and derivation IDs."""

    def __init__(
        self,
        views: Iterable[View],
        *,
        dataset_revision: str,
        training_categories: Iterable[str],
        held_out: Iterable[str],
    ):
        if dataset_revision != DATASET_REVISION:
            raise ValueError("manifest must use the pinned Real-IAD release")
        training, held = tuple(training_categories), tuple(held_out)
        full = (*training, *held)
        if not training or not held or not all(map(_text, full)) or len(set(full)) != len(full):
            raise ValueError("need distinct canonical training and held-out categories")

        entries: dict[str, View] = {}
        objects: dict[str, View] = {}
        images: dict[tuple[str, str], View] = {}
        parent: dict[str, str] = {}

        def root(view_id):
            while parent[view_id] != view_id:
                parent[view_id] = parent[parent[view_id]]
                view_id = parent[view_id]
            return view_id

        def link(view, previous):
            if (view.role, view.category) != (previous.role, previous.category):
                raise ValueError(
                    f"related views cross split roles or categories: {view.view_id}, {previous.view_id}"
                )
            a, b = sorted((root(view.view_id), root(previous.view_id)))
            parent[b] = a

        for view in views:
            if not isinstance(view, View) or view.view_id in entries:
                raise ValueError("invalid or duplicate manifest view")
            if (view.role == "held-out" and view.category not in held) or (
                view.role != "held-out" and view.category not in training
            ):
                raise ValueError(f"view {view.view_id!r} is outside its frozen category partition")
            entries[view.view_id] = view
            parent[view.view_id] = view.view_id
            link(view, objects.setdefault(view.object_id, view))
            keys = {("source", view.source_sha256), image_identity(view)}
            for key in keys:
                prior = images.setdefault(key, view)
                if (
                    key[0] == "source"
                    and prior.rgb_sha256 is not None
                    and view.rgb_sha256 is not None
                    and prior.rgb_sha256 != view.rgb_sha256
                ):
                    raise ValueError(f"conflicting decoded RGB fingerprints for {view.view_id!r}")
                if prior.visibility in ELIGIBLE and view.visibility in ELIGIBLE and (
                    (view.visibility, view.mask_sha256) != (prior.visibility, prior.mask_sha256)
                ):
                    raise ValueError(f"conflicting labels or masks for identical image {view.view_id!r}")
                if prior.visibility == "excluded" and view.visibility in ELIGIBLE:
                    images[key] = view
                link(view, prior)

        for view in entries.values():
            for related in view.related_ids:
                if related not in entries:
                    raise ValueError(f"missing provenance for related view {related!r}")
                link(view, entries[related])
        if {view.category for view in entries.values()} != set(full):
            raise ValueError("the frozen manifest is missing a declared category")

        self.dataset_revision = dataset_revision
        self.training_categories = tuple(sorted(training))
        self.held_out = tuple(sorted(held))
        self.views = MappingProxyType(entries)
        self.groups = MappingProxyType({view_id: root(view_id) for view_id in entries})

    def require(self, view_id: str, role: str):
        view = self.views.get(view_id)
        if view is None or view.role != role or view.visibility not in ELIGIBLE:
            raise ValueError(f"view {view_id!r} is unverified or unavailable for {role!r}")
        return view


def _round_robin(queues: Iterable[Iterable[str]]):
    todo = deque(iter(queue) for queue in queues)
    while todo:
        queue = todo.popleft()
        value = next(queue, None)
        if value is not None:
            yield value
            todo.append(queue)


def hash_order(seed: int, domain: str, text: str) -> tuple[bytes, str]:
    return hashlib.sha256(f"{seed}/{domain}/{text}".encode()).digest(), text


def _representatives(pools: dict[str, list[str]], groups, *, category: str) -> tuple[str, ...]:
    """Use distinct object groups for the first view of each available state."""
    owner = {}

    def assign(state, visited):
        for key in pools[state]:
            group = groups[key]
            if group in visited:
                continue
            visited.add(group)
            previous = owner.get(group)
            if previous is None or assign(previous[0], visited):
                owner[group] = state, key
                return True
        return False

    states = sorted(pools, key=lambda state: (len({groups[key] for key in pools[state]}), state))
    for state in states:
        if not assign(state, set()):
            counts = {label: len({groups[key] for key in pools[label]}) for label in states}
            raise ValueError(f"insufficient independent objects to cover strata in {category!r}: {counts}")
    by_state = {state: key for state, key in owner.values()}
    return tuple(by_state[state] for state in states)


def training_strata(manifest: Manifest, *, seed: int) -> dict[str, dict[str, list[str]]]:
    """Group eligible training views after deterministic decoded-image deduplication."""
    candidates = [
        view for view in manifest.views.values() if view.role == "train" and view.visibility in ELIGIBLE
    ]
    candidates.sort(key=lambda item: hash_order(seed, "view", item.view_id))
    seen = set()
    strata: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for view in candidates:
        identities = {("source", view.source_sha256), image_identity(view)}
        if identities.isdisjoint(seen):
            strata[view.category][view.visibility].append(view.view_id)
        seen.update(identities)
    return strata


def check_training_subset(
    manifest: Manifest, keys: tuple[str, ...], strata: dict[str, dict[str, list[str]]]
):
    available = {(category, state) for category, pools in strata.items() for state in pools}
    views = [manifest.require(key, "train") for key in keys]
    observed = {(view.category, view.visibility) for view in views}
    missing_cats = set(manifest.training_categories) - {category for category, _ in observed}
    states = {state for _, state in observed}
    if missing_cats or available - observed or "visible" not in states or states == {"visible"}:
        raise ValueError(
            f"training subset {len(keys)} needs eligible categories and both "
            f"visible-positive and verified-negative views: missing categories={sorted(missing_cats)}, "
            f"observed visibility={sorted(states)}, missing strata={sorted(available - observed)}"
        )
    if len({image_identity(view) for view in views}) != len(keys) or (
        len({view.source_sha256 for view in views}) != len(keys)
    ):
        raise ValueError("training subset duplicates an image after decoded-image deduplication")
    groups = {manifest.groups[key] for pools in strata.values() for pool in pools.values() for key in pool}
    actual = len({manifest.groups[key] for key in keys})
    if actual != min(len(keys), len(groups)):
        raise ValueError(f"training subset uses {actual} independent objects with {len(groups)} available")


def _balance_states(pools, counts, eligible, *, seed: int, category: str):
    """Pick from the least represented state with an eligible next view."""
    queues = {state: deque(keys) for state, keys in pools.items()}
    order = {state: hash_order(seed, category, state) for state in pools}
    while queues:
        state = min(queues, key=lambda key: (counts[key], order[key]))
        key = queues[state].popleft()
        if not queues[state]:
            del queues[state]
        if eligible(key):
            counts[state] += 1
            yield key


def nested_samples(
    manifest: Manifest, sizes: tuple[int, ...] = (128, 512, 1024), *, seed: int = 42
) -> dict[int, tuple[str, ...]]:
    """Cover each available stratum, then round-robin independent objects before siblings."""
    if (
        not sizes
        or any(type(size) is not int or size < 1 for size in sizes)
        or tuple(sorted(set(sizes))) != sizes
        or type(seed) is not int
    ):
        raise ValueError("training subset sizes must be positive and strictly increasing")
    strata = training_strata(manifest, seed=seed)
    categories = sorted(manifest.training_categories, key=lambda cat: hash_order(seed, "category", cat))
    primary = list(_round_robin(
        _representatives(strata[cat], manifest.groups, category=cat) for cat in categories
    ))
    seen_groups = {manifest.groups[key] for key in primary}
    counts = {cat: Counter() for cat in categories}
    for key in primary:
        view = manifest.views[key]
        counts[view.category][view.visibility] += 1

    def new_group(key):
        group = manifest.groups[key]
        if group in seen_groups:
            return False
        seen_groups.add(group)
        return True

    primary.extend(_round_robin(
        _balance_states(strata[cat], counts[cat], new_group, seed=seed, category=cat)
        for cat in categories
    ))
    used = set(primary)
    remaining = _round_robin(
        _balance_states(strata[cat], counts[cat], lambda key: key not in used, seed=seed, category=cat)
        for cat in categories
    )
    ordered = [*primary, *remaining]
    if len(ordered) < sizes[-1]:
        raise ValueError(f"insufficient unique eligible training images: {len(ordered)}/{sizes[-1]}")
    result = {size: tuple(ordered[:size]) for size in sizes}
    for keys in result.values():
        check_training_subset(manifest, keys, strata)
    return result
