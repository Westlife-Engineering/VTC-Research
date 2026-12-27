"""R13: change only the random normal-reference identities of four R03 arms."""

from copy import copy
from types import SimpleNamespace

from control import digest
import reduced
from refs import plan


SEED = 314159
CHECK_SEED = 42
_PARENT = [f"{base}_random_{cap}" for cap in (8, 16) for base in ("ag", "merger")]
ARMS = [f"{arm}_s{SEED}" for arm in _PARENT]
CHECKS = [f"{arm}_s{CHECK_SEED}" for arm in _PARENT]
SPECS = {f"{arm}_s{seed}": (seed, arm)
         for seed in (SEED, CHECK_SEED) for arm in _PARENT}


def config():
    """Same D01/R00 receipt and deployment assets as R03, plus reference-only seeds."""
    return dict(reduced.config(), reference_seed=SEED, check_seed=CHECK_SEED)


def needs(arm):
    return reduced.needs(SPECS[arm][1])


class _Builder:
    """Two private views of one verified product. No change to D01 or reduced.SPECS."""

    @classmethod
    def open(cls, name, pin):
        return cls(reduced._Builder.open(name, pin))

    def __init__(self, original):
        # The R03 builder has already checked IDs in original bank order, the
        # per-product receipt, LOO pair tensor and its full-bank reconstruction.
        self.orders = {seed: plan(original.pairs, original.ids, "random", seed=seed).tolist()
                       for seed in (CHECK_SEED, SEED)}
        assert self.orders[CHECK_SEED] == original.plan["methods"]["random"]["order"]
        self.hashes = {seed: digest(order) for seed, order in self.orders.items()}

        # Physical caches in reduced._Builder are keyed by the sorted selected
        # indices (and base for hosts). Distinct orders can have identical sets.
        replica = copy(original)
        replica.plan = dict(original.plan, methods={"random": {"order": self.orders[SEED]}})
        self._views = {CHECK_SEED: original, SEED: replica}

    def host(self, arm):
        seed, parent = SPECS[arm]
        return self._views[seed].host(parent)


def preload(name, arm, *, pin=True):
    """Standalone timing host. No quality cache, reference plan or LOO pairs retained."""
    needs(arm)
    return _Builder.open(name, pin).host(arm)


def pick(f, arm, k=192):
    """Reuse R03 routing on a private product builder and a query-local search cache."""
    seed, _ = SPECS[arm]
    if not hasattr(f.bank, "_replica_builder"):
        f.bank._replica_builder = _Builder.open(f.bank.name, f.bank.pinned)
    builder = f.bank._replica_builder
    if not hasattr(f, "_replica_fields"):
        # Pass only this prompt and the product-local builder into reduced.pick.
        # Never give it f.saved or an R03 cache from another arm or query.
        f._replica_fields = {}
    # One per query AND routing family. The first independent computation of
    # each map owns its own evidence, including when ag and merger agree.
    family = reduced.SPECS[SPECS[arm][1]].base
    if family not in f._replica_fields:
        f._replica_fields[family] = SimpleNamespace(p=f.p, bank=SimpleNamespace(_reduced_builder=builder))
    order, info = reduced.pick(f._replica_fields[family], arm, k)
    return order, dict(info, reference_seed=seed, reference_order_sha=builder.hashes[seed])


def audit(root, frozen):
    from replica_verify import audit as verify
    return verify(root, frozen)
