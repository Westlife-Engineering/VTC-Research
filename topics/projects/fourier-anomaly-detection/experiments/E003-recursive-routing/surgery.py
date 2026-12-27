"""E003 top-down interventions on two frozen gates, with no access to sample IDs."""

import torch

from bank.policy import LOW_FIXED, LOW_LINEAR, SIDE, UP_RANK, UP_BASE, policy, carried
from bank.router import MERGER_BLOCK
from frontend import FULL_GRID, P61, MERGER, Product, Fields
from route_arms import needs as parent_needs, row_signature
import tracks


INTERVENTIONS = ("identity", "rd_fo", "rd_lr", "rd", "rc", "local", "schedule",
                 "coverage", "residual", "both")
SPECS = {f"{prefix}_{cut}": (parent, cut)
         for prefix, parent in (("sp", P61), ("sm", MERGER))
         for cut in INTERVENTIONS}
ARMS = tuple(SPECS)
COLLAPSE = ("rc", "coverage", "residual", "both")
NO_NEIGHBORS = ("residual", "both")


def needs(arm):
    parent, cut = SPECS[arm]
    taps, fields = parent_needs(parent)
    if cut == "local":
        fields = tuple(key for key in fields if key != "window3")
    return taps, fields


def _changes(cut, action):
    # None denotes the pair of U tracks. Any U override must apply to both.
    opts = {}
    if (cut in NO_NEIGHBORS or cut == "rd"
            or (cut == "rd_fo" and action == LOW_FIXED)
            or (cut == "rd_lr" and action == LOW_LINEAR)):
        opts["residual_distance"] = False
    if cut == "rc" or cut in NO_NEIGHBORS:
        opts["residual_cover"] = False
    if cut in ("coverage", "both"):
        opts["schedule"] = "off"
    elif cut == "schedule" and action == LOW_LINEAR:
        opts["schedule"] = "fixed"
    return opts


def _run(f, arm, k, *, inspect):
    parent, cut = SPECS[arm]
    if f.p.shape != FULL_GRID or k not in (72, 192):
        raise ValueError("surgery requires a 24x24 grid and k=72 or 192")
    maps = f.maps if parent == P61 else f.a.cpu().numpy()[None, :]
    branch, action, signals = policy(maps, f.bank.stats[parent], k)
    opts = _changes(cut, action)
    actions = (UP_RANK, UP_BASE) if action is None else (action,)
    plans = {a: tracks._settings(a, None, opts.get("schedule"), opts.get("residual_distance"),
                                 opts.get("residual_cover")) for a in actions}
    collapsed = branch == "U" and cut in COLLAPSE
    if branch == "U":
        # Same inputs, weights, switches, schedule and deterministic tie rule.
        assert (plans[UP_RANK] == plans[UP_BASE]) == collapsed
        if collapsed:
            assert carried(4, k) > 0
            action = UP_RANK

    local = action == SIDE and cut != "local"
    reads = 0

    def residual():
        nonlocal reads
        reads += 1
        return f.residual

    order, info = tracks.select(action, k, f.gram, f.local if local else maps[0], residual, **opts)
    assert reads == int(any(p.residual_distance or p.residual_cover for p in plans.values()))
    if collapsed:
        # Logical prefix disagreement is known analytically. No second prefix ran.
        info["x"] = 0
    dual = len(info["tracks"]) == 2
    assert dual == (branch == "U" and not collapsed)
    assert sum(info["tracks"].values()) == info["steps"] == k + (carried(178, k) if dual else 0)
    winner = plans[info["action"]]
    info.update(base=parent, intervention=cut, branch=branch, signals=signals, dual=dual,
                collapsed=collapsed, local_used=local, residual_used=bool(reads),
                **winner._asdict())
    if inspect:
        info["maps_sha"] = row_signature(maps)
    return order, info


def pick(f, arm, k=192):
    """Quality worker. Fields may share exact per-image intermediates across arms."""
    return _run(f, arm, k, inspect=True)


class _NoNeighbors(Fields):
    """Same merger maximum as bank.router._similarities, without distance chunks."""

    @property
    def a(self):
        if "a" not in self.saved:
            query = self.query
            best = query.new_full((len(query),), -torch.inf)
            for ref in self.normal.split(MERGER_BLOCK):
                best = torch.maximum(best, (query @ ref.T).amax(1))
            self.saved["a"] = 1.0 - best.clamp(-1, 1)
        return self.saved["a"]

    @property
    def indices(self):
        raise AssertionError("neighbor lookup on a residual-free path")


class _Host:
    def __init__(self, product, arm):
        parent, cut = SPECS[arm]
        self.arm = arm
        self.fields = _NoNeighbors if cut in NO_NEIGHBORS else Fields
        self.raw = {key: product.raw[key] for key in needs(arm)[1]}
        fitted = product.stats[parent]
        self.stats = {parent: fitted}
        tensors = {key: t.nbytes for key, t in self.raw.items()}
        auxiliary = sum(x.nbytes for pair in fitted.values() for x in pair)
        self.resident_bytes = sum(tensors.values()) + auxiliary
        self.metadata = dict(base=parent, intervention=cut, tensors=tensors,
                             tensor_bytes=sum(tensors.values()), statistic_bytes=auxiliary,
                             resident_bytes=self.resident_bytes, source=product.source_sha,
                             normal=product.normal_sha, references=product.n,
                             pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192):
        """Fresh per-request signals. No quality cache, audit replay or hash work."""
        field = self.fields(p, self)
        order, info = _run(field, self.arm, k, inspect=False)
        required = set(self.raw)
        if not info["local_used"]:
            required.discard("window3")
        assert field.loaded == required
        assert field.transferred == sum(self.raw[key].nbytes for key in required)
        assert info["residual_used"] == ("nn" in field.saved) == (field._residual is not None)
        assert info["local_used"] == (field._local is not None)
        info["bank_bytes"] = field.transferred
        return order, info


def bind(shared, arm):
    """Expose just this arm's tensors and statistics from the timing process's Product."""
    host = _Host(shared, arm)
    assert host.metadata["pinned"]
    return host


def preload(name, arm, *, pin=True):
    """Standalone equivalent for an isolated arm or a CPU-only bank audit."""
    host = _Host(Product(name, needs(arm)[1], pin=pin), arm)
    assert not pin or host.metadata["pinned"]
    return host
