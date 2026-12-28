"""X4. Cross the reference used in the prompt, the wide selection, and the full E1 map."""
from __future__ import annotations

from .pixel_mirror import PixelMirrorHost, VERSION as PIXEL_VERSION
from .routes import Routes


VERSION = "reference-factor-v1"
POLICIES = tuple(f"{i:03b}" for i in range(8))
ROLES = ("language", "selection", "map")


def validate(c):
    """Call before wrapping the worker. X4 has no training or cache creation path."""
    if not (c.get("reference_factor") in POLICIES and c["action"] == "eval"
            and c["side"] == 448 and c["taps"] == [16] and c["slots"] == [0]
            and c["ref_k"] == [16] and c["k"] == 64 and c["routes"] == ["wide"]
            and c.get("feature") == "map" and c.get("control", "aligned") == "aligned"
            and c["require_cache"] and c["panels"] == ["dev1", "dev2"]
            and c["fields"] == ["vis", "type", "loc", "binding"] and c.get("micro_eval", 4) == 4
            and not any(c.get(k) for k in ("pixel_mirror", "resolution", "pool", "mass_base", "bridge",
                                            "prefix_distance", "spatial", "scan_order", "route_k",
                                            "context_source", "context_control", "content_control",
                                            "exchange_labels", "distractors"))):
        raise ValueError("X4 requires a single frozen wide E1-map evaluation")


class FactorRoutes(Routes):
    """The three bits select exactly one version of the same support per role."""

    def __init__(self, query, native, mirrored, plan):
        if plan not in POLICIES or tuple(query["hw"]) != (16, 16):
            raise ValueError("invalid X4 grid or policy")
        self.plan = plan
        language, selection, evidence = map(int, plan)
        refs = native, mirrored
        super().__init__(query, [refs[language]])
        # Share only when both roles point to exactly the same dense comparison.
        self._selection = Routes(query, [refs[selection]])
        self._map = self._selection if selection == evidence else Routes(query, [refs[evidence]])

    @property
    def selection_wide(self):
        return self._selection.wide

    @property
    def wide(self):
        # add_evidence computes its median, MAD, top two, and values at selected
        # locations from this entire field. Passing the selection scores would leak.
        return self._map.wide

    def route(self, name, k):
        if name != "wide" or k != 64:
            raise ValueError("X4 uses wide K64 only")
        slot = self._selection.route(name, k)
        if "selected_wide" in slot["meta"]:
            raise ValueError("selection path must not prefill map values")
        return slot


class ReferenceFactorHost:
    """Strictly read-only consumer of X2 caches. Use with validate(c) in the eval worker."""

    def __init__(self, host, plan):
        if plan not in POLICIES:
            raise ValueError("X4 requires a three-bit string in language, selection, map order")
        self.host, self.plan = host, plan
        self.native = PixelMirrorHost(host, "identity")
        self.vertical = PixelMirrorHost(host, "ref_v")

    def __getattr__(self, name):
        return getattr(self.host, name)

    @staticmethod
    def _check(row):
        if row.get("role") != "design" or row.get("support_role") != "bank":
            raise ValueError("X4 accepts only held design views with bank supports")

    def trace(self, row):
        self._check(row)
        original, flipped = self.native.trace(row), self.vertical.trace(row)
        a, b = original["reference"], flipped["reference"]
        if (original["query"] != flipped["query"] or a["key"] != b["native_key"]
                or a["key"] == b["key"] or a["axis"] != "identity" or b["axis"] != "v"):
            raise ValueError("invalid X2 source pairing")
        refs = a, b
        roles = {role: refs[int(bit)]["key"] for role, bit in zip(ROLES, self.plan, strict=True)}
        return dict(version=VERSION, pixel_version=PIXEL_VERSION, plan=self.plan, side=448,
                    query=original["query"], native=a, ref_v=b, roles=roles)

    def images(self, row, slots=(0,), *, cache=True, must_hit=True):
        self._check(row)
        if tuple(slots) != (0,) or cache is not True or must_hit is not True:
            raise ValueError("X4 must use the existing native and vertical caches for support zero")
        # Always three reads. There is only one physical support and one prompt slot.
        ref, q = self.native._images(row)
        flipped, _ = self.vertical._images(row)
        query, a, b = [self.native._features(*source, True, True) for source in (q, ref, flipped)]
        return FactorRoutes(query, a, b, self.plan)

    def features(self, *args, **kwargs):
        raise ValueError("X4 requires role-specific cache keys. Use images(row).")
