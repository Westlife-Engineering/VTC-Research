"""Role isolation, pairing and determinism of the frozen E002 split on synthetic catalogs."""
from __future__ import annotations

from hashlib import sha256
import unittest

from e002 import split
from e002.config import REALIAD_DATA, hhex, hkey, load_pilot
from e002.questions import DEFECT_LABELS

PILOT = load_pilot()
CAMERAS = ("C1", "C2", "C3", "C4", "C5")
DISCOVERY, RESERVED = PILOT["data"]["discovery_products"], PILOT["data"]["reserved_products"]
TINY = 1024 * 1024 * PILOT["data"]["tiny_fraction_lt"]


def digest(text):
    return sha256(text.encode()).hexdigest()


def view(category, group, camera, code, visibility, *, pixels=None, object_id=None, serial=1, stamp="20231023111538"):
    state = "OK" if code == "OK" else f"NG_{code}"
    name = f"{group}/{category}__{serial:04d}_{state}_{camera}_{stamp}.jpg"
    visible = visibility == "visible"
    return dict(
        view_id=name, object_id=object_id or group, group_id=group, category=category, camera=camera,
        object_defect_code=code, official_view_code=code if visible else "OK", visibility=visibility,
        capture_timestamp=stamp, source_sha256=digest(name + "source"), rgb_sha256=digest(name + "rgb"),
        mask_sha256=digest(name + "mask") if visible else None, mask_pixels=pixels if visible else None,
        image_member=name, mask_member=f"{name[:-4]}.png" if visible else None, role="train",
        visibility_evidence="synthetic", defect_type=DEFECT_LABELS.get(code, "").casefold())


def product(category, normal=12, abnormal=12):
    """All-OK groups plus HS groups whose visible view alternates camera and area bin."""
    rows = []
    for index in range(normal):
        rows += [view(category, f"{category}/OK/S{index:04d}", camera, "OK", "normal") for camera in CAMERAS]
    for index in range(abnormal):
        group = f"{category}/NG/HS/S{index:04d}"
        for camera in CAMERAS:
            on = camera == CAMERAS[index % len(CAMERAS)]
            pixels = None if not on else 500 if index % 2 == 0 else 90000
            rows.append(view(category, group, camera, "HS", "visible" if on else "invisible", pixels=pixels))
    return rows


def catalog(normal=12, abnormal=12):
    rows = []
    for category in DISCOVERY:
        rows += product(category, normal, abnormal)
    for category in RESERVED:
        rows += [view(category, f"{category}/OK/S0001", camera, "OK", "normal") for camera in CAMERAS]
    return rows


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = catalog()
        cls.plan = split.build(cls.rows, PILOT)

    def test_product_order_matches_pilot(self):
        order = split.product_order(sorted({row["category"] for row in self.rows}), PILOT["seed"])
        self.assertEqual(order, DISCOVERY + RESERVED)

    def test_supports_are_the_first_two_all_normal_groups_and_leave_the_pool(self):
        for category in DISCOVERY:
            info = self.plan["per_product"][category]
            groups = sorted({row["group_id"] for row in self.rows if row["category"] == category
                             and row["object_defect_code"] == "OK"}, key=lambda g: hkey(42, "e002-support", g))
            self.assertEqual([info["support"][label]["group_id"] for label in ("R1", "R2")], groups[:2])
            used = {side["group_id"] for pair in info["pairs"] for side in (pair["normal"], pair["visible"])}
            self.assertFalse(used & set(groups[:2]))
            self.assertIsNone(info["missing"])

    def test_reserve_is_one_fifth_of_each_remaining_list(self):
        for category in DISCOVERY:
            info = self.plan["per_product"][category]
            self.assertEqual(info["reserved_count"], {"normal": 2, "abnormal": 2})
            self.assertEqual(info["pool_count"], {"normal": 8, "abnormal": 10})
            reserved = set(info["reserved"]["normal"]) | set(info["reserved"]["abnormal"])
            self.assertFalse(reserved & {side["group_id"] for pair in info["pairs"] for side in (pair["normal"], pair["visible"])})

    def test_pairs_share_a_camera_and_balance_bin_and_camera(self):
        for category in DISCOVERY:
            pairs = self.plan["per_product"][category]["pairs"]
            self.assertEqual(len(pairs), PILOT["data"]["per_product_pair_cap"])
            self.assertEqual(len({pair["visible"]["area_bin"] for pair in pairs}), 2)
            self.assertEqual(len({pair["camera"] for pair in pairs}), 2)
            for pair in pairs:
                self.assertEqual(pair["visible"]["camera"], pair["normal"]["camera"])
                self.assertNotEqual(pair["visible"]["group_id"], pair["normal"]["group_id"])
                self.assertTrue(pair["support"]["R1"] and pair["support"]["R2"])
                support = next(row for row in self.rows if row["view_id"] == pair["support"]["R1"])
                self.assertEqual((support["camera"], support["visibility"]), (pair["camera"], "normal"))
                self.assertEqual(support["group_id"], self.plan["per_product"][category]["support"]["R1"]["group_id"])

    def test_tiny_threshold(self):
        self.assertEqual(split.area_bin(dict(view_id="a", visibility="visible", mask_pixels=int(TINY)), 0.0025), "tiny")
        self.assertEqual(split.area_bin(dict(view_id="a", visibility="visible", mask_pixels=int(TINY) + 1), 0.0025), "larger")
        with self.assertRaises(ValueError):
            split.area_bin(dict(view_id="a", visibility="visible", mask_pixels=0), 0.0025)

    def test_candidate_is_the_first_by_the_view_hash(self):
        rows = [view("toy", "toy/NG/HS/S0002", "C1", "HS", "visible", pixels=500, serial=1),
                view("toy", "toy/NG/HS/S0002", "C1", "HS", "visible", pixels=900, serial=2),
                view("toy", "toy/NG/HS/S0002", "C1", "HS", "invisible", serial=3)]
        first = min(rows[:2], key=lambda row: hkey(42, "e002-view", row["view_id"]))
        self.assertEqual(split.candidates(rows, "visible", 0.0025, 42, frozenset())[0]["view_id"], first["view_id"])
        rest = [row for row in rows[:2] if row is not first]
        again = split.candidates(rows, "visible", 0.0025, 42, frozenset({first["view_id"]}))
        self.assertEqual([row["view_id"] for row in again], [rest[0]["view_id"]])
        self.assertEqual(again[0]["area_bin"], "tiny")

    def test_excluded_views_are_hard_filtered_before_roles(self):
        plan = split.build(self.rows, PILOT)
        victim = plan["per_product"][DISCOVERY[0]]["pairs"][0]["visible"]["view_id"]
        other = split.build(self.rows, PILOT, frozenset({victim}))
        shown = {side["view_id"] for pair in split.pairs_of(other) for side in (pair["normal"], pair["visible"])}
        self.assertNotIn(victim, shown)
        for category in DISCOVERY[1:]:
            self.assertEqual(other["per_product"][category], plan["per_product"][category])
        self.assertEqual(other["per_product"][DISCOVERY[0]]["support"], plan["per_product"][DISCOVERY[0]]["support"])

    def test_mixed_and_broken_groups_are_rejected_with_reasons(self):
        rows = product("toy", 4, 4)
        mixed = view("toy", "toy/NG/HS/S0000", "C1", "OK", "normal")
        broken = view("toy", "toy/OK/S0009", "C3", "OK", "normal")
        info = split.plan_category(rows + [mixed, broken], PILOT["data"], 42)
        self.assertIn("mixed", info["rejected_groups"]["toy/NG/HS/S0000"])
        self.assertEqual(info["rejected_groups"]["toy/OK/S0009"], ["cameras:toy/OK/S0009"])
        shown = {side["group_id"] for pair in info["pairs"] for side in (pair["normal"], pair["visible"])}
        self.assertFalse(shown & {"toy/NG/HS/S0000", "toy/OK/S0009"})

    def test_missing_support_is_reported(self):
        rows = [row for row in product("toy", 4, 3) if row["group_id"] != "toy/OK/S0001"]
        three = split.plan_category(rows, PILOT["data"], 42)
        expected = sorted(["toy/OK/S0000", "toy/OK/S0002", "toy/OK/S0003"], key=lambda g: hkey(42, "e002-support", g))
        self.assertEqual([three["support"][label]["group_id"] for label in ("R1", "R2")], expected[:2])
        one = split.plan_category(product("toy", 1, 3), PILOT["data"], 42)
        self.assertEqual((list(one["support"]), one["support"]["R2"], one["missing"], one["pairs"]),
                         (["R1", "R2"], None, None, []))
        none = split.plan_category(product("toy", 0, 3), PILOT["data"], 42)
        self.assertEqual((none["support"], none["missing"], none["pairs"]),
                         ({"R1": None, "R2": None}, "no-normal-support", []))

    def test_small_batch_takes_the_first_pair_of_four_products(self):
        expected = [self.plan["per_product"][category]["pairs"][0]["pair_id"] for category in DISCOVERY[:4]]
        self.assertEqual(self.plan["small_batch"], expected)
        self.assertEqual(len(self.plan["small_batch"]), PILOT["data"]["nested_pair_cap"])

    def test_isolation_and_query_checks_pass_and_catch_leaks(self):
        roles = split.roles(self.plan)
        self.assertEqual(split.check_isolation(self.rows, roles)["query"]["groups"], 72)
        self.assertEqual(split.check_queries(self.plan, self.rows, 42), dict(queries=72, groups=72))
        leak = dict(roles, query=roles["query"] | {next(iter(roles["reserve"]))})
        with self.assertRaises(ValueError):
            split.check_isolation(self.rows, leak)
        forged = {**self.plan, "per_product": {c: dict(info) for c, info in self.plan["per_product"].items()}}
        forged["per_product"][DISCOVERY[0]]["pairs"] = forged["per_product"][DISCOVERY[0]]["pairs"] * 2
        with self.assertRaises(ValueError):
            split.check_queries(forged, self.rows, 42)

    def test_pair_ids_equal_the_domain_hash(self):
        pairs = [(dict(view_id="toy/NG/HS/S0001/a.jpg"), dict(view_id="toy/OK/S0002/b.jpg")),
                 (dict(view_id='weird "q".jpg'), dict(view_id="ü.jpg"))]
        self.assertEqual([item.hex() for item in split.pair_ids(42, pairs)],
                         [hhex(42, "e002-pair", [a["view_id"], b["view_id"]]) for a, b in pairs])

    def test_build_is_deterministic_independent_of_row_order_and_workers(self):
        again = split.build(list(reversed(self.rows)), PILOT, workers=2)
        self.assertEqual(again, self.plan)
        self.assertEqual([pair["pair_id"] for pair in split.pairs_of(self.plan)],
                         [hhex(42, "e002-pair", [pair["visible"]["view_id"], pair["normal"]["view_id"]])
                          for pair in split.pairs_of(self.plan)])


@unittest.skipUnless((REALIAD_DATA / "catalog.jsonl").is_file(), "frozen Real-IAD catalog is not on this machine")
class RealCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from e002 import catalog
        cls.book = catalog.load(pilot=PILOT)
        cls.plan = split.build(cls.book["rows"], PILOT, workers=4)

    def test_every_discovery_product_has_two_supports_and_two_pairs(self):
        self.assertEqual(len(self.book["rows"]), 92495)
        for category in DISCOVERY:
            info = self.plan["per_product"][category]
            self.assertEqual((len(info["support"]), len(info["pairs"])), (2, 2), category)
            self.assertFalse(info["rejected_groups"], category)

    def test_roles_are_isolated_on_real_fingerprints(self):
        roles = split.roles(self.plan)
        report = split.check_isolation(self.book["rows"], roles)
        self.assertEqual(report["query"]["groups"], 72)
        self.assertEqual(report["support"]["groups"], 36)
        self.assertGreater(report["reserve"]["groups"], 2000)

    def test_real_queries(self):
        self.assertEqual(split.check_queries(self.plan, self.book["rows"], 42), dict(queries=72, groups=72))


if __name__ == "__main__":
    unittest.main()
