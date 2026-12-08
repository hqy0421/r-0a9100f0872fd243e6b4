"""Regression tests for the segmentation-invariant branching channel.

Covers the confusable direct-vs-nested pair (same outline recipe and branch
stroke count; attachment target is the decisive feature), the unknown-near
link contract (reported, never auto-connected), and equivalence under
segmentation, point reversal and entry permutation.
"""

import copy
import json
import random
import unittest

from leafprofile.examples.samples import (
    PAIR_SHOULDER,
    PAIR_TEETH,
    PAIR_WIDTH,
    direct_veins,
    nested_veins,
    outline_points,
)
from leafprofile.features import describe
from leafprofile.geometry import parse_sketch
from leafprofile.matcher import OfflineMatcher, Reference
from leafprofile.topology import JOIN_TOL, NEAR_TOL, polyline_contact
from leafprofile.samples import references, trials


def trial_sketch(key):
    return next(item["sketch"] for item in trials() if item["id"] == key)


def described(key):
    return describe(parse_sketch(trial_sketch(key)))


def branch_stroke_count(sketch):
    return sum(1 for vein in sketch["veins"] if vein["kind"] == "branch")


def split_every_vein(sketch, rng, pieces_range=(2, 4)):
    """Re-enter every two-point vein as k chained fragments, then shuffle."""
    veins = []
    for vein in sketch["veins"]:
        points = vein["points"]
        if len(points) == 2 and rng.random() < 0.9:
            k = rng.randint(*pieces_range)
            a, b = points
            cuts = sorted(rng.random() * 0.9 + 0.05 for _ in range(k - 1))
            chain = [a]
            for ratio in cuts:
                chain.append([a[0] + ratio * (b[0] - a[0]),
                             a[1] + ratio * (b[1] - a[1])])
            chain.append(b)
            for left, right in zip(chain, chain[1:]):
                veins.append({"kind": vein["kind"], "points": [left, right]})
        else:
            veins.append(copy.deepcopy(vein))
    rng.shuffle(veins)
    if rng.random() < 0.7:
        for vein in veins:
            if rng.random() < 0.6:
                vein["points"] = list(reversed(vein["points"]))
    return {"outline": sketch["outline"], "base": sketch["base"],
            "tip": sketch["tip"], "veins": veins}


def midpoint_variant(sketch, *, split_midrib=True, reverse=True, shuffle=True):
    """Exact midpoint splits plus optional reversal/permutation."""
    veins = []
    for vein in sketch["veins"]:
        points = vein["points"]
        if len(points) == 2 and (vein["kind"] == "branch" or split_midrib):
            a, b = points
            mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
            pieces = [{"kind": vein["kind"], "points": [a, mid]},
                      {"kind": vein["kind"], "points": [mid, b]}]
            if reverse:
                for piece in pieces:
                    piece["points"] = list(reversed(piece["points"]))
            veins.extend(pieces)
        else:
            veins.append(copy.deepcopy(vein))
    if shuffle:
        random.Random(77).shuffle(veins)
    return {"outline": sketch["outline"], "base": sketch["base"],
            "tip": sketch["tip"], "veins": veins}


class ConfusablePairDomainTests(unittest.TestCase):
    def test_pair_shares_outline_recipe_and_eight_branch_strokes(self):
        f = trial_sketch("fork-direct")
        g = trial_sketch("fork-nested")
        self.assertEqual(len(f["outline"]), len(g["outline"]))
        self.assertEqual(96, len(outline_points(PAIR_WIDTH, PAIR_TEETH, PAIR_SHOULDER)))
        # Both canonical builders enter exactly eight branch strokes plus the
        # midrib; outline perturbations are only +-0.004 in width.
        self.assertEqual(8, branch_stroke_count(f))
        self.assertEqual(8, branch_stroke_count(g))
        self.assertEqual(9, len(direct_veins(8, PAIR_WIDTH)))
        self.assertEqual(9, len(nested_veins(4, 1, PAIR_WIDTH)))
        f_extent = max(abs(p[1]) for p in f["outline"])
        g_extent = max(abs(p[1]) for p in g["outline"])
        self.assertAlmostEqual(f_extent, g_extent, delta=6.0)

    def test_direct_signature_is_eight_midrib_attachments(self):
        profile = described("fork-direct")
        self.assertEqual(
            (8.0, 1, 3, 4, 0, 0, 0, 0, 0, 0, 1),
            profile.groups["branching"])
        wire = profile.evidence["branching"]
        self.assertTrue(wire["observed"])
        self.assertEqual(8, wire["fork_count"])
        self.assertEqual(8, wire["main_attachments"])
        self.assertEqual(0, wire["lateral_attachments"])
        self.assertEqual(0, wire["unknown_count"])
        self.assertTrue(all(j["target"] == "midrib" for j in wire["junctions"]))
        self.assertEqual([], wire["unknown_links"])
        for junction in wire["junctions"]:
            self.assertIn("接中脉", junction["label"])
            self.assertEqual("clear", junction["status"])

    def test_nested_signature_is_four_midrib_and_four_lateral_attachments(self):
        profile = described("fork-nested")
        self.assertEqual(
            (8.0, 1, 1, 2, 0, 1, 1, 2, 0, 0, 1),
            profile.groups["branching"])
        wire = profile.evidence["branching"]
        self.assertEqual(8, wire["fork_count"])
        self.assertEqual(4, wire["main_attachments"])
        self.assertEqual(4, wire["lateral_attachments"])
        self.assertEqual(0, wire["unknown_count"])
        targets = sorted(j["target"] for j in wire["junctions"])
        self.assertEqual(["lateral"] * 4 + ["midrib"] * 4, targets)
        lateral_labels = [j["label"] for j in wire["junctions"]
                          if j["target"] == "lateral"]
        self.assertEqual(4, len(lateral_labels))
        self.assertTrue(all("接另一根侧脉" in label for label in lateral_labels))


class PairRankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = [Reference(**ref) for ref in references()]
        cls.matcher = OfflineMatcher()

    def test_clear_topology_drives_existing_candidate_comparison(self):
        for key, taxon in (("fork-direct", "direct"), ("fork-nested", "nested")):
            with self.subTest(key=key):
                result = self.matcher.rank(described(key), self.refs)
                self.assertEqual("suggested", result["state"])
                self.assertEqual(taxon, result["suggested"])
                self.assertGreaterEqual(result["gap"], OfflineMatcher.min_gap)
                top = result["candidates"][0]
                self.assertTrue(top["parts"]["branching"]["used"])
                self.assertEqual(0.0, top["parts"]["branching"]["distance"])
                # The confusable sister taxon must be clearly farther away.
                sister = "nested" if taxon == "direct" else "direct"
                sister_candidate = next(c for c in result["candidates"]
                                        if c["taxon"] == sister)
                self.assertGreater(
                    sister_candidate["parts"]["branching"]["distance"], 0.2)

    def test_unknown_case_still_ranks_nested_but_carries_unknown_site(self):
        result = self.matcher.rank(described("fork-unknown"), self.refs)
        self.assertEqual("suggested", result["state"])
        self.assertEqual("nested", result["suggested"])
        self.assertGreaterEqual(result["gap"], OfflineMatcher.min_gap)
        wire = described("fork-unknown").evidence["branching"]
        self.assertEqual(1, wire["unknown_count"])
        top = result["candidates"][0]
        self.assertEqual("nested", top["taxon"])
        self.assertLess(top["parts"]["branching"]["distance"], 0.2)


class UnknownContractTests(unittest.TestCase):
    def test_contact_bands_separate_clear_near_and_far_lines(self):
        clear = polyline_contact(((0.20, 0.0), (0.30, 0.10)),
                                  ((0.20, 0.0), (0.30, 0.10)))
        self.assertLessEqual(clear.distance, JOIN_TOL)
        near = polyline_contact(((0.20, 0.0), (0.30, 0.10)),
                                ((0.20, 0.05), (0.30, 0.15)))
        self.assertGreater(near.distance, JOIN_TOL)
        self.assertLessEqual(near.distance, NEAR_TOL)
        far = polyline_contact(((0.20, 0.0), (0.30, 0.10)),
                               ((0.20, 0.20), (0.30, 0.30)))
        self.assertGreater(far.distance, NEAR_TOL)

    def test_unknown_site_is_grouped_reported_and_never_a_junction(self):
        profile = described("fork-unknown")
        wire = profile.evidence["branching"]
        self.assertEqual(7, wire["fork_count"])
        self.assertEqual((4, 3), (wire["main_attachments"],
                                 wire["lateral_attachments"]))
        link = wire["unknown_links"][0]
        self.assertEqual("unknown", link["status"])
        self.assertIn("连接未知", link["label"])
        self.assertGreater(link["gap"], JOIN_TOL)
        self.assertLessEqual(link["gap"], NEAR_TOL)
        self.assertEqual(2, len(link["strokes"]))
        i, j = link["strokes"]
        # The near pair must not be present together in any clear fork event:
        # proximity never creates a connection in the graph.
        for junction in wire["junctions"]:
            self.assertFalse({i, j} <= set(junction["strokes"]))
        # The wire document is JSON-safe for the immutable verdict store and
        # the frontend overlay contract.
        encoded = json.dumps(profile.evidence, ensure_ascii=False, allow_nan=False)
        self.assertIn("连接未知", encoded)
        for key in ("junctions", "unknown_links", "forks", "unknown_strokes"):
            self.assertIn(key, wire)

    def test_unknown_geometry_has_raw_overlay_endpoints(self):
        wire = described("fork-unknown").evidence["branching"]
        link = wire["unknown_links"][0]
        for key in ("point", "from", "to"):
            self.assertEqual(2, len(link[key]))
            self.assertTrue(all(isinstance(value, (int, float)) for value in link[key]))
        self.assertTrue(wire["unknown_strokes"])
        self.assertTrue(wire["forks"])


class EquivalenceTests(unittest.TestCase):
    def assertSameProfile(self, base, variant):
        base_profile = describe(parse_sketch(base))
        variant_profile = describe(parse_sketch(variant))
        for channel in ("veins", "branching"):
            left = base_profile.groups[channel]
            right = variant_profile.groups[channel]
            self.assertIsNotNone(left)
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assertAlmostEqual(a, b, places=10)
        return variant_profile

    def test_midpoint_split_reversal_and_shuffle_are_equivalent(self):
        refs = [Reference(**ref) for ref in references()]
        matcher = OfflineMatcher()
        expected = {"fork-direct": "direct", "fork-nested": "nested",
                    "fork-unknown": "nested"}
        for key, taxon in expected.items():
            base = trial_sketch(key)
            with self.subTest(key=key, transformation="midpoint"):
                variant = midpoint_variant(base)
                profile = self.assertSameProfile(base, variant)
                result = matcher.rank(profile, refs)
                self.assertEqual(taxon, result["suggested"])
            with self.subTest(key=key, transformation="no-shuffle-no-reverse"):
                variant = midpoint_variant(base, reverse=False, shuffle=False)
                self.assertSameProfile(base, variant)

    def test_random_segmentations_keep_signature_and_ranking(self):
        refs = [Reference(**ref) for ref in references()]
        matcher = OfflineMatcher()
        expected = {"fork-direct": "direct", "fork-nested": "nested",
                    "fork-unknown": "nested"}
        seed_offset = {"fork-direct": 0, "fork-nested": 100, "fork-unknown": 200}
        for key, taxon in expected.items():
            base = trial_sketch(key)
            base_profile = described(key)
            for seed in range(8):
                rng = random.Random(9000 + seed + seed_offset[key])
                variant = split_every_vein(base, rng)
                profile = self.assertSameProfile(base, variant)
                self.assertEqual(
                    base_profile.groups["branching"], profile.groups["branching"])
                result = matcher.rank(profile, refs)
                self.assertEqual(taxon, result["suggested"],
                                 msg=f"{key} seed {seed} -> {result['state']}")


if __name__ == "__main__":
    unittest.main()
