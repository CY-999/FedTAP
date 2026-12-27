"""Algebraic invariants of the server update and client trust recursion."""

import math
import unittest
from dataclasses import replace

import torch

from fedtap.aggregation import FedTAP, robust_z
from fedtap.benchmarks.baselines import Baseline
from fedtap.experiments.protocol import ABLATIONS, Experiment, Trust
from fedtap.experiments.records import check_trace


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.e1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
        self.e2 = torch.tensor([0.0, 1.0], dtype=torch.float64)

    def test_mad_calibration(self):
        x = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
        torch.testing.assert_close(robust_z(x, 1e-12), (x - 2) / (2 * 1.4826))
        torch.testing.assert_close(robust_z(x * 0, 1e-12), x * 0)

    def test_closed_form_for_equal_updates(self):
        defense = FedTAP()
        u = self.e1
        out, stats = defense.aggregate([u, u, u], [5, 8, 9], u, scatter=True)
        torch.testing.assert_close(out, u)
        self.assertEqual(stats["cred"], [0.5] * 3)
        self.assertEqual(stats["theta"], [0.985] * 3)
        self.assertAlmostEqual(stats["clip_bound"], 3.0)
        self.assertEqual(stats["k"], 2)
        for point in stats["projection"]:
            for cosine in point:
                self.assertAlmostEqual(cosine, 1.0)
        self.assertAlmostEqual(sum(stats["weights"]), 1.0)
        torch.testing.assert_close(defense.reference, u)

    def test_client_trust_survives_absence_and_order_changes(self):
        u = self.e1
        defense = FedTAP()
        defense.aggregate([u, u, -u], [2, 5, 9], u)
        old = defense.trust.copy()
        self.assertLess(old[9], old[5])
        _, s = defense.aggregate([u, u], [9, 11], u)
        self.assertAlmostEqual(s["theta"][0], 0.97 * old[9] + 0.03 * 0.5)
        self.assertEqual(defense.trust[5], old[5])
        self.assertAlmostEqual(defense.trust[11], 0.985)

    def test_temporal_reference_and_ablation(self):
        for variant in ("full", "no_temporal_ref"):
            defense = FedTAP(variant=variant)
            defense.aggregate([self.e1], [0], self.e1)
            out, s = defense.aggregate([self.e2], [1], self.e2, scatter=True)
            if variant == "no_temporal_ref":
                self.assertIsNone(defense.reference)
                self.assertAlmostEqual(s["projection"][0][0], 1)
                torch.testing.assert_close(out, self.e2)
            else:
                self.assertAlmostEqual(s["projection"][0][0], 0)
                torch.testing.assert_close(out, self.e2 * 0.985)
                direction = 0.98 * self.e1 + 0.02 * self.e2
                torch.testing.assert_close(
                    defense.reference, direction / direction.norm()
                )

    def test_hysteresis_and_isolation(self):
        defense = FedTAP(replace(Trust(), initial=0.0))
        defense.reference = self.e1
        out, s = defense.aggregate([self.e2], [0], self.e2)
        self.assertAlmostEqual(s["theta"][0], 0.5 * 0.03 * 0.5)
        torch.testing.assert_close(out, self.e1 * 0)

    def test_clipping_and_zero_reference(self):
        defense = FedTAP()
        u = self.e1
        out, s = defense.aggregate([u, u, 1000 * u], [0, 1, 2], u)
        self.assertEqual(s["clipped"], 1)
        self.assertLessEqual(float(out.norm()), s["clip_bound"])
        out, s = FedTAP().aggregate([u, -u], [0, 1], u * 0)
        torch.testing.assert_close(out, u * 0)
        for variant in ABLATIONS:
            out, s = FedTAP(variant=variant).aggregate(
                [u * 0], [3], None if variant == "no_contrib" else u
            )
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(s["clip_bound"] is None, variant == "no_clip")

    def test_ablation_channels_and_permutation(self):
        u, v = self.e1, self.e2
        for variant in ABLATIONS:
            with self.subTest(variant=variant):
                anchor = None if variant == "no_contrib" else v
                a, b = FedTAP(variant=variant), FedTAP(variant=variant)
                ua = [u, v, 2 * u - v, u + v, -u]
                ids = [2, 4, 6, 8, 10]
                x, s = a.aggregate(ua, ids, anchor, scatter=True)
                y, _ = b.aggregate(ua[::-1], ids[::-1], anchor)
                torch.testing.assert_close(x, y)
                self.assertEqual("projection" in s, variant != "no_contrib")
                check_trace(
                    s, Experiment(variant=variant, smoke=True).settings(), ids, {}, 1
                )
                for k in ids:
                    self.assertAlmostEqual(a.trust[k], b.trust[k])
                s["theta"][0] *= 0.5
                with self.assertRaisesRegex(ValueError, "recursion"):
                    check_trace(
                        s,
                        Experiment(variant=variant, smoke=True).settings(),
                        ids,
                        {},
                        1,
                    )

    def test_algorithmic_trust_floor(self):
        p = Trust()
        minimum = 1 / (1 + math.exp(p.z_max / p.temperature))
        self.assertGreater(minimum, p.isolation)
        u = self.e1
        rule = FedTAP()
        for _ in range(150):
            _, s = rule.aggregate([u, u, -u], [1, 2, 3], u)
        self.assertAlmostEqual(s["cred"][-1], minimum)
        self.assertGreater(s["theta"][-1], minimum)

    def test_invalid_inputs_fail_before_updating_state(self):
        u = self.e1
        bad = (
            ([], [], u),
            ([u, u], [1, 1], u),
            ([u], [1], None),
            ([u], [1], u.float()),
            ([u], [1], u * float("nan")),
            ([u[:1], u], [1, 2], u),
        )
        rule = FedTAP()
        for args in bad:
            with self.assertRaises(ValueError):
                rule.aggregate(*args)
            self.assertEqual(rule.trust, {})
            self.assertIsNone(rule.reference)
        with self.assertRaises(ValueError):
            FedTAP(variant="unknown")
        with self.assertRaises(ValueError):
            FedTAP(Trust(beta_theta=1))

    def test_comparison_rules(self):
        u = self.e1

        def rule(name):
            return Baseline(Experiment(defense=name, smoke=True).settings())

        out, _ = rule("trimmedmean").aggregate(
            [u] * 8 + [100 * u, -2 * u], list(range(10))
        )
        torch.testing.assert_close(out, u)
        out, _ = rule("rfa").aggregate([u, u, 10 * u], [1, 2, 3])
        torch.testing.assert_close(out, u, atol=2e-5, rtol=0)
        out, _ = rule("fltrust").aggregate([10 * u, -u], [1, 2], anchor=u)
        torch.testing.assert_close(out, u)
        out, s = rule("fltrust").aggregate([-u], [1], anchor=u)
        self.assertTrue(s["root_only"])
        torch.testing.assert_close(out, u)
