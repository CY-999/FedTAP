"""Conditional statements from §3 under partial participation and clipping."""

import unittest

import torch

from fedtap import FedTAP, Trust


class DynamicsTests(unittest.TestCase):
    def test_credibility_ceiling_counts_participations(self):
        # Repeatedly observe the same client's low credibility, separated by gaps.
        x = torch.tensor([1.0, 0.0], dtype=torch.float64)
        params = Trust(beta_theta=0.7)
        server = FedTAP(params)
        ceiling = 0.2
        for visits in range(1, 8):
            _, stats = server.aggregate([x, x, -x], [1, 2, 3], x)
            self.assertLessEqual(stats["cred"][2], ceiling)
            upper = ceiling + params.beta_theta**visits * (params.initial - ceiling)
            self.assertLessEqual(server.trust[3], upper)
            prior = server.trust[3]
            for _ in range(visits):
                server.aggregate([x], [1], x)
            self.assertEqual(server.trust[3], prior)

    def test_partial_reference_and_independent_task_signal(self):
        x, y = torch.eye(2, dtype=torch.float64)
        # Equal cosines and identical leading signs isolate the root contribution.
        updates = [x + y, x + y, x - y]
        for variant in ("full", "no_contrib"):
            with self.subTest(variant=variant):
                server = FedTAP(Trust(k_min=1, k_max=1), variant)
                server.reference = x
                _, stats = server.aggregate(updates, [1, 2, 3], y)
                self.assertEqual(stats["k"], 1)
                if variant == "full":
                    self.assertLess(stats["cred"][2], stats["cred"][0])
                else:
                    self.assertEqual(stats["cred"], [0.5] * 3)

    def test_same_round_influence_bound(self):
        # The comparator uses the same purified vectors and the same clip bound.
        # Removing a participant before inference would change both quantities.
        x, y = torch.eye(2, dtype=torch.float64)
        updates = [x + y, x - y, x, 80 * y - 4 * x, -x]
        server = FedTAP(Trust(beta_theta=0.5))
        server.reference = x
        delta, state = server.aggregate(updates, list(range(5)), x)
        cap = state["clip_bound"]
        self.assertGreater(state["clipped"], 0)
        self.assertLessEqual(float(delta.norm()), cap)
        gated = [u[0] * x + t * u[1] * y for u, t in zip(updates, state["theta"])]
        clipped = [u * min(1.0, cap / (u.norm() + server.p.eps)) for u in gated]
        weights = state["weights"]
        full = sum(w * u for w, u in zip(weights, clipped))
        torch.testing.assert_close(delta, full)
        for exclude in [{3}, {1, 4}, {0, 2}]:
            with self.subTest(exclude=exclude):
                mass = sum(weights[i] for i in exclude)
                benign = sum(
                    w * u
                    for i, (w, u) in enumerate(zip(weights, clipped))
                    if i not in exclude
                ) / (1 - mass)
                self.assertLessEqual(float((delta - benign).norm()), 2 * cap * mass)
