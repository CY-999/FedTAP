"""Feedback across rounds, changing client sets and a checkpoint boundary."""

import tempfile
import unittest
from pathlib import Path

import torch

from fedtap import Experiment, FedTAP, Trust
from fedtap.experiments.records import check_trace, write_json
from fedtap.simulation import checkpoint


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = torch.eye(2, dtype=torch.float64)

    def test_next_reference_uses_the_final_aggregate(self):
        # Make the raw mean and clipped aggregate point in different directions.
        p = Trust(beta_ref=0.5, beta_theta=0.0)
        server = FedTAP(p)
        x, y = self.x, self.y
        server.aggregate([x], [0], x)
        updates = [x, x, 100 * y]
        delta, stats = server.aggregate(updates, [1, 2, 3], x)
        self.assertEqual(stats["clipped"], 1)
        self.assertGreater(delta[0], delta[1])
        expected = x + delta / delta.norm()
        expected = expected / expected.norm()
        torch.testing.assert_close(server.reference, expected)

        # In the next round all IDs are new and the task anchor is orthogonal to x.
        _, state = server.aggregate([y], [4], x, scatter=True)
        cos_ref, cos_root, _, _ = state["projection"][0]
        self.assertAlmostEqual(cos_ref, float(expected[1]))
        self.assertAlmostEqual(cos_root, 0.0)

    def test_failed_round_leaves_both_states_unchanged(self):
        server = FedTAP()
        server.aggregate([self.x], [7], self.x)
        before, history = server.reference.clone(), server.trust.copy()
        with self.assertRaisesRegex(ValueError, "dtype"):
            server.aggregate([self.y.float()], [8], self.x.float())
        self.assertEqual(history, server.trust)
        torch.testing.assert_close(before, server.reference)

    def test_contribution_ablation_has_no_task_projection(self):
        cfg = Experiment(variant="no_contrib", smoke=True).settings()
        updates, ids = [self.x, self.y, -self.y], [8, 2, 6]

        def step(anchor):
            return FedTAP(variant="no_contrib").aggregate(
                updates, ids, anchor, scatter=True
            )

        delta, stats = step(self.y)
        control, control_stats = step(None)
        torch.testing.assert_close(delta, control)
        self.assertEqual(stats, control_stats)
        self.assertNotIn("projection", stats)
        check_trace(stats, cfg, ids, {}, 1)

    def test_checkpoint_restores_reference_and_identity_history(self):
        cfg = Experiment(smoke=True).settings()
        model = torch.nn.Linear(2, 1)
        server, restored = FedTAP(), FedTAP()
        server.aggregate([self.x, self.x, -self.x], [9, 4, 2], self.x)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            manifest = {"settings": cfg}
            write_json(dest / "manifest.json", manifest)
            with (dest / "rounds.jsonl").open("w") as log:
                log.write('{"round":1}\n')
                checkpoint.save(dest, log, 1, model, server, None, cfg)
            completed, _ = checkpoint.restore(dest, manifest, model, restored, "cpu")
        self.assertEqual(completed, 1)
        args = ([self.y, self.x + self.y], [2, 9], self.y)
        actual, state = restored.aggregate(*args)
        expected, expected_state = server.aggregate(*args)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(restored.reference, server.reference)
        self.assertEqual(state, expected_state)
        self.assertEqual(restored.trust, server.trust)
