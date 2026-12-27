"""Public API, experiment design and the two components of a server update."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from fedtap import Experiment, FedTAP, Trust
from fedtap.__main__ import main
from fedtap.benchmarks.datasets import expected
from fedtap.experiments.protocol import matrix


class ServerAPITests(unittest.TestCase):
    def test_equal_current_updates_retain_distinct_histories(self):
        # The first round establishes two different client histories. In the
        # second round the clients submit exactly the same vector in reverse order.
        e1, e2 = torch.eye(2, dtype=torch.float64)
        params = Trust()
        rule = FedTAP(params)
        rule.aggregate([e1, e1, -e1], [7, 8, 9], e1)
        old_gap = rule.trust[7] - rule.trust[9]
        self.assertGreater(old_gap, 0)
        current = e1 + e2
        delta, state = rule.aggregate([current, current], [9, 7], e1)

        self.assertEqual(state["cred"], [0.5, 0.5])
        low, high = state["theta"]
        self.assertAlmostEqual(high - low, params.beta_theta * old_gap)
        self.assertGreater(state["weights"][1], state["weights"][0])
        self.assertEqual(state["clipped"], 0)
        # For gamma = 2, trust enters the orthogonal component a third time.
        expected_residual = (low**3 + high**3) / (low**2 + high**2)
        torch.testing.assert_close(delta, e1 + expected_residual * e2)

        # Only joint participation advances the gap in this example.
        for _ in range(22):
            rule.aggregate([e1], [8], e1)
            rule.aggregate([current, current], [7, 9], e1)
        ratio = (rule.trust[7] - rule.trust[9]) / old_gap
        self.assertAlmostEqual(ratio, params.beta_theta**23)
        self.assertAlmostEqual(ratio, 0.5, delta=0.01)

    def test_directional_gate_and_client_weight_are_separable(self):
        e1, e2 = torch.eye(2, dtype=torch.float64)
        for variant, power in (("full", 2), ("no_sharpen", 1), ("no_purify", 2)):
            with self.subTest(variant=variant):
                rule = FedTAP(variant=variant)
                rule.aggregate([e1, e1, -e1], [1, 2, 3], e1)
                delta, stats = rule.aggregate([e1 + e2, e1 - e2], [1, 3], e1)
                self.assertEqual(stats["clipped"], 0)
                a, b = stats["theta"]
                k = power + int(variant != "no_purify")
                residual = (a**k - b**k) / (a**power + b**power)
                torch.testing.assert_close(delta, e1 + residual * e2)


class InterfaceTests(unittest.TestCase):
    def capture(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            main(args)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_study_composition_and_control_sharing(self):
        studies = {}
        for name, size in (
            ("main", 252),
            ("lga", 21),
            ("ablation", 24),
            ("sensitivity", 36),
        ):
            rows = self.capture("matrix", "--study", name)
            self.assertEqual(len(rows), size)
            studies[name] = {row["path"] for row in rows}
            self.assertEqual(len(studies[name]), size)
        self.assertEqual(len(studies["main"] & studies["ablation"]), 3)
        self.assertEqual(len(studies["main"] & studies["sensitivity"]), 12)
        self.assertEqual(set.union(*studies.values()), {exp.path for exp in matrix()})
        with self.assertRaises(ValueError):
            list(matrix("unknown"))

    def test_plan_is_data_independent(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["plan", "--attack", "lga", "--seed", "12", "--smoke"])
        exp = Experiment(attack="lga", seed=12, smoke=True)
        self.assertEqual(
            json.loads(out.getvalue()), {"path": exp.path, **exp.settings()}
        )

    def test_data_is_offline_by_default_and_manifest_is_packaged(self):
        for name, size in (("cifar10", 7), ("cifar100", 3), ("tinyimagenet", 1)):
            self.assertEqual(len(expected(name)), size)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("fedtap.benchmarks.datasets.fetch") as fetch,
        ):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                main(["data", "--dataset", "cifar10", "--data", folder])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("--fetch", err.getvalue())
            fetch.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
