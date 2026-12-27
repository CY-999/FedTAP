"""Protocol invariants independent of any recorded performance."""

import unittest

import numpy as np
import torch

from fedtap.benchmarks.attacks import poison_batch, trigger
from fedtap.benchmarks.metrics import evaluate, rates_from_counts
from fedtap.benchmarks.partition import partition
from fedtap.experiments.protocol import SEEDS, Experiment, matrix
from fedtap.experiments.schedule import Schedule
from fedtap.simulation.sampling import select


class ProtocolTests(unittest.TestCase):
    budget = Schedule(
        rounds=40,
        per_round=24,
        epochs=1,
        malicious=16,
        start=3,
        window=8,
        trace_interval=4,
    )

    def test_matrix_unique_and_grouped_by_seed(self):
        grid = list(matrix())
        self.assertEqual(len({e.path for e in grid}), 318)
        self.assertEqual(len(grid), 318)
        groups = {}
        for exp in grid:
            groups.setdefault(exp.path.rsplit("/", 1)[0], set()).add(exp.seed)
            cfg = exp.settings(self.budget)
            self.assertEqual(
                (cfg["clients"], cfg["per_round"], cfg["epochs"], cfg["root_size"]),
                (100, self.budget.per_round, self.budget.epochs, 200),
            )
            self.assertEqual(Schedule.from_manifest(cfg), self.budget)
            self.assertFalse(exp.smoke)
        self.assertTrue(all(values == set(SEEDS) for values in groups.values()))

    def test_reject_unreported_combinations(self):
        for params in (
            {"alpha": 0},
            {"defense": "rfa", "alpha": 1.0},
            {"dataset": "tinyimagenet", "attack": "lga"},
            {"variant": "no_clip", "attack": "alie"},
            {"seed": 42},
            {"seed": True},
        ):
            with self.assertRaises(ValueError):
                Experiment(**params)

    def test_schedule_is_paired_and_not_capped(self):
        a = Experiment().settings(self.budget)
        m, sch = select(a)
        self.assertEqual(
            (m, sch), select(Experiment(defense="flame").settings(self.budget))
        )
        self.assertNotEqual((m, sch), select(Experiment(seed=12).settings(self.budget)))
        self.assertEqual(len(set(m)), self.budget.malicious)
        self.assertTrue(all(len(set(row)) == self.budget.per_round for row in sch))
        self.assertGreater(max(len(set(m).intersection(row)) for row in sch), 4)

    def test_partition_has_disjoint_balanced_root(self):
        labels = np.repeat(np.arange(10), 5000)
        for alpha in [0.1, 0.5, 1.0]:
            root, buckets = partition(labels, 100, alpha, 200, 1)
            self.assertEqual((root, buckets), partition(labels, 100, alpha, 200, 1))
            self.assertTrue(all(buckets))
            self.assertEqual(np.bincount(labels[root]).tolist(), [20] * 10)
            self.assertEqual(
                sorted(root + [x for b in buckets for x in b]), list(range(len(labels)))
            )
        for args in (
            ([], 10, 0.5, 2),
            ([0, 0, 1, 1], 1, 0.5, 3),
            ([0, 1], 5, 0.5, 2),
            ([0, 0, 1, 1], 1, 0, 2),
        ):
            with self.assertRaises(ValueError):
                partition(*args, seed=1)

    def test_fragment_geometry_and_no_inplace_changes(self):
        cfg = Experiment(smoke=True).settings()
        p = cfg["attack_params"]
        for size in (32, 64):
            x = torch.zeros(1, 3, size, size)
            full = trigger(x, p, range(p["fragments"]))
            part = trigger(x, p, range(p["partial_count"]))
            self.assertEqual(int((full == p["value"]).sum()), 3 * 3 * 3 * 4)
            self.assertEqual(int((part == p["value"]).sum()), 3 * 3 * 3 * 2)
            self.assertTrue((full[:, :, -3:, -3:] == 5).all())
            self.assertEqual(int(x.count_nonzero()), 0)
            with self.assertRaises(ValueError):
                trigger(x, p, [4])

    def test_batch_poisoning_follows_protocol(self):
        x = torch.zeros(20, 3, 32, 32)
        y = torch.ones(20, dtype=torch.long)
        for attack in ("dba", "lga", "ipm", "minmax"):
            cfg = Experiment(attack=attack, smoke=True).settings()
            marked, labels = poison_batch(
                x, y, 0, cfg, torch.Generator().manual_seed(1)
            )
            n = int(cfg["poison_ratio"] * len(y))
            self.assertEqual(int((labels == cfg["target"]).sum()), n)
            self.assertEqual(
                int(marked.count_nonzero()), n * 3 * cfg["attack_params"]["size"] ** 2
            )
            self.assertEqual(int(x.count_nonzero()), 0)
            self.assertTrue((y == 1).all())

    def test_counts_must_match_the_denominator_and_scenario(self):
        counts = {"total": 5, "correct": 4, "non_target": 3, "hits": {"asr_full": 2}}
        self.assertEqual(
            rates_from_counts(counts, "lga"), {"acc_clean": 4 / 5, "asr_full": 2 / 3}
        )
        for change in (
            {"total": 0},
            {"correct": True},
            {"non_target": 0},
            {"non_target": 6},
            {"hits": {"asr_full": 4}},
            {"hits": {}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rates_from_counts({**counts, **change}, "lga")
        with self.assertRaises(ValueError):
            rates_from_counts(counts, "alie")
        with self.assertRaises(ValueError):
            rates_from_counts(counts, "dba")

    def test_asr_excludes_targets_and_nontrigger_scenarios(self):
        # A fixed linear classifier always selects class 2.
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 3))
        with torch.no_grad():
            model[1].weight.zero_()
            model[1].bias.copy_(torch.arange(3))
        batch = [(torch.zeros(3, 3, 32, 32), torch.arange(3))]
        for attack in ("dba", "lga", "alie", "ipm", "minmax"):
            metrics, c = evaluate(
                model, batch, "cpu", Experiment(attack=attack, smoke=True).settings()
            )
            self.assertEqual(metrics["acc_clean"], 1 / 3)
            self.assertEqual(c["non_target"], 2 if attack in ("dba", "lga") else 0)
            self.assertEqual(len(c["hits"]), {"dba": 2, "lga": 1}.get(attack, 0))
            self.assertTrue(all(n == 2 for n in c["hits"].values()))
            if attack == "dba":
                self.assertEqual(set(c["hits"]), {"asr_full", "asr_partial_2of4"})
        with self.assertRaises(ValueError):
            evaluate(
                model,
                [(batch[0][0][2:], torch.tensor([2]))],
                "cpu",
                Experiment(smoke=True).settings(),
            )
