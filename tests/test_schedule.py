"""Explicit full-run budgets and independent diagnostic settings."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from fedtap import Experiment, Schedule
from fedtap.__main__ import main


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.budget = Schedule(
            rounds=10,
            per_round=8,
            epochs=1,
            malicious=4,
            start=2,
            window=3,
            trace_interval=2,
        )

    def test_plan_resolves_the_selected_attack(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "study.json"
            path.write_text(json.dumps({"lga": asdict(self.budget)}))
            with self.assertRaisesRegex(ValueError, "dba"):
                Schedule.load(path, "dba")
            with redirect_stdout(io.StringIO()) as out:
                main(["plan", "--attack", "lga", "--schedule", str(path)])
        record = json.loads(out.getvalue())
        self.assertEqual(record["attack"], "lga")
        self.assertEqual(Schedule.from_manifest(record), self.budget)

    def test_full_run_requires_a_schedule_but_diagnostics_do_not(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "absent.json"
            with patch("fedtap.experiments.protocol.LOCAL_SCHEDULE", path):
                with self.assertRaisesRegex(FileNotFoundError, "schedule"):
                    Experiment().settings()
                smoke = Experiment(smoke=True)
                self.assertEqual(smoke.settings()["rounds"], 2)
                with self.assertRaises(ValueError):
                    smoke.settings(self.budget)
                self.assertEqual(Experiment().settings(self.budget)["rounds"], 10)

    def test_invalid_budgets_are_rejected_before_training(self):
        for change in (
            {"epochs": False},
            {"rounds": 0},
            {"window": 11},
            {"start": 12},
            {"per_round": 101},
            {"malicious": 100},
            {"trace_interval": 0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.budget, **change)
