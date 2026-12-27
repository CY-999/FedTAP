"""Communication budgets for synchronous, partially participating clients."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

CLIENTS = 100
LOCAL_SCHEDULE = Path(".fedtap.local.json")


@dataclass(frozen=True)
class Schedule:
    """A run budget shared by all defenses and seeds for one attack.

    Round indices begin at one. The evaluation window counts final rounds.
    The diagnostic budget is independent of any full training schedule.
    """

    rounds: int
    per_round: int
    epochs: int
    malicious: int
    start: int
    window: int
    trace_interval: int

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in vars(self).values()):
            raise ValueError("Schedule entries must be positive integers")
        if self.per_round > CLIENTS or self.malicious >= CLIENTS:
            raise ValueError("Participant or attacker count exceeds the client pool")
        if self.start > self.rounds or self.window > self.rounds:
            raise ValueError("Attack start and evaluation window must fit the run")

    @classmethod
    def load(cls, path: Path, attack: str) -> "Schedule":
        """Read a JSON object mapping attack names to Schedule fields."""
        if not path.is_file():
            raise FileNotFoundError(
                f"Training schedule not found at {path}. Supply a Schedule or select the diagnostic budget."
            )
        schedules = json.loads(path.read_text(encoding="utf-8"))
        entry = schedules.get(attack) if isinstance(schedules, dict) else None
        keys = {f.name for f in fields(cls)}
        if not isinstance(entry, dict) or set(entry) != keys:
            raise ValueError(
                f"Expected {attack} schedule fields: {', '.join(sorted(keys))}"
            )
        return cls(**entry)

    @classmethod
    def from_manifest(cls, cfg: dict) -> "Schedule":
        """Recover the recorded budget independently of the current working directory."""
        return cls(**{f.name: cfg[f.name] for f in fields(cls)})
