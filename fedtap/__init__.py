"""FedTAP: temporal trust modeling for robust federated learning."""

from typing import TYPE_CHECKING

from .config import Trust

if TYPE_CHECKING:
    from .aggregation import FedTAP
    from .experiments.protocol import Experiment
    from .experiments.schedule import Schedule

__all__ = ["Experiment", "FedTAP", "Schedule", "Trust"]


def __getattr__(name):
    # The core rule and the experiment planner can be imported independently.
    if name == "FedTAP":
        from .aggregation import FedTAP

        return FedTAP
    if name == "Experiment":
        from .experiments.protocol import Experiment

        return Experiment
    if name == "Schedule":
        from .experiments.schedule import Schedule

        return Schedule
    raise AttributeError(name)
