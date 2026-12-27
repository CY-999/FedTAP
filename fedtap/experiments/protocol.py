"""Shared settings for the main comparison, ablations and heterogeneity study."""

from dataclasses import asdict, dataclass
from itertools import product

from fedtap.config import ABLATIONS, Trust

from .schedule import CLIENTS, LOCAL_SCHEDULE, Schedule

PROTOCOL = "fedtap-v1"
STUDIES = ("all", "main", "lga", "ablation", "sensitivity")
SEEDS = (1, 12, 123)
CLASSES = {"cifar10": 10, "cifar100": 100, "tinyimagenet": 200}
ATTACKS = ("dba", "ipm", "alie", "minmax", "lga")
DEFENSES = ("fedtap", "trimmedmean", "fltrust", "rfa", "flshield", "flame", "foolsgold")


@dataclass(frozen=True)
class Experiment:
    dataset: str = "cifar10"
    attack: str = "dba"
    defense: str = "fedtap"
    seed: int = 1
    variant: str = "full"
    alpha: float = 0.5
    smoke: bool = False

    def __post_init__(self):
        if (
            type(self.seed) is not int
            or type(self.smoke) is not bool
            or isinstance(self.alpha, bool)
        ):
            raise ValueError("Invalid seed, alpha or smoke flag")
        for key, choices in (
            ("dataset", CLASSES),
            ("attack", ATTACKS),
            ("defense", DEFENSES),
            ("variant", ABLATIONS),
            ("seed", SEEDS),
            ("alpha", (0.1, 0.5, 1.0)),
        ):
            if getattr(self, key) not in choices:
                raise ValueError(f"Invalid {key} for this protocol")
        if self.attack == "lga" and self.dataset != "cifar10":
            raise ValueError("Table 3 covers LGA on CIFAR-10 only")
        if self.variant != "full" and (
            self.dataset,
            self.attack,
            self.defense,
            self.alpha,
        ) != ("cifar10", "dba", "fedtap", 0.5):
            raise ValueError(
                "Table 4 ablations require CIFAR-10 DBA FedTAP at alpha=0.5"
            )
        if self.alpha != 0.5 and (
            self.dataset != "cifar10"
            or self.attack not in ("alie", "dba")
            or self.defense not in ("fedtap", "flame")
        ):
            raise ValueError("Figure 4 only sweeps CIFAR-10, ALIE/DBA, FedTAP/FLAME")

    @property
    def path(self):
        kind = "smoke" if self.smoke else "experiments"
        return f"{kind}/{self.dataset}/{self.attack}/{self.defense}/{self.variant}/alpha-{self.alpha:g}/seed-{self.seed}"

    def partition_settings(self) -> dict:
        """Resolve the data split without scheduling or running training."""
        return dict(
            **asdict(self),
            clients=CLIENTS,
            root_size=200,
            max_client_samples=20 if self.smoke else None,
            max_test_samples=40 if self.smoke else None,
        )

    def settings(self, schedule: Schedule | None = None) -> dict:
        """Resolve a full run or a fixed, data-backed integration check."""
        if self.smoke:
            if schedule is not None:
                raise ValueError("A diagnostic run has its own fixed budget")
            budget = {
                "rounds": 2,
                "per_round": 5,
                "epochs": 1,
                "malicious": 10 if self.attack == "lga" else 20,
                "start": 1,
                "window": 50,
                "trace_interval": 1,
            }
        else:
            if schedule is None:
                schedule = Schedule.load(LOCAL_SCHEDULE, self.attack)
            budget = asdict(schedule)
        config = dict(
            **self.partition_settings(),
            **budget,
            model="resnet18",
            implementation={
                "fedtap": "temporal reference, client trust and directional purification",
                "trimmedmean": "coordinate-wise symmetric trimming",
                "fltrust": "local root-aligned and magnitude-normalized rule",
                "rfa": "local geometric median with inverse-distance weights",
                "flshield": "approximation: root loss and MAD selection",
                "flame": "approximation: cosine distance and MAD, no clustering",
                "foolsgold": "approximation: classification head history and similarity discount",
            }[self.defense],
            classes=CLASSES[self.dataset],
            batch_size=64,
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0005,
            grad_clip=5.0,
            target=0 if self.dataset == "tinyimagenet" else 2,
            poison_ratio={
                "dba": 0.2,
                "lga": 0.05,
                "ipm": 0.5,
                "minmax": 0.2,
                "alie": None,
            }[self.attack],
        )
        config["attack_params"] = {
            "dba": {
                "fragments": 4,
                "size": 3,
                "gap": 3,
                "value": 5.0,
                "partial_count": 2,
            },
            "lga": {
                "fragments": 4,
                "size": 3,
                "gap": 3,
                "value": 5.0,
                "alignment_strength": 0.1,
                "min_scale": 0.5,
                "max_scale": 2.0,
            },
            "ipm": {
                "fragments": 1,
                "size": 4,
                "gap": 0,
                "value": 5.0,
                "scale": 2.5,
                "projection": 0.2,
            },
            "minmax": {
                "fragments": 1,
                "size": 3,
                "gap": 0,
                "value": 5.0,
                "steps": 100,
                "step_size": 0.01,
                "penalty": 0.1,
                "tau": 5.0,
                "bound": 50.0,
                "malicious_lr_factor": 1.5,
            },
            "alie": {"direction": -1},
        }[self.attack]
        config["defense_params"] = {
            "fedtap": asdict(Trust()),
            "trimmedmean": {"trim": 0.1},
            "fltrust": {"threshold": 0.1},
            "rfa": {"distance_floor": 1e-10, "max_iter": 100, "tolerance": 1e-5},
            "flshield": {"keep": 0.5, "clip": 10.0},
            "flame": {"mad_factor": 0.5},
            "foolsgold": {"history": 20, "learning_rate": 0.1},
        }[self.defense]
        return config


def matrix(study="all"):
    """Include controls in each individual study, sharing their paths in the union."""
    if study not in STUDIES:
        raise ValueError(f"Unknown study: {study}")
    if study in ("all", "main", "lga"):
        for dataset, attack, defense, seed in product(
            CLASSES, ATTACKS, DEFENSES, SEEDS
        ):
            if attack == "lga":
                if dataset != "cifar10" or study == "main":
                    continue
            elif study == "lga":
                continue
            yield Experiment(dataset, attack, defense, seed)
    if study in ("all", "ablation"):
        variants = ABLATIONS if study == "ablation" else ABLATIONS[1:]
        for variant, seed in product(variants, SEEDS):
            yield Experiment(variant=variant, seed=seed)
    if study in ("all", "sensitivity"):
        alphas = (0.1, 0.5, 1.0) if study == "sensitivity" else (0.1, 1.0)
        for attack, defense, alpha, seed in product(
            ("dba", "alie"), ("fedtap", "flame"), alphas, SEEDS
        ):
            yield Experiment(attack=attack, defense=defense, alpha=alpha, seed=seed)
