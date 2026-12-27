"""Configuration of the server rule, independent of the experiment protocol."""

from dataclasses import dataclass
from math import isfinite

ABLATIONS = (
    "full",
    "no_temporal_ref",
    "no_cos",
    "no_sign",
    "no_contrib",
    "no_purify",
    "no_clip",
    "no_sharpen",
)


@dataclass(frozen=True)
class Trust:
    """Parameters of the three stages of FedTAP (Sections 3.1–3.3)."""

    beta_ref: float = 0.98
    beta_theta: float = 0.97
    rho: float = 0.10
    k_min: int = 20_000
    k_max: int = 200_000
    temperature: float = 1.0
    z_max: float = 2.2
    w_cos: float = 1.0
    w_sign: float = 1.0
    w_contrib: float = 2.0
    initial: float = 1.0
    isolation: float = 0.05
    hysteresis: float = 0.22
    recovery: float = 0.5
    kappa: float = 3.0
    gamma: float = 2.0
    eps: float = 1e-12

    def __post_init__(self):
        if not (
            all(isfinite(x) for x in vars(self).values())
            and type(self.k_min) is int
            and type(self.k_max) is int
            and min(self.w_cos, self.w_sign, self.w_contrib) >= 0
            and 0 <= self.beta_ref < 1
            and 0 <= self.beta_theta < 1
            and 0 < self.rho <= 1
            and 1 <= self.k_min <= self.k_max
            and self.temperature > 0
            and self.eps > 0
            and self.kappa > 0
            and self.gamma > 0
            and self.z_max > 0
            and all(
                0 <= x <= 1
                for x in (
                    self.initial,
                    self.hysteresis,
                    self.isolation,
                    self.recovery,
                )
            )
        ):
            raise ValueError("Invalid trust parameters")
