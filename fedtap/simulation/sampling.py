"""Reconstruct the full participation schedule independently of local training."""

import numpy as np


def select(cfg):
    """Independent deterministic streams for malicious IDs and partial participation."""
    seed, clients = cfg["seed"], cfg["clients"]
    assign, sampling = np.random.SeedSequence(seed).spawn(2)
    malicious = (
        np.random.default_rng(assign)
        .choice(clients, cfg["malicious"], replace=False)
        .tolist()
    )
    rng = np.random.default_rng(sampling)
    rounds = []
    for _ in range(cfg["rounds"]):
        ids = rng.choice(clients, cfg["per_round"], replace=False).tolist()
        if cfg["smoke"]:
            # Exercise both paths with at least one attacker in the diagnostic run.
            pool = [i for i in range(clients) if i not in malicious]
            ids = [
                malicious[len(rounds) % len(malicious)],
                *rng.choice(pool, len(ids) - 1, replace=False).tolist(),
            ]
        rounds.append(ids)
    return malicious, rounds
