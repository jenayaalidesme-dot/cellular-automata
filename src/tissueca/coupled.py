"""Colony growth limited by oxygen, in a scaffold with blocked sites."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tissueca import growth
from tissueca.growth import ALIVE, BLOCKED, EMPTY, NECROTIC
from tissueca.oxygen import solve_steady


@dataclass(frozen=True)
class Config:
    shape: tuple[int, int] = (40, 40)
    p: float = 0.3  # weight of diagonal neighbours
    tau0: float = 5.0  # mean division delay, in time steps
    sigma: float = 1.25  # standard deviation of the division delay
    phi2: float = 0.004  # squared Thiele modulus per grid spacing
    kappa: float = 0.25  # Michaelis constant over inlet concentration
    threshold: float = 0.25  # below this oxygen level a cell dies instead of dividing
    division_cost: float = 1.0  # extra consumption weight of a cell that has just divided
    blocked_fraction: float = 0.0  # share of sites filled with scaffold material
    inlet: str = "left"  # "left": perfused from one side; "all": medium on every edge


@dataclass
class Simulation:
    """State of one run. Build with `Simulation.start`."""

    config: Config
    rng: np.random.Generator
    state: np.ndarray
    clocks: np.ndarray
    oxygen: np.ndarray
    time: int = 0
    history: list[tuple[int, int, int]] = field(default_factory=list)  # (time, alive, necrotic)

    @classmethod
    def start(cls, config: Config, sites, rng: np.random.Generator) -> Simulation:
        state, clocks = growth.seed(config.shape, sites, config.tau0, config.sigma, rng)
        if config.blocked_fraction > 0:
            blocked = (rng.random(config.shape) < config.blocked_fraction) & (state == EMPTY)
            state[blocked] = BLOCKED
        oxygen = solve_steady(state == ALIVE, config.phi2, config.kappa, config.inlet)
        sim = cls(config, rng, state, clocks, oxygen)
        sim._record()
        return sim

    def _record(self) -> None:
        self.history.append(
            (self.time, int((self.state == ALIVE).sum()), int((self.state == NECROTIC).sum()))
        )

    def step(self) -> None:
        """Necrosis, then division, then a new oxygen field."""
        cfg = self.config
        alive = self.state == ALIVE
        # A cell whose clock is about to expire in oxygen below the threshold dies.
        starved = alive & (self.clocks <= 1) & (self.oxygen <= cfg.threshold)
        self.state[starved] = NECROTIC
        parents = growth.step_clock(self.state, self.clocks, cfg.p, cfg.tau0, cfg.sigma, self.rng)
        weight = (self.state == ALIVE).astype(float)
        if len(parents):
            weight[parents[:, 0], parents[:, 1]] += cfg.division_cost
        self.oxygen = solve_steady(weight, cfg.phi2, cfg.kappa, cfg.inlet, initial=self.oxygen)
        self.time += 1
        self._record()

    def run(self, n_steps: int) -> Simulation:
        for _ in range(n_steps):
            self.step()
        return self
