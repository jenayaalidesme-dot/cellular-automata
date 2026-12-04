"""Stochastic cellular automaton of cell colony growth coupled to oxygen diffusion."""

from tissueca.coupled import Config, Simulation
from tissueca.growth import ALIVE, BLOCKED, EMPTY, NECROTIC, step_clock, step_simple
from tissueca.oxygen import solve_steady

__all__ = [
    "ALIVE",
    "BLOCKED",
    "EMPTY",
    "NECROTIC",
    "Config",
    "Simulation",
    "solve_steady",
    "step_clock",
    "step_simple",
]
__version__ = "0.1.0"
