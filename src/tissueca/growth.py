"""Division rules of the automaton.

A site is EMPTY, ALIVE, NECROTIC (a dead cell that still occupies its site) or
BLOCKED (scaffold material that no cell can enter). A living cell divides by
placing a daughter on one of its free neighbours among the eight surrounding
sites. Axis neighbours (N, S, E, W) carry weight 1 and diagonal neighbours
weight ``p``, so ``p = 0`` gives a 4-neighbour automaton and ``p = 1`` an
isotropic 8-neighbour one.

Cells are visited one at a time in random order, and a daughter placed early
in a step is visible to the cells visited after it. Two cells therefore never
claim the same site.
"""

from __future__ import annotations

import numpy as np

EMPTY, ALIVE, NECROTIC, BLOCKED = 0, 1, 2, 3

_AXIS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAGONAL = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def has_free_neighbour(state: np.ndarray) -> np.ndarray:
    """Boolean mask of sites with at least one EMPTY site among their 8 neighbours."""
    padded = np.pad(state, 1, constant_values=BLOCKED) == EMPTY
    ny, nx = state.shape
    out = np.zeros(state.shape, dtype=bool)
    for di, dj in _AXIS + _DIAGONAL:
        out |= padded[1 + di : 1 + di + ny, 1 + dj : 1 + dj + nx]
    return out


def choose_free_neighbour(
    state: np.ndarray, i: int, j: int, p: float, rng: np.random.Generator
) -> tuple[int, int] | None:
    """Pick a free neighbour of (i, j) with the axis/diagonal weighting, or None."""
    ny, nx = state.shape
    sites: list[tuple[int, int]] = []
    weights: list[float] = []
    for offsets, weight in ((_AXIS, 1.0), (_DIAGONAL, p)):
        if weight <= 0.0:
            continue
        for di, dj in offsets:
            a, b = i + di, j + dj
            if 0 <= a < ny and 0 <= b < nx and state[a, b] == EMPTY:
                sites.append((a, b))
                weights.append(weight)
    if not sites:
        return None
    u = rng.random() * sum(weights)
    for site, weight in zip(sites, weights, strict=True):
        u -= weight
        if u < 0.0:
            return site
    return sites[-1]


def draw_clocks(n: int, tau0: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Division delays in time steps: Normal(tau0, sigma) truncated to integers >= 1."""
    return np.maximum(1, rng.normal(tau0, sigma, size=n).astype(int))


def step_simple(state: np.ndarray, p: float, rng: np.random.Generator) -> int:
    """One step without clocks: every cell alive at the start tries to divide once.

    Modifies `state` in place and returns the number of divisions.
    """
    movers = np.argwhere((state == ALIVE) & has_free_neighbour(state))
    births = 0
    for i, j in rng.permutation(movers):
        target = choose_free_neighbour(state, i, j, p, rng)
        if target is not None:
            state[target] = ALIVE
            births += 1
    return births


def step_clock(
    state: np.ndarray,
    clocks: np.ndarray,
    p: float,
    tau0: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One step with per-cell division clocks.

    Every living cell's clock decreases by one. A cell whose clock reaches
    zero tries to divide, then draws a new delay whether or not it found room.
    The daughter draws its own delay. Modifies `state` and `clocks` in place
    and returns the (row, column) of each parent that divided.
    """
    alive = state == ALIVE
    clocks[alive] -= 1
    due = alive & (clocks <= 0)
    parents = []
    for i, j in rng.permutation(np.argwhere(due & has_free_neighbour(state))):
        target = choose_free_neighbour(state, i, j, p, rng)
        if target is not None:
            state[target] = ALIVE
            clocks[target] = draw_clocks(1, tau0, sigma, rng)[0]
            parents.append((i, j))
    clocks[due] = draw_clocks(int(due.sum()), tau0, sigma, rng)
    return np.array(parents, dtype=int).reshape(-1, 2)


def seed(shape: tuple[int, int], sites, tau0: float, sigma: float, rng: np.random.Generator):
    """Empty grid with living cells at `sites`; returns (state, clocks)."""
    state = np.full(shape, EMPTY, dtype=np.int8)
    clocks = np.zeros(shape, dtype=int)
    rows, cols = np.asarray(sites, dtype=int).reshape(-1, 2).T
    state[rows, cols] = ALIVE
    clocks[rows, cols] = draw_clocks(rows.size, tau0, sigma, rng)
    return state, clocks


def time_to_confluence(
    state: np.ndarray,
    clocks: np.ndarray,
    p: float,
    tau0: float,
    sigma: float,
    rng: np.random.Generator,
    max_steps: int = 10_000,
) -> int:
    """Number of steps until no EMPTY site is left."""
    for t in range(1, max_steps + 1):
        step_clock(state, clocks, p, tau0, sigma, rng)
        if not (state == EMPTY).any():
            return t
    raise RuntimeError(f"no confluence after {max_steps} steps")
