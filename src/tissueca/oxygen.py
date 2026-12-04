"""Steady-state oxygen field on the grid.

Oxygen diffuses in from the inlet, held at a fixed concentration, and is
consumed by cells. The inlet is either the left column of the grid
(``inlet="left"``, a scaffold perfused from one side) or the medium surrounding
all four edges (``inlet="all"``, a spheroid bathed in medium).

With concentration scaled by the inlet value, c = C / C0, and lengths in grid
spacings, the balance on each site is

    laplacian(c) = phi2 * w * f(c)

where ``w`` is the local consumption weight (1 for a living cell, 0 for an
empty site), ``phi2 = dx**2 * n_cell * Vmax / (D * C0)`` is a squared Thiele
modulus, and ``f`` is the uptake law:

* Michaelis-Menten, ``f(c) = c / (kappa + c)`` with ``kappa = Km / C0``;
* zero-order, ``f(c) = 1`` (pass ``kappa=None``), the limit Km -> 0.

With ``inlet="left"`` the top, bottom and right edges are zero-flux. The
Michaelis-Menten problem is nonlinear; it is solved by Picard iteration, each
iterate being one sparse linear solve.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


@lru_cache(maxsize=8)
def _operator(ny: int, nx: int, inlet: str) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Negative Laplacian on the unknown sites and the right-hand side from the inlet."""

    def second_difference(m: int, dirichlet_low: bool, dirichlet_high: bool) -> sparse.csr_matrix:
        # A zero-flux end has one neighbour (diagonal 1); an inlet end has two (diagonal 2).
        main = np.full(m, 2.0)
        if not dirichlet_low:
            main[0] -= 1.0
        if not dirichlet_high:
            main[-1] -= 1.0
        return sparse.diags([-np.ones(m - 1), main, -np.ones(m - 1)], [-1, 0, 1], format="csr")

    if inlet == "left":
        n = nx - 1  # column 0 is the inlet, its value is known
        ax, ay = second_difference(n, True, False), second_difference(ny, False, False)
        rhs = np.zeros((ny, n))
        rhs[:, 0] = 1.0
    elif inlet == "all":
        n = nx
        ax, ay = second_difference(n, True, True), second_difference(ny, True, True)
        rhs = np.zeros((ny, n))
        rhs[:, 0] += 1.0
        rhs[:, -1] += 1.0
        rhs[0, :] += 1.0
        rhs[-1, :] += 1.0
    else:
        raise ValueError("inlet must be 'left' or 'all'")
    a = sparse.kron(sparse.identity(ny), ax) + sparse.kron(ay, sparse.identity(n))
    return a.tocsc(), rhs.ravel()


def solve_steady(
    weight: np.ndarray,
    phi2: float,
    kappa: float | None = 0.25,
    inlet: str = "left",
    initial: np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> np.ndarray:
    """Dimensionless oxygen concentration on every site.

    `initial` is an optional starting guess for the Picard iteration, typically
    the field from the previous time step.
    """
    weight = np.asarray(weight, dtype=float)
    if weight.ndim != 2 or weight.shape[1] < 2:
        raise ValueError("weight must be a 2-D array with at least two columns")
    if phi2 < 0 or (weight < 0).any():
        raise ValueError("phi2 and weight must be non-negative")
    ny, nx = weight.shape
    a, rhs = _operator(ny, nx, inlet)
    first = 1 if inlet == "left" else 0  # first unknown column
    sink = phi2 * weight[:, first:].ravel()
    if not sink.any():  # nothing consumes oxygen: the field is uniform
        return np.ones((ny, nx))

    if kappa is None:
        inner = spsolve(a, rhs - sink)
    else:
        inner = np.ones(sink.size) if initial is None else initial[:, first:].ravel().copy()
        for _ in range(max_iter):
            # Uptake written as k(c_old) * c keeps the system linear and c positive.
            k = sink / (kappa + inner)
            new = spsolve((a + sparse.diags(k)).tocsc(), rhs)
            converged = np.max(np.abs(new - inner)) < tol
            inner = new
            if converged:
                break
        else:
            raise RuntimeError("Picard iteration did not converge")

    c = np.ones((ny, nx))
    c[:, first:] = inner.reshape(ny, nx - first)
    return c
