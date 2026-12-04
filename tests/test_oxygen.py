import numpy as np
import pytest

from tissueca import solve_steady

N = 40
X = np.arange(N)
LENGTH = N - 0.5  # the zero-flux wall sits half a spacing beyond the last site


def test_zero_order_uptake_matches_the_parabola_exactly():
    phi2 = 1e-3
    c = solve_steady(np.ones((3, N)), phi2, kappa=None)
    exact = 1 - phi2 * (LENGTH * X - X**2 / 2)
    assert c[1] == pytest.approx(exact, abs=1e-12)


def test_first_order_limit_matches_the_cosh_profile():
    # For kappa >> c, uptake is (phi2 / kappa) * c and the solution is a hyperbolic cosine.
    m, kappa = 0.05, 1e6
    c = solve_steady(np.ones((3, N)), m**2 * kappa, kappa)
    exact = np.cosh(m * (LENGTH - X)) / np.cosh(m * LENGTH)
    assert c[1] == pytest.approx(exact, abs=1e-4)


@pytest.mark.parametrize("inlet", ["left", "all"])
def test_without_cells_the_field_is_uniform(inlet):
    assert solve_steady(np.zeros((6, 9)), 0.5, inlet=inlet) == pytest.approx(np.ones((6, 9)))


def test_michaelis_menten_stays_positive_and_above_zero_order():
    weight = np.ones((5, N))
    mm = solve_steady(weight, 2e-3, kappa=0.25)
    zero_order = solve_steady(weight, 2e-3, kappa=None)
    assert zero_order.min() < 0  # the zero-order law overdraws oxygen at this modulus
    assert mm.min() > 0
    assert (mm >= zero_order - 1e-12).all()
    assert (np.diff(mm[2]) <= 1e-12).all()  # decreases away from the inlet


def test_more_cells_never_means_more_oxygen():
    rng = np.random.default_rng(0)
    few = (rng.random((20, 20)) < 0.2).astype(float)
    many = np.maximum(few, (rng.random((20, 20)) < 0.4).astype(float))
    assert (solve_steady(many, 0.02) <= solve_steady(few, 0.02) + 1e-9).all()


def test_all_edge_inlet_is_symmetric_and_lowest_at_the_centre():
    c = solve_steady(np.ones((21, 21)), 0.02, inlet="all")
    assert c == pytest.approx(c[::-1, :])
    assert c == pytest.approx(c.T)
    assert np.unravel_index(c.argmin(), c.shape) == (10, 10)


def test_warm_start_gives_the_same_field():
    weight = np.ones((10, 10))
    cold = solve_steady(weight, 0.05)
    warm = solve_steady(weight, 0.05, initial=np.full((10, 10), 0.3))
    assert warm == pytest.approx(cold, abs=1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weight": np.ones(5), "phi2": 0.1},
        {"weight": np.ones((3, 3)), "phi2": -1.0},
        {"weight": -np.ones((3, 3)), "phi2": 0.1},
        {"weight": np.ones((3, 3)), "phi2": 0.1, "inlet": "top"},
    ],
)
def test_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        solve_steady(**kwargs)
