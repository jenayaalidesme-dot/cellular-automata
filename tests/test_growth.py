import numpy as np
import pytest

from tissueca import ALIVE, BLOCKED, EMPTY, growth, step_clock, step_simple


def single_seed(n=21):
    state = np.full((n, n), EMPTY, dtype=np.int8)
    state[n // 2, n // 2] = ALIVE
    return state


def test_has_free_neighbour_on_a_full_and_an_empty_grid():
    assert not growth.has_free_neighbour(np.full((4, 4), ALIVE)).any()
    assert growth.has_free_neighbour(np.full((4, 4), EMPTY)).all()


def test_grid_edges_are_not_free_sites():
    state = np.full((1, 1), ALIVE)
    assert not growth.has_free_neighbour(state)[0, 0]
    assert growth.choose_free_neighbour(state, 0, 0, 1.0, np.random.default_rng(0)) is None


def test_one_step_from_one_cell_gives_two_cells():
    state = single_seed()
    assert step_simple(state, 0.5, np.random.default_rng(0)) == 1
    assert (state == ALIVE).sum() == 2


@pytest.mark.parametrize("seed", range(5))
def test_p_zero_never_uses_diagonals(seed):
    # With axis moves only, k steps cannot leave the diamond |di| + |dj| <= k.
    state, k = single_seed(), 6
    rng = np.random.default_rng(seed)
    for _ in range(k):
        step_simple(state, 0.0, rng)
    rows, cols = np.nonzero(state == ALIVE)
    assert (np.abs(rows - 10) + np.abs(cols - 10)).max() <= k


def test_diagonal_weight_matches_its_definition():
    # One free axis site and one free diagonal site: the diagonal is chosen with p / (1 + p).
    state = np.full((3, 3), BLOCKED, dtype=np.int8)
    state[1, 1], state[0, 1], state[0, 0] = ALIVE, EMPTY, EMPTY
    rng = np.random.default_rng(0)
    p, n = 0.3, 20_000
    hits = sum(growth.choose_free_neighbour(state, 1, 1, p, rng) == (0, 0) for _ in range(n))
    expected = p / (1 + p)
    assert abs(hits / n - expected) < 4 * np.sqrt(expected * (1 - expected) / n)


def test_population_at_most_doubles_and_never_shrinks():
    state = single_seed()
    rng = np.random.default_rng(1)
    previous = 1
    for _ in range(8):
        step_simple(state, 0.6, rng)
        now = int((state == ALIVE).sum())
        assert previous <= now <= 2 * previous
        previous = now


def test_blocked_sites_are_never_colonised():
    rng = np.random.default_rng(2)
    state = single_seed()
    blocked = (rng.random(state.shape) < 0.3) & (state == EMPTY)
    state[blocked] = BLOCKED
    for _ in range(40):
        step_simple(state, 0.3, rng)
    assert (state[blocked] == BLOCKED).all()


def test_clock_delays_are_positive_integers():
    delays = growth.draw_clocks(10_000, 5.0, 1.25, np.random.default_rng(0))
    assert delays.min() >= 1
    assert np.issubdtype(delays.dtype, np.integer)
    assert delays.mean() == pytest.approx(4.5, abs=0.1)  # truncation shifts the mean by 1/2


def test_no_division_before_the_clock_expires():
    rng = np.random.default_rng(0)
    state, clocks = growth.seed((9, 9), [(4, 4)], 5.0, 1.25, rng)
    clocks[4, 4] = 3
    for _ in range(2):
        assert len(step_clock(state, clocks, 0.3, 5.0, 1.25, rng)) == 0
    assert len(step_clock(state, clocks, 0.3, 5.0, 1.25, rng)) == 1
    assert (state == ALIVE).sum() == 2
    assert clocks[4, 4] >= 1


def test_confluence_time_is_reproducible_and_seed_dependent():
    def run(seed):
        rng = np.random.default_rng(seed)
        state, clocks = growth.seed((20, 20), [(10, 10)], 5.0, 1.25, rng)
        return growth.time_to_confluence(state, clocks, 0.3, 5.0, 1.25, rng)

    assert run(3) == run(3)
    assert len({run(s) for s in range(8)}) > 1


def test_more_seeds_reach_confluence_sooner():
    def mean_time(n_seeds):
        times = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            sites = rng.integers(0, 30, size=(n_seeds, 2))
            state, clocks = growth.seed((30, 30), sites, 5.0, 1.25, rng)
            times.append(growth.time_to_confluence(state, clocks, 0.3, 5.0, 1.25, rng))
        return np.mean(times)

    assert mean_time(40) < mean_time(2)
