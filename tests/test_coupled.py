import numpy as np

from tissueca import ALIVE, BLOCKED, NECROTIC, Config, Simulation

CENTRE = [(12, 12)]


def run(config, seed=0, steps=110):
    return Simulation.start(config, CENTRE, np.random.default_rng(seed)).run(steps)


def test_same_seed_same_run():
    cfg = Config(shape=(25, 25), phi2=0.03, inlet="all")
    a, b = run(cfg, steps=60), run(cfg, steps=60)
    assert np.array_equal(a.state, b.state)
    assert a.history == b.history


def test_no_consumption_means_no_necrosis_and_full_colonisation():
    sim = run(Config(shape=(25, 25), phi2=0.0))
    assert (sim.state == NECROTIC).sum() == 0
    assert (sim.state == ALIVE).all()


def test_starved_colony_develops_a_necrotic_core():
    sim = run(Config(shape=(25, 25), phi2=0.06, inlet="all"))
    dead = np.argwhere(sim.state == NECROTIC)
    alive = np.argwhere(sim.state == ALIVE)
    assert len(dead) > 20
    distance = lambda sites: np.abs(sites - 12).max(axis=1).mean()  # noqa: E731
    assert distance(dead) < distance(alive)  # the dead are inside, the living on the rim


def test_necrosis_only_happens_below_the_threshold():
    cfg = Config(shape=(25, 25), phi2=0.06, inlet="all")
    sim = Simulation.start(cfg, CENTRE, np.random.default_rng(1))
    for _ in range(80):
        before, oxygen = sim.state.copy(), sim.oxygen.copy()
        sim.step()
        died = (before == ALIVE) & (sim.state == NECROTIC)
        assert (oxygen[died] <= cfg.threshold).all()


def test_scaffold_is_never_colonised_and_history_is_complete():
    cfg = Config(shape=(25, 25), phi2=0.0, blocked_fraction=0.3)
    sim = Simulation.start(cfg, CENTRE, np.random.default_rng(2))
    scaffold = sim.state == BLOCKED
    assert 0.2 < scaffold.mean() < 0.4
    sim.run(50)
    assert (sim.state[scaffold] == BLOCKED).all()
    assert [t for t, _, _ in sim.history] == list(range(51))
