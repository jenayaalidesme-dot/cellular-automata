# Growing bone tissue on a grid

**A stochastic cellular automaton of cell colonies growing in a porous scaffold, coupled
to oxygen diffusion. It shows how seeding, oxygen supply and scaffold structure each
limit how much living tissue you get.**

Tissue engineering grows cells on a porous matrix inside a perfusion bioreactor, to
produce bone substitutes when the body cannot repair a defect on its own. Three things
decide whether the construct is viable: where and how densely the cells are seeded,
whether oxygen reaches the middle, and how open the matrix is. This repository models
each one and measures its effect.

![A colony outgrowing its oxygen supply](figures/necrotic_core.png)

## Results

### 1. Oxygen: a colony that grows too large kills its own core

Oxygen diffuses in from the surrounding medium and is consumed by living cells with
Michaelis–Menten kinetics. A cell that comes to divide in oxygen below a threshold dies
instead. Nothing in the rules mentions a "core": the living rim around a necrotic centre
in the figure above emerges from the coupling.

- Necrosis starts on day 12, when the colony has reached about 310 cells.
- Growth stops at 1 315 living cells; 18% of the tissue is necrotic.

### 2. Seeding: placement matters as much as number

![Seeding](figures/seeding.png)

- From 4 to 500 randomly placed cells on a 100 × 100 grid, time to confluence falls
  from 55 to 9 days.
- Four cells spread evenly reach confluence in 32 days. The same four cells in the
  corners or clustered at the centre take 56 to 58 days, about as long as four cells
  dropped at random.

Times assume a mean division delay of 24 h, set to five time steps.

### 3. Scaffold: colonisation fails abruptly, not gradually

![Scaffold](figures/scaffold.png)

A colony started from one cell reaches at least 96% of the open sites as long as no
more than half the sites are blocked, then 44% at 60% blocked and 7% at 65%. The
collapse sits at the site-percolation threshold of the 8-neighbour square lattice
(open fraction 0.407), which is what the model should give, since cells move between
any two adjacent open sites. A scaffold design therefore has a hard limit rather than
a trade-off.

### 4. Neighbourhood rule: what the diagonal weight does

![Colony shape](figures/colony_shape.png)

A cell places its daughter on a free neighbour, with weight 1 for the four axis
neighbours and weight `p` for the four diagonals. Only `p = 0` changes the shape
qualitatively.

## Is the oxygen solver right?

![Oxygen solver validation](figures/oxygen_validation.png)

The steady diffusion–reaction equation is solved by finite differences: one sparse
linear solve for zero-order uptake, and a Picard iteration for Michaelis–Menten uptake.
Two limits have closed-form solutions, and the tests compare against both:

| Uptake law | Analytic profile | Largest error on 40 sites |
|---|---|---|
| Zero-order | parabola | 1 × 10⁻¹⁴ |
| First-order (Kₘ ≫ C) | hyperbolic cosine | 5 × 10⁻⁵ |

The zero-order law is exact on the grid because the solution is quadratic. It also goes
negative once consumption exceeds supply, which is why the coupled model uses
Michaelis–Menten uptake.

## Model

| | |
|---|---|
| Site states | empty, living cell, necrotic cell, scaffold |
| Division | each cell carries a clock drawn from Normal(τ₀, σ), truncated to whole steps ≥ 1; at zero it divides into a free neighbour and redraws |
| Update order | cells are visited one at a time in random order, so two cells never claim the same site |
| Oxygen | ∇²c = φ² · w · c / (κ + c), with c scaled by the inlet concentration and φ² = Δx² n V_max / (D C₀) |
| Boundaries | inlet on one edge with zero flux elsewhere (perfused scaffold), or inlet on all four edges (spheroid in medium) |
| Necrosis | a cell whose clock expires where c ≤ threshold dies and keeps its site |

## Reproduce

```bash
git clone https://github.com/jenayaalidesme-dot/cellular-automata.git
cd cellular-automata
pip install -e ".[dev]"
pytest                           # 32 tests, about 6 s
python scripts/make_figures.py   # about 25 s; rewrites figures/ and prints every number above
```

All randomness flows from one seeded generator (`--seed`, default 2026), so figures and
numbers are identical from run to run. Continuous integration runs the linter, the
tests and a reduced version of the figure script on Python 3.10 and 3.12.

```python
import numpy as np
from tissueca import Config, Simulation

sim = Simulation.start(Config(phi2=0.02, inlet="all"), [(20, 20)], np.random.default_rng(0))
sim.run(160)
print(sim.history[-1])   # (time, living cells, necrotic cells)
```

## Layout

```
src/tissueca/
  growth.py     division rules, clocks, time to confluence
  oxygen.py     steady-state diffusion–reaction solver
  coupled.py    oxygen-limited growth in a scaffold
scripts/        make_figures.py
tests/          rule-level tests, analytic checks of the solver, properties of full runs
```

## Limits

- Two dimensions, one cell type, no migration and no cell death other than hypoxia.
- Oxygen is at steady state at every step, which assumes diffusion is fast compared
  with division. Scaffold sites do not hinder diffusion.
- φ², κ and the necrosis threshold are dimensionless and chosen to display the regimes,
  not fitted to a cell line. The 24 h division delay is a round figure; the original
  project estimated it from cell counts under the microscope.

## Background

The model comes from a first-year team project at CentraleSupélec (*Enseignement
d'Intégration* in bioengineering, on bone reconstruction), carried out with Bora
Ritossa, Bruno Vaccaro and Victoria Than Trong, which combined cell culture and counting
with simulation. This repository is my implementation of the simulation side. The
analytic validation of the solver, the replicated experiments and the percolation
analysis go beyond the original project.

## Licence

MIT. Jenaya Ali Desme.
