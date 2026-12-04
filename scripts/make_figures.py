"""Regenerate every figure and number quoted in the README.

    python scripts/make_figures.py [--out figures] [--seed 2026] [--quick]

`--quick` cuts the number of replicates; it is what continuous integration runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from tissueca import ALIVE, BLOCKED, EMPTY, NECROTIC, Config, Simulation, growth, solve_steady

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
HOURS_PER_STEP = 24 / 5  # a mean division delay of 5 steps stands for 24 h
P, TAU0, SIGMA = 0.3, 5.0, 1.25

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "legend.frameon": False,
    }
)


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def shape_figure(out: Path, rng: np.random.Generator, reps: int) -> None:
    """Colony outline against the diagonal weight p."""
    n, steps, values = 81, 30, (0.0, 0.4, 0.6, 1.0)
    centre = n // 2
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
    print("Colony shape after 30 clock-free steps (reach along diagonal / reach along axis)")
    for ax, p in zip(axes, values, strict=True):
        ratios = []
        for _ in range(reps):
            state = np.full((n, n), EMPTY, dtype=np.int8)
            state[centre, centre] = ALIVE
            for _ in range(steps):
                growth.step_simple(state, p, rng)
            alive = state == ALIVE
            axis = np.mean([alive[centre, :].sum(), alive[:, centre].sum()]) / 2
            diag = np.mean([np.diag(alive).sum(), np.diag(alive[:, ::-1]).sum()]) / 2 * np.sqrt(2)
            ratios.append(diag / axis)
        ax.imshow(alive, cmap=ListedColormap([SURFACE, BLUE]), interpolation="nearest")
        bare(ax)
        ax.set_title(f"p = {p:g}   diagonal / axis reach {np.mean(ratios):.2f}", fontsize=9)
        print(f"  p = {p:<4g} ratio {np.mean(ratios):.2f} ± {np.std(ratios, ddof=1):.2f}")
    fig.suptitle(
        "Without diagonal moves the colony is a diamond; any p ≥ 0.4 rounds it off",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "colony_shape.png", dpi=160)
    plt.close(fig)


def confluence(sites, shape, rng) -> int:
    state, clocks = growth.seed(shape, sites, TAU0, SIGMA, rng)
    return growth.time_to_confluence(state, clocks, P, TAU0, SIGMA, rng)


def seeding_figure(out: Path, rng: np.random.Generator, reps: int) -> None:
    """Time to confluence against seeding density and seed placement."""
    n = 100
    counts = np.array([4, 10, 30, 80, 200, 500])
    times = np.array(
        [
            [confluence(rng.integers(0, n, size=(k, 2)), (n, n), rng) for _ in range(reps)]
            for k in counts
        ]
    )
    days = times * HOURS_PER_STEP / 24
    mean, sd = days.mean(axis=1), days.std(axis=1, ddof=1)

    q, c = n // 4, n // 2
    layouts = {
        "Four corners": [(2, 2), (2, n - 3), (n - 3, 2), (n - 3, n - 3)],
        "Cluster at the centre": [(c - 1, c - 1), (c - 1, c + 1), (c + 1, c - 1), (c + 1, c + 1)],
        "Evenly spread": [(q, q), (q, 3 * q), (3 * q, q), (3 * q, 3 * q)],
    }
    layout_days = {
        name: np.array([confluence(sites, (n, n), rng) for _ in range(reps)]) * HOURS_PER_STEP / 24
        for name, sites in layouts.items()
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.fill_between(counts, mean - sd, mean + sd, color=BLUE, alpha=0.18, lw=0)
    ax1.plot(counts, mean, "-o", color=BLUE, lw=2, ms=6, mec=SURFACE, mew=1.5)
    for k, m in zip(counts[[0, -1]], mean[[0, -1]], strict=True):
        ax1.annotate(f"{m:.0f} d", (k, m), xytext=(0, 9), textcoords="offset points", ha="center")
    ax1.set_xscale("log")
    ax1.set_xticks(counts, [str(k) for k in counts])
    ax1.minorticks_off()
    ax1.set_ylim(0, None)
    ax1.set_xlabel(f"Cells seeded at random on a {n} × {n} grid")
    ax1.set_ylabel("Days to confluence")
    ax1.set_title("Denser seeding fills the scaffold sooner")

    names = list(layout_days)
    means = [layout_days[k].mean() for k in names]
    sds = [layout_days[k].std(ddof=1) for k in names]
    ax2.barh(names, means, xerr=sds, color=BLUE, height=0.55, ecolor=INK, capsize=3)
    for y, m in enumerate(means):
        ax2.text(m + max(sds) + 1, y, f"{m:.0f} d", va="center")
    ax2.invert_yaxis()
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(0, max(means) * 1.18)
    ax2.set_xlabel("Days to confluence, four seed cells")
    ax2.set_title("Where the cells start matters as much as how many")
    fig.text(
        0.01,
        0.01,
        f"Mean ± 1 s.d. over {reps} runs. One step = {HOURS_PER_STEP:g} h; p = {P}.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "seeding.png", dpi=160)
    plt.close(fig)

    print(f"Time to confluence, {n} x {n} grid, {reps} runs each (days, mean ± s.d.)")
    for k, m, s in zip(counts, mean, sd, strict=True):
        print(f"  {k:>4} random seeds: {m:5.1f} ± {s:.1f}")
    for name, m, s in zip(names, means, sds, strict=True):
        print(f"  {name:<22}: {m:5.1f} ± {s:.1f}")


def oxygen_figure(out: Path) -> None:
    """Numerical oxygen profiles against the analytic solutions."""
    n, phi2, kappa = 40, 1.0e-3, 0.25
    x = np.arange(n)
    length = n - 0.5
    weight = np.ones((3, n))
    zero = solve_steady(weight, phi2, kappa=None)[1]
    mm = solve_steady(weight, phi2, kappa=kappa)[1]
    m = 0.05
    first = solve_steady(weight, m**2 * 1e6, 1e6)[1]
    xs = np.linspace(0, n - 1, 300)
    zero_exact = 1 - phi2 * (length * xs - xs**2 / 2)
    first_exact = np.cosh(m * (length - xs)) / np.cosh(m * length)

    err_zero = np.abs(zero - (1 - phi2 * (length * x - x**2 / 2))).max()
    err_first = np.abs(first - np.cosh(m * (length - x)) / np.cosh(m * length)).max()
    print("Oxygen solver against analytic profiles (largest absolute error)")
    print(f"  zero-order uptake: {err_zero:.1e}   first-order uptake: {err_first:.1e}")
    print(f"  far-wall concentration: zero-order {zero[-1]:.3f}, Michaelis-Menten {mm[-1]:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    ax1.plot(xs, zero_exact, color=BLUE, lw=2, label="Zero-order, analytic")
    ax1.plot(x[::3], zero[::3], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, label="numerical")
    ax1.plot(xs, first_exact, color=ORANGE, lw=2, label="First-order, analytic")
    ax1.plot(x[::3], first[::3], "s", color=ORANGE, ms=6, mec=SURFACE, mew=1.5, label="numerical")
    ax1.set_title("The solver reproduces both analytic limits")
    ax1.set_xlabel("Distance from the inlet (grid spacings)")
    ax1.set_ylabel("Oxygen, relative to the inlet")
    ax1.legend(ncols=2, fontsize=8, loc="lower left")

    ax2.plot(x, zero, color=BLUE, lw=2)
    ax2.plot(x, mm, color=ORANGE, lw=2)
    ax2.text(x[-1], zero[-1] - 0.05, "zero-order uptake", ha="right", va="top")
    ax2.text(x[-1], mm[-1] + 0.12, "Michaelis–Menten uptake", ha="right")
    ax2.set_title("Saturable uptake leaves more oxygen in the depth")
    ax2.set_xlabel("Distance from the inlet (grid spacings)")
    ax2.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out / "oxygen_validation.png", dpi=160)
    plt.close(fig)


def necrosis_figure(out: Path, rng: np.random.Generator) -> None:
    """A colony outgrowing its oxygen supply."""
    cfg = Config(shape=(40, 40), phi2=0.02, inlet="all")
    sim = Simulation.start(cfg, [(20, 20)], rng)
    snapshots = {}
    for t in (45, 80, 160):
        sim.run(t - sim.time)
        snapshots[t] = (sim.state.copy(), sim.oxygen.copy())
    history = np.array(sim.history)
    onset = int(history[np.argmax(history[:, 2] > 0), 0])
    size_at_onset = int(history[onset - 1, 1])
    print("Oxygen-limited growth (40 x 40, oxygen from all edges, phi2 = 0.02)")
    print(
        f"  first necrosis at step {onset} ({onset * HOURS_PER_STEP / 24:.0f} d), "
        f"colony of {size_at_onset} cells"
    )
    print(
        f"  final state: {history[-1, 1]} living, {history[-1, 2]} necrotic "
        f"({history[-1, 2] / history[-1, 1:].sum():.0%} of the tissue)"
    )

    fig, axes = plt.subplots(
        1, 4, figsize=(12.5, 3.6), width_ratios=[1, 1, 1, 1.5], layout="constrained"
    )
    labels = ("Oxygen not limiting", "Core starts to die", "Living rim, necrotic core")
    for ax, (t, (state, oxygen)), label in zip(axes[:3], snapshots.items(), labels, strict=True):
        im = ax.imshow(oxygen, cmap="Blues", vmin=0.2, vmax=1.0, interpolation="nearest")
        overlay = np.full(state.shape + (4,), 0.0)
        overlay[state == ALIVE] = (0.04, 0.04, 0.04, 1.0)
        overlay[state == NECROTIC] = (0.92, 0.41, 0.20, 1.0)
        ax.imshow(overlay, interpolation="nearest")
        bare(ax)
        ax.set_title(f"Day {t * HOURS_PER_STEP / 24:.0f}\n{label}", fontsize=9)
    cbar = fig.colorbar(im, ax=axes[:3], orientation="horizontal", fraction=0.05, shrink=0.5)
    cbar.set_label("Oxygen, relative to the surrounding medium", color=MUTED)
    cbar.outline.set_visible(False)

    ax = axes[3]
    days = history[:, 0] * HOURS_PER_STEP / 24
    ax.plot(days, history[:, 1], color=INK, lw=2)
    ax.plot(days, history[:, 2], color=ORANGE, lw=2)
    ax.text(days[-1], history[-1, 1] + 40, "living cells", ha="right")
    ax.text(days[-1], history[-1, 2] + 40, "necrotic cells", ha="right")
    ax.set_xlabel("Days")
    ax.set_ylabel("Cells")
    ax.set_title("Cell counts\nGrowth stalls once the core starves", fontsize=9)
    ax.set_ylim(0, history[:, 1].max() * 1.15)
    fig.savefig(out / "necrotic_core.png", dpi=160)
    plt.close(fig)


def scaffold_figure(out: Path, rng: np.random.Generator, reps: int) -> None:
    """Share of the open sites a colony can reach, against the share of blocked sites."""
    n, steps = 60, 500
    fractions = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7])
    reached = np.empty((fractions.size, reps))
    example = {}
    for a, f in enumerate(fractions):
        for r in range(reps):
            state, clocks = growth.seed((n, n), [(n // 2, n // 2)], TAU0, SIGMA, rng)
            state[(rng.random((n, n)) < f) & (state == EMPTY)] = BLOCKED
            for _ in range(steps):
                growth.step_clock(state, clocks, P, TAU0, SIGMA, rng)
                if not (growth.has_free_neighbour(state) & (state == ALIVE)).any():
                    break
            reached[a, r] = (state == ALIVE).sum() / (state != BLOCKED).sum()
            if r == 0 and f in (0.2, 0.5, 0.65):
                example[f] = state.copy()
    mean, sd = reached.mean(axis=1), reached.std(axis=1, ddof=1)
    print(f"Scaffold: share of open sites colonised from one central cell ({reps} runs)")
    for f, m, s in zip(fractions, mean, sd, strict=True):
        print(f"  blocked {f:.2f}: {m:.2f} ± {s:.2f}")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), width_ratios=[1.35, 1, 1, 1])
    ax = axes[0]
    ax.fill_between(
        fractions, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=BLUE, alpha=0.18, lw=0
    )
    ax.plot(fractions, mean, "-o", color=BLUE, lw=2, ms=6, mec=SURFACE, mew=1.5)
    ax.axvline(1 - 0.407, color=MUTED, lw=1, ls=":")
    ax.text(
        1 - 0.407 - 0.02,
        0.18,
        "8-neighbour site\npercolation threshold",
        ha="right",
        color=MUTED,
        fontsize=8,
    )
    ax.set_xlabel("Share of sites blocked by the scaffold")
    ax.set_ylabel("Share of open sites colonised")
    ax.set_ylim(0, 1.05)
    ax.set_title("Colonisation collapses at the percolation threshold", fontsize=9)
    cmap = ListedColormap([SURFACE, INK, ORANGE, "#c3c2b7"])
    for ax, (f, state) in zip(axes[1:], example.items(), strict=True):
        ax.imshow(state, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        bare(ax)
        ax.set_title(f"{f:.0%} blocked", fontsize=9)
    fig.text(
        0.42,
        0.02,
        "Black: cells. Grey: scaffold. White: open sites never reached.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "scaffold.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="fewer replicates (for CI)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    reps = 3 if args.quick else 10
    shape_figure(args.out, rng, reps)
    seeding_figure(args.out, rng, reps)
    oxygen_figure(args.out)
    necrosis_figure(args.out, rng)
    scaffold_figure(args.out, rng, reps)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
