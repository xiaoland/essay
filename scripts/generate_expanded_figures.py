import json

if __package__:
    from . import generate_figures as style
else:
    import generate_figures as style

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


ARCHITECTURES = {
    "logistic_regression": "Logistic regression", "random_forest": "Random forest",
    "lightgbm": "LightGBM", "mlp": "MLP", "gru": "GRU", "lstm": "LSTM",
    "causal_transformer": "Causal Transformer",
}


def interval(ax, estimate, y, color, marker):
    point = 100 * estimate["difference"]
    lo, hi = (100 * bound for bound in estimate["ci_95"])
    ax.hlines(y, lo, hi, color=color, linewidth=1.35)
    ax.vlines([lo, hi], y - .056, y + .056, color=color, linewidth=1.1)
    ax.plot(point, y, marker=marker, color=color, markersize=5, linestyle="none")


def uci_figure(bench, output):
    fig, (gain, cost) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.suptitle("UCI · Exit ranking across seven architectures")
    gain.set(title="(a) Independent − Unified Exit AP", xlabel="AP difference (percentage points)")
    gain.set_yticks(range(len(ARCHITECTURES)), list(ARCHITECTURES.values()))
    gain.set_ylim(6.65, -.65)
    gain.axhspan(-.65, 3.5, color=style.BLUE, alpha=.055)
    gain.axhspan(3.5, 6.65, color=style.ORANGE, alpha=.055)
    gain.axhline(3.5, color=style.GRID)
    gain.axvline(0, color=style.GRAY, linestyle=":")
    gain.grid(axis="x")
    for i, name in enumerate(ARCHITECTURES):
        run = bench[name]
        control = run.get("current_interaction_only")
        delta = run["paired_session_ap_bootstrap"]["differences_vs_unified"]["independent_exit"]
        interval(gain, delta, i - .15 if control else i, style.ORANGE if control else style.BLUE, "o")
        if control:
            delta = control["paired_session_ap_bootstrap"]["differences_vs_unified"]["independent_exit"]
            interval(gain, delta, i + .15, style.PURPLE, "^")
    gain.legend(handles=[
        Line2D([], [], marker="o", color=style.BLUE, label="Tabular"),
        Line2D([], [], marker="o", color=style.ORANGE, label="Sequence · full prefix"),
        Line2D([], [], marker="^", color=style.PURPLE, label="Sequence · one token"),
    ], loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2, title="95% session-clustered intervals", fontsize=8)

    cost.set(title="(b) Exit AP vs. fit time", xlabel="Per-head CPU fit time (s, log scale)", ylabel="Exit AP", xscale="log")
    cost.grid(axis="y")
    coordinates = {}
    for mode, color, marker, label in (
        ("unified", style.BLUE, "o", "Unified"),
        ("independent_exit", style.ORANGE, "s", "Independent"),
        ("joint", style.GREEN, "^", "Joint"),
    ):
        for name, run in bench.items():
            if mode in run["exit_ap"]:
                coordinates[(name, mode)] = run["runtime_by_fit"][mode]["train_seconds"], run["exit_ap"][mode]
        points = [point for (_, head), point in coordinates.items() if head == mode]
        cost.scatter(*zip(*points), color=color, marker=marker, s=34, label=label, zorder=3)
    frontier, best = [], -np.inf
    for seconds, ap in sorted(coordinates.values()):
        if ap > best:
            frontier.append((seconds, ap))
            best = ap
    cost.plot(*zip(*frontier), color=style.GRAY, linewidth=1, linestyle="--", label="Empirical Pareto frontier")
    for key, label, offset, align in (
        (("lightgbm", "independent_exit"), "Independent LightGBM", (9, 12), "left"),
        (("lstm", "unified"), "Unified LSTM", (-9, 14), "right"),
    ):
        cost.annotate(label, coordinates[key], xytext=offset, textcoords="offset points", ha=align, fontsize=8,
                      arrowprops={"arrowstyle": "-", "color": style.GRAY, "linewidth": .7})
    cost.set_ylim(.203, .233)
    cost.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2, fontsize=8)
    style.save(fig, output, "fig5_uci_7models.png")


def extensions_figure(extensions, output):
    fig, (scale, errors) = plt.subplots(1, 2, figsize=(11.8, 5.1), layout="constrained")
    fig.suptitle("REES46 · Training-size scaling and next-category errors")
    runs = extensions["training_size_scaling"]["scales"]
    x = np.arange(len(runs))
    unified = [run["unified_exit_ap"] for run in runs.values()]
    independent = [run["independent_exit_ap"] for run in runs.values()]
    scale.plot(x, unified, "o-", color=style.BLUE, label="Unified")
    scale.plot(x, independent, "s-", color=style.ORANGE, label="Independent")
    scale.fill_between(x, unified, independent, color=style.ORANGE, alpha=.11)
    for i, run in enumerate(runs.values()):
        gap = 100 * run["paired_user_exit_ap_bootstrap"]["delta_exit_ap"]
        scale.text(i, (unified[i] + independent[i]) / 2, f"+{gap:.2f}", ha="center", va="center",
                   fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": .8, "alpha": .85})
    scale.set(title="(a) Exit AP on the fixed bucket-1 test set", ylabel="Exit AP", xlabel="Training scale · interactions")
    scale.set_xticks(x, [f"{i + 1}×\n{v['train_interactions']:,}" for i, v in enumerate(runs.values())])
    scale.set_ylim(.242, .272)
    scale.grid(axis="y")
    scale.legend(loc="lower left", title="Labels show AP gaps (pp)", fontsize=8)

    rows = sorted(extensions["category_error_decomposition"]["classes"], key=lambda row: row["f1_difference_d_minus_b"])
    y = np.arange(len(rows))
    changes = [row["f1_difference_d_minus_b"] * 100 for row in rows]
    errors.barh(y, changes, color=[style.ORANGE if row["class"] == "other" else style.BLUE for row in rows])
    errors.axvline(0, color=style.GRAY, linestyle=":")
    errors.set(title="(b) Class F1 change with the same exit head", xlabel="F1 difference · D − B (percentage points)")
    errors.set_yticks(y, [row["class"] for row in rows])
    errors.invert_yaxis()
    errors.set_xlim(min(changes) - .7, max(changes) + 1.2)
    errors.grid(axis="x")
    other = next(row for row in rows if row["class"] == "other")
    i = rows.index(other)
    errors.text(changes[i] / 2, i, f"{changes[i]:.2f} F1 pp  ·  {100 * other['macro_f1_contribution']:.2f} Macro-F1 pp",
                ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    style.save(fig, output, "fig6_scaling_and_error.png")


def cross_platform_figure(uci, rees, extensions, otto, output):
    fig, (exit_ax, cart_ax) = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    fig.suptitle("Cross-platform evaluation · Exit ranking and first-cart screening")
    tasks = (
        ("UCI · Next category", uci["factorial"], "paired_session_bootstrap"),
        ("REES46 · Next category", rees, "paired_user_bootstrap"),
        ("REES46 · Next action", extensions["next_action"]["weights"], "paired_user_bootstrap"),
        ("OTTO · Next action", otto["weights"], "paired_session_bootstrap"),
    )
    for i, (_, modes, key) in enumerate(tasks):
        for mode, color, marker, offset in (
            ("unweighted", style.BLUE, "o", -.13), ("balanced", style.ORANGE, "s", .13),
        ):
            interval(exit_ax, modes[mode][key]["exit_ap_independent_minus_unified"], i + offset, color, marker)
    exit_ax.set(title="(a) Independent − Unified Exit AP", xlabel="AP difference (percentage points)")
    exit_ax.set_yticks(range(len(tasks)), [task[0] for task in tasks])
    exit_ax.set_ylim(3.55, -.55)
    exit_ax.axvline(0, color=style.GRAY, linestyle=":")
    exit_ax.grid(axis="x")
    exit_ax.legend(handles=[
        Line2D([], [], color=style.BLUE, marker="o", label="Unweighted"),
        Line2D([], [], color=style.ORANGE, marker="s", label="Balanced"),
    ], loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2, title="95% clustered intervals", fontsize=8)

    rees_carts = rees["unweighted"]["first_cart"]
    otto_carts = otto["weights"]["unweighted"]["first_cart"]
    platforms = (
        (rees_carts["rankings"], rees_carts["splits"]["test"]["non_purchase_rate"]),
        (otto_carts["ranking"], otto_carts["test_non_purchase_rate"]),
    )
    x = np.arange(len(platforms))
    w = .22
    for j, (key, color, label) in enumerate((
        ("UnifExit", style.BLUE, "Unified Exit"),
        ("IndepExit", style.ORANGE, "Independent Exit"),
        ("DirectNP", style.GREEN, "Direct Non-Purchase"),
    )):
        bars = cart_ax.bar(x + (j - 1) * w, [rates[key]["10"]["non_purchase_rate"] for rates, _ in platforms],
                          w, color=color, label=label)
        for bar, (_, baseline) in zip(bars, platforms):
            rate = bar.get_height()
            below = rate < baseline
            cart_ax.annotate(f"{rate:.1%}", (bar.get_x() + bar.get_width() / 2, rate),
                             xytext=(0, -4 if below else 3), textcoords="offset points", ha="center",
                             va="top" if below else "bottom", color="white" if below else style.TEXT, fontsize=8)
    for i, (_, baseline) in enumerate(platforms):
        cart_ax.hlines(baseline, i - .38, i + .38, colors=style.TEXT, linestyles="--", linewidth=1.2,
                       label="Test baseline" if i == 0 else None)
    cart_ax.set(title="(b) First cart · Top 10%, unweighted", ylabel="Non-purchase rate", ylim=(0, .78))
    cart_ax.set_xticks(x, ["REES46", "OTTO"])
    cart_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    cart_ax.grid(axis="y")
    cart_ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2, fontsize=8)
    style.save(fig, output, "fig7_cross_platform_summary.png")


def main():
    uci, rees, extensions, models, otto = (
        json.loads((style.ROOT / "results" / f"formal_{name}.json").read_text(encoding="utf-8"))
        for name in ("uci", "rees46", "rees46_extensions", "uci_models", "otto")
    )
    output = style.ROOT / "figures"
    output.mkdir(exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": style.TEXT,
        "axes.labelcolor": style.TEXT, "axes.edgecolor": style.GRID, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": style.GRAY, "ytick.color": style.GRAY, "figure.titlesize": 13,
        "figure.titleweight": "bold", "grid.color": style.GRID, "grid.linewidth": .7,
        "legend.frameon": False,
    }):
        uci_figure(models["architectures"], output)
        extensions_figure(extensions, output)
        cross_platform_figure(uci, rees["primary"]["weights"], extensions, otto, output)
    print(f"Saved three {style.DPI}-dpi expanded figures to {output}")


if __name__ == "__main__":
    main()
