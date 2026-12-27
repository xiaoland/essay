import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
DPI = 300
WEIGHTS = {"unweighted": "Unweighted", "balanced": "Balanced"}
BLUE = "#1766a6"
ORANGE = "#ba4e16"
GREEN = "#13745b"
PURPLE = "#73489c"
GRAY = "#596675"
TEXT = "#1b2838"
GRID = "#e1e7ee"
WEIGHT_STYLES = {"unweighted": ("-", "o"), "balanced": ("--", "s")}


def save(fig, output, name):
    fig.savefig(output / name, dpi=DPI, facecolor="white")
    plt.close(fig)


def pr_figure(datasets, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.35), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Exit precision–recall on the formal test sets")
    for ax, (dataset, (modes, _, prevalence)) in zip(axes, datasets.items()):
        for model, cell, color in (("Unified", "A", BLUE), ("Independent", "B", ORANGE)):
            for mode, (linestyle, _) in WEIGHT_STYLES.items():
                run = modes[mode]
                curve = run["pr_curves"][model.lower()]
                ap = run["models"][cell]["exit_ap"]
                ax.plot(curve["recall"], curve["precision"], linestyle=linestyle, color=color,
                        label=f"{model} · {WEIGHTS[mode]} ({ap:.4f})")
        ax.axhline(prevalence, color=GRAY, linestyle=":", label=f"Exit prevalence ({prevalence:.3f})")
        ax.set(title=dataset, xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(title="Exit head · weights (AP)", loc="upper right", fontsize=8, title_fontsize=8)
    axes[0].set_ylabel("Precision")
    save(fig, output, "fig1_pr_curves.png")


def forest_figure(datasets, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.25), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Factorial contrasts with 95% clustered bootstrap intervals")
    all_bounds = [0.0]
    for ax, (dataset, (modes, boot_key, _)) in zip(axes, datasets.items()):
        ax.axvline(0, color=GRAY, linestyle=":", zorder=1)
        group = "sessions" if dataset == "UCI" else "users"
        ax.set(title=f"{dataset} · clustered by {group}", xlabel="Difference (percentage points)")
        for mode, color, offset in (("unweighted", BLUE, -0.15), ("balanced", ORANGE, 0.15)):
            boot = modes[mode][boot_key]
            cells = boot["macro_f1_differences"]
            contrasts = {"Exit AP · Independent − Unified": boot["exit_ap_independent_minus_unified"], **cells}
            for i, (label, measurement) in enumerate(contrasts.items()):
                lo, hi = (100 * x for x in measurement["ci_95"])
                point = 100 * measurement["difference"]
                all_bounds.extend((point, lo, hi))
                y = i + offset
                ax.hlines(y, lo, hi, color=color, linewidth=1.4)
                ax.vlines((lo, hi), y - .045, y + .045, color=color, linewidth=1.1)
                ax.plot(point, y, color=color, marker=WEIGHT_STYLES[mode][1], linestyle="none", markersize=5,
                        label=WEIGHTS[mode] if i == 0 else None)
        labels = [label if i == 0 else f"Macro-F1 · {label.replace('_indiv', ' (own τ)')}"
                  for i, label in enumerate(contrasts)]
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.axhline(.5, color=GRID, linewidth=.85)
        ax.grid(axis="x")
        ax.set_ylim(len(labels) - .55, -.55)
    axes[0].set_xlim(min(all_bounds) - .18, max(all_bounds) + .18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save(fig, output, "fig2_factorial_ci.png")


def subgroup_figure(datasets, output):
    fig, (depth_ax, action_ax) = plt.subplots(
        1, 2, figsize=(10.7, 4.25), sharey=True, width_ratios=(1.45, 1), layout="constrained",
    )
    fig.suptitle("Independent Exit AP gain by browsing depth and current action")
    depths = ("1", "2", "3–5", "6–10", "11+")
    depth_x = np.arange(len(depths))
    width = .19
    i = 0
    for dataset, color in (("UCI", BLUE), ("REES46", ORANGE)):
        for mode in WEIGHTS:
            groups = datasets[dataset][0][mode]["browsing_depth"]
            values = [100 * groups[d.replace("–", "-")]["exit_ap_difference"] for d in depths]
            depth_ax.bar(depth_x + (i - 1.5) * width, values, width, color=color, edgecolor=color,
                         facecolor=color if mode == "unweighted" else "white",
                         hatch=None if mode == "unweighted" else "///", label=f"{dataset} · {WEIGHTS[mode]}")
            i += 1
    actions = ("view", "cart", "purchase")
    action_x = np.arange(len(actions))
    for i, mode in enumerate(WEIGHTS):
        groups = datasets["REES46"][0][mode]["current_action"]
        values = [100 * groups[action]["exit_ap_difference"] for action in actions]
        action_ax.bar(action_x + (i - .5) * .32, values, .32, edgecolor=ORANGE,
                      color=ORANGE if mode == "unweighted" else "white",
                      hatch=None if mode == "unweighted" else "///")
    for ax in (depth_ax, action_ax):
        ax.axhline(0, color=GRAY, linewidth=.8)
        ax.grid(axis="y")
    depth_ax.set(title="Browsing depth", xlabel="Interactions seen so far", ylabel="Exit AP gain (percentage points)")
    depth_ax.set_xticks(depth_x, depths)
    action_ax.set(title="REES46 current action", xlabel="Merged interaction type")
    action_ax.set_xticks(action_x, [a.capitalize() for a in actions])
    handles, labels = depth_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    save(fig, output, "fig3_depth_and_action_subgroups.png")


def screening_figure(modes, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("First add-to-cart: non-purchase rate among selected sessions")
    cuts = (5, 10, 20)
    rankers = (
        ("UnifExit", "Unified Exit", BLUE, "o", "-"),
        ("IndepExit", "Independent Exit", ORANGE, "s", "--"),
        ("DirectNP", "Direct non-purchase", GREEN, "^", "-."),
        ("Hybrid", "Hybrid", PURPLE, "D", ":"),
    )
    for ax, (mode, label) in zip(axes, WEIGHTS.items()):
        cart = modes[mode]["first_cart"]
        base = cart["splits"]["test"]["non_purchase_rate"]
        alpha = cart["hybrid"]["alpha"]
        for key, name, color, marker, linestyle in rankers:
            values = [cart["rankings"][key][str(p)]["non_purchase_rate"] for p in cuts]
            ax.plot(cuts, values, label=name, color=color, marker=marker, linestyle=linestyle, markersize=5)
        ax.axhline(base, color=GRAY, linewidth=1, linestyle=(0, (4, 3)), label=f"Test baseline ({base:.1%})")
        ax.set(title=f"{label} · hybrid α = {alpha:.1f}", xlabel="Share of eligible test sessions selected")
        ax.set_xticks(cuts, [f"Top {p}%" for p in cuts])
        ax.grid(axis="y")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Non-purchase rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    save(fig, output, "fig4_first_cart_screening.png")


def main():
    uci = json.loads((ROOT / "results/formal_uci.json").read_text(encoding="utf-8"))
    rees = json.loads((ROOT / "results/formal_rees46.json").read_text(encoding="utf-8"))
    uci_test = uci["formal_splits"]["test"]
    datasets = {
        "UCI": (uci["factorial"], "paired_session_bootstrap", uci_test["target_counts"]["0"] / uci_test["clicks"]),
        "REES46": (rees["primary"]["weights"], "paired_user_bootstrap", rees["primary"]["splits"]["test"]["exit_rate"]),
    }
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
        "axes.labelcolor": TEXT, "axes.edgecolor": GRID, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": GRAY, "ytick.color": GRAY, "figure.titlesize": 13,
        "figure.titleweight": "bold", "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": .7, "legend.frameon": False,
    }):
        pr_figure(datasets, output)
        forest_figure(datasets, output)
        subgroup_figure(datasets, output)
        screening_figure(rees["primary"]["weights"], output)
    print(f"Saved four {DPI}-dpi PNG figures to {output}")


if __name__ == "__main__":
    main()
