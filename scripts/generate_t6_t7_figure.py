import json

if __package__:
    from . import generate_figures as style
else:
    import generate_figures as style

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle


PLATFORMS = {"uci": "UCI", "rees46": "REES46", "otto": "OTTO", "coveo": "Coveo"}
SOURCES = {**PLATFORMS, "pooled_natural": "Multi-Nat", "pooled_equal": "Multi-Eq"}


def pooled_panel(ax, contrasts):
    comparisons = (
        ("pooled_natural_minus_local", "Pooled Natural − Local", style.BLUE, "o"),
        ("pooled_equal_minus_local", "Pooled Equal-Weight − Local", style.PURPLE, "s"),
        ("equal_volume_external_minus_equal_volume_local",
         "Equal-Vol External − Equal-Vol Local", style.ORANGE, "D"),
    )
    ax.axhline(0, color=style.GRAY, linewidth=.9, linestyle="--")
    for offset, (key, label, color, marker) in zip((-.13, 0, .13), comparisons):
        x, ap, lo, hi = [], [], [], []
        for index, budget in enumerate((1, 10, 100)):
            entry = contrasts.get(f"{budget}/{key}")
            if entry is None and budget == 100 and key.startswith("equal_volume_"):
                continue
            x.append(index + offset)
            ap.append(100 * entry["difference"])
            lo.append(100 * entry["ci_95"][0])
            hi.append(100 * entry["ci_95"][1])
        ax.errorbar(x, ap, yerr=[np.subtract(ap, lo), np.subtract(hi, ap)], fmt=marker,
                    color=color, markersize=5, capsize=3, linewidth=1.4, label=label)
    ax.set(xlabel="Target training groups used",
           ylabel="Exit AP difference (pp)", xlim=(-.45, 2.45))
    ax.set_xticks(range(3), ("1%", "10%", "100%"))
    ax.grid(axis="y")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0, fontsize=8)
    ax.set_title("A  |  T6 · Pooled training", loc="left", y=1.20)


def transfer_panel(fig, ax, common_exit):
    values = np.full((len(SOURCES), len(PLATFORMS)), np.nan)
    for column, target in enumerate(PLATFORMS):
        for row, source in enumerate(SOURCES):
            if source != target:
                entry = common_exit[target]["contrasts"][f"transfer/{source}_minus_local100"]
                values[row, column] = 100 * entry["difference"]
    limit = np.ceil(np.nanmax(np.abs(values)))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = LinearSegmentedColormap.from_list("transfer", ["#a4321d", "#fffaf7", "#13745b"])
    cmap.set_bad(style.GRID)
    mesh = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for (row, column), value in np.ndenumerate(values):
        positive = value > 0
        if positive:
            ax.add_patch(Rectangle((column - .47, row - .44), .94, .88, fill=False,
                                   edgecolor=style.GREEN, linewidth=1.5))
        label = "—" if np.isnan(value) else f"{value:+.2f}"
        color = "white" if abs(value) > .67 * limit else style.GREEN if positive else style.TEXT
        ax.text(column, row, label, ha="center", va="center", color=color,
                fontweight="bold" if positive or column == len(PLATFORMS) - 1 else "normal")
    ax.set_xticks(range(len(PLATFORMS)), list(PLATFORMS.values()))
    ax.set_yticks(range(len(SOURCES)), list(SOURCES.values()))
    ax.set_xticks(np.arange(len(PLATFORMS) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(SOURCES) + 1) - .5, minor=True)
    ax.set(xlabel="Held-out target platform", ylabel="Training source")
    ax.set_title("B  |  T7 · Strict held-out transfer", loc="left", y=1.20)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.axhline(len(PLATFORMS) - .5, color=style.GRAY, linewidth=1.1)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(mesh, ax=ax, fraction=.055, pad=.035, label="Exit AP vs. local 100% (pp)")


def main():
    path = style.ROOT / "results/formal_cross_platform.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    output = style.ROOT / "figures"
    name = "fig8_t6_t7_cross_platform.png"
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": style.TEXT,
        "axes.labelcolor": style.TEXT, "axes.edgecolor": style.GRID, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": style.GRAY, "ytick.color": style.GRAY, "grid.color": style.GRID,
        "legend.frameon": False, "figure.titleweight": "bold",
    }):
        fig, (pooled, transfer) = plt.subplots(1, 2, figsize=(11, 5.5))
        fig.subplots_adjust(left=.075, right=.93, bottom=.185, top=.78, wspace=.47)
        fig.suptitle("Exit prediction across four e-commerce platforms", x=.075, y=.97, ha="left")
        pooled_panel(pooled, data["common_exit_equal_platform_mean"]["contrasts"])
        transfer_panel(fig, transfer, data["common_exit"])
        fig.text(.075, .069, "A: Four targets weighted equally; bars show 95% paired cluster bootstrap CIs. "
                 "Equal-volume control is not run at 100%.", color=style.GRAY, fontsize=8)
        fig.text(.075, .034, "B: Green outlines mark positive differences. Diagonal cells are not transfers. "
                 "Multi-Nat / Multi-Eq use all other platforms with natural / equal weights.", color=style.GRAY, fontsize=8)
        style.save(fig, output, name)
    print(f"Saved {style.DPI}-dpi figure to {output / name}")


if __name__ == "__main__":
    main()
