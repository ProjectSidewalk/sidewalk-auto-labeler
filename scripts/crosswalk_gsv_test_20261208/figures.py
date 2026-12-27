"""Figures for the GSV Crosswalk E1 test (docs/crosswalk_gsv_test_20261208/RESULTS.md).

Reads only the committed ``score.json`` (no run files, no network, no GPU) and writes, beside it:

- ``fig_precision.png`` (200 dpi) and ``fig_precision.svg``: (a) precision as sent and after E1 per city and
  pooled, with the not-pre-registered worst case for the unsure cards; (b) the share of real crosswalks E1 keeps.
  Wilson 95% intervals; dashed lines are the Juneau freeze (0.958 precision, 0.967 real kept).
- ``fig_precision.csv``: every plotted number.

Byte-reproducible with the same matplotlib version (fixed SVG hash salt, no date metadata).

Usage::

    python scripts/crosswalk_gsv_test_20261208/figures.py            # default --dir docs/crosswalk_gsv_test_20261208
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

JUNEAU_PRECISION, JUNEAU_REAL_KEPT = 0.958, 0.967   # overnight E1 freeze, docs/overnight_crosswalk_20261208
GROUPS = [("teaneck", "Teaneck"), ("st-louis", "St. Louis"), ("pooled", "Pooled")]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def rows_from(score):
    """One row per (group, measure): k, n, p, lo, hi."""
    out = []
    for key, label in GROUPS:
        m = score["pooled"] if key == "pooled" else score["cities"][key]
        for measure, block in [("precision_as_sent", m["precision_as_sent"]),
                               ("precision_e1", m["precision_e1"]),
                               ("precision_e1_unsure_as_no", m["precision_e1_unsure_as_no"]),
                               ("real_kept", m["real_kept"])]:
            p, lo, hi = block["wilson"]
            out.append({"group": label, "measure": measure, "k": block["k"], "n": block["n"],
                        "p": p, "lo": lo, "hi": hi})
    return out


def draw(ax, rows, series, ref, ref_label):
    """series: [(measure, legend label, colour, marker, filled, x offset)]."""
    labels = [g for _, g in GROUPS]
    for measure, name, colour, marker, filled, dx in series:
        for i, g in enumerate(labels):
            r = next(r for r in rows if r["group"] == g and r["measure"] == measure)
            x = i + dx
            ax.errorbar(x, r["p"], yerr=[[r["p"] - r["lo"]], [r["hi"] - r["p"]]], fmt="none",
                        ecolor=colour, elinewidth=2, capsize=4, capthick=2, zorder=2)
            ax.plot(x, r["p"], marker=marker, markersize=9, color=colour, markeredgewidth=2,
                    markerfacecolor=colour if filled else "white", linestyle="none", zorder=3,
                    label=name if i == 0 else None)
            ax.annotate(f"{r['k']}/{r['n']}", (x, r["lo"]), textcoords="offset points", xytext=(0, -13),
                        ha="center", va="top", fontsize=8, color=INK)
    ax.axhline(ref, color=INK2, linestyle=(0, (5, 3)), linewidth=1.2, zorder=1, label=ref_label)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK, labelsize=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="docs/crosswalk_gsv_test_20261208", help="holds score.json; outputs go here")
    a = ap.parse_args()
    with open(os.path.join(a.dir, "score.json"), encoding="utf-8") as f:
        score = json.load(f)
    rows = rows_from(score)

    with open(os.path.join(a.dir, "fig_precision.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "measure", "k", "n", "p", "lo", "hi"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"svg.hashsalt": "crosswalk_gsv_test_20261208", "font.family": "DejaVu Sans"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    draw(ax1, rows, [("precision_as_sent", "As sent (detector alone)", ORANGE, "s", True, -0.22),
                     ("precision_e1", "After E1 (pre-registered; unsure left out)", BLUE, "o", True, 0.0),
                     ("precision_e1_unsure_as_no", "After E1, unsure counted as not-crosswalk", BLUE, "D",
                      False, 0.22)],
         JUNEAU_PRECISION, f"Juneau freeze, after E1 ({JUNEAU_PRECISION})")
    ax1.set_ylim(0, 1.04)
    ax1.set_ylabel("Precision (share of rated cards that are crosswalks)", color=INK, fontsize=9)
    ax1.set_title("(a) E1 removes every false positive in both cities", loc="left", fontsize=10, color=INK)
    ax1.legend(loc="lower left", fontsize=8, frameon=False)

    draw(ax2, rows, [("real_kept", None, BLUE, "o", True, 0.0)],
         JUNEAU_REAL_KEPT, f"Juneau freeze ({JUNEAU_REAL_KEPT})")
    ax2.set_ylim(0.75, 1.02)
    ax2.set_ylabel("Share of real crosswalks E1 keeps", color=INK, fontsize=9)
    ax2.set_title("(b) ...and keeps Juneau's share of real ones", loc="left", fontsize=10, color=INK)
    ax2.legend(loc="lower right", fontsize=8, frameon=False)

    fig.text(0.01, 0.01, "80 cards per city, rated blind. Bars: Wilson 95% over cards (cards on one pano are not "
             "independent, so somewhat narrow). Labels: k/n.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(a.dir, "fig_precision.png"), dpi=200, metadata={"Software": None})
    with open(os.path.join(a.dir, "fig_precision.svg"), "w", encoding="utf-8", newline="\n") as f:  # LF everywhere
        fig.savefig(f, format="svg", metadata={"Date": None, "Creator": None})
    print("wrote fig_precision.png, fig_precision.svg, fig_precision.csv in", a.dir)


if __name__ == "__main__":
    main()
