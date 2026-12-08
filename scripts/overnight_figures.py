"""One takeaway figure per overnight study (docs/overnight/), drawn from committed CSVs only.

No run files, no network, no GPU. Each figure reads the files under
docs/overnight/data/<study>/ and writes docs/figures/overnight/<study>.png (PNG, 150 dpi,
no timestamp in the metadata, so a re-run reproduces the bytes with the same matplotlib).

    python scripts/overnight_figures.py

Figures:
  rig_persistence.png     check (b): share of verdict-true ramps each rule flags, against
                          the 0.2% bar, beside check (a)'s Laurens rig recall and its 0.80 bar
  bearing_refit.png       D = median|az_A| - median|az_B| with 95% CI per city: the headline
                          (leave-pano-out, GT) and the GT-free secondary; D > 0 favours B
  recall_by_tilt.png      recall by |T| quartile: the pooled open-imagery curve against each
                          split's own curve (the pooled gap is a city mix, flat within split)
  best_view_emission.png  per city, the two clauses of the rule on the verified snapshots:
                          p90 distance random vs best, and covered at 5 m all vs best
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / 'docs' / 'overnight' / 'data'
FIG_DIR = REPO_ROOT / 'docs' / 'figures' / 'overnight'

# The reference palette's first two categorical slots and its text/grid inks.
BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'


def read_csv(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f'{name}.png', dpi=150, metadata={'Software': None},
                bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {FIG_DIR / name}.png')


def rig_persistence():
    rows = []
    for label, sub in (('pre-registered', ''), ('Amendment A\n(local window)', 'amendment_a')):
        s = json.loads((DATA / 'rig_persistence' / sub / 'summary.json').read_text(
            encoding='utf-8'))['checks']
        rows.append((label, s['a']['recall'], s['a']['ci95'], s['b']['rate'], s['b']['ci95']))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.4))
    x = range(len(rows))
    for ax, i_val, i_ci, bar, title, fmt in (
            (a1, 1, 2, 0.80, '(a) Laurens rig recall below 49 deg (>= bar)', '{:.2f}'),
            (a2, 3, 4, 0.002, '(b) verdict-true ramps flagged, 8 cities (<= bar)', '{:.1%}')):
        vals = [r[i_val] for r in rows]
        lo = [r[i_val] - r[i_ci][0] for r in rows]
        hi = [r[i_ci][1] - r[i_val] for r in rows]
        ax.bar(x, vals, width=0.5, color=BLUE, yerr=[lo, hi], ecolor=INK2, capsize=4)
        ax.axhline(bar, color=ORANGE, linewidth=2, label=f'pre-registered bar {fmt.format(bar)}')
        ax.legend(frameon=False, fontsize=8, loc='upper right')
        for xi, v in zip(x, vals):
            ax.text(xi + 0.28, v, fmt.format(v), color=INK, va='center', fontsize=9)
        ax.set_xticks(list(x), [r[0] for r in rows])
        ax.set_title(title, color=INK, fontsize=10)
        style(ax)
    a1.set_ylim(0, 1.15)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.suptitle('Rig persistence: finds the Laurens rig, but flags 10-50x too many real ramps',
                 color=INK, fontsize=11)
    save(fig, 'rig_persistence')


def bearing_refit():
    head = read_csv(DATA / 'bearing_refit' / 'summary_headline.csv')
    free = {r['city']: r for r in read_csv(DATA / 'bearing_refit' / 'summary_gtfree.csv')}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    cities = [r['city'] for r in head]
    for j, (rows, color, label, dy) in enumerate((
            (head, BLUE, 'headline: leave-pano-out vs GT refs (rule 1)', -0.12),
            ([free[c] for c in cities], ORANGE, 'GT-free leave-one-view-out (secondary)', 0.12))):
        for i, r in enumerate(rows):
            d, lo, hi = float(r['D_deg']), float(r['D_lo']), float(r['D_hi'])
            ax.plot([lo, hi], [i + dy] * 2, color=color, linewidth=2,
                    label=label if i == 0 else None)
            ax.plot([d], [i + dy], 'o', color=color, markersize=8,
                    markeredgecolor='white', markeredgewidth=2)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.axvline(0.25, color=INK2, linewidth=1, linestyle=':',
               label='rule 1 needs D >= 0.25 and the CI above 0')
    ax.set_yticks(range(len(cities)),
                  [f'{c} (no vote)' if c == 'paterson' else c for c in cities])
    ax.invert_yaxis()
    ax.set_xlabel('D = median |az A| - median |az B| (deg); > 0 means bearing-only B is better',
                  color=INK)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    style(ax)
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    ax.set_title('Bearing refit: D per city with 95% CI (rule 1 passes in 1 of 3 open cities)',
                 color=INK, fontsize=11)
    save(fig, 'bearing_refit')


def recall_by_tilt():
    qs = ['Q1', 'Q2', 'Q3', 'Q4']
    pq = {r['quartile']: r for r in read_csv(DATA / 'recall_by_tilt' / 'quartiles.csv')
          if r['population'] == 'unbiased' and r['pool'] == 'open' and r['covariate'] == 'T'}
    pooled = [pq[q] for q in qs]
    by_split = read_csv(DATA / 'recall_by_tilt' / 'absT_by_split.csv')
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ends = []
    for s in sorted({r['split'] for r in by_split}):
        rr = {r['absT_q']: r for r in by_split if r['split'] == s}
        pts = [(i, float(rr[q]['recall'])) for i, q in enumerate(qs)
               if q in rr and int(rr[q]['n_gt']) >= 20]
        if len(pts) >= 2:
            ax.plot(*zip(*pts), color=GRID, linewidth=2, marker='o', markersize=4)
            ends.append([pts[-1][1], pts[-1][0], s])
    # end labels, nudged apart vertically so neighbours do not overlap
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.035)
    for y, x, s in ends:
        ax.text(x + 0.06, y, s, color=INK2, fontsize=7, va='center')
    ax.plot(range(4), [float(r['recall']) for r in pooled], color=BLUE, linewidth=2,
            marker='o', markersize=8, label='pooled open pool (the rule)')
    ax.plot([], [], color=GRID, linewidth=2, label='one split (cells with >= 20 GT ramps)')
    ax.set_xticks(range(4), [f"{q}\n{float(r['lo_deg']):.1f}-{float(r['hi_deg']):.1f} deg"
                             for q, r in zip(qs, pooled)])
    ax.set_xlim(-0.2, 3.7)
    ax.set_ylim(0, 1)
    ax.set_xlabel('|T| quartile (pooled edges)', color=INK)
    ax.set_ylabel('recall at 0.55', color=INK)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    style(ax)
    ax.set_title('Recall by tilt at the ramp: no dose-response inside any split',
                 color=INK, fontsize=11)
    save(fig, 'recall_by_tilt')


def best_view_emission():
    cities = ('bend', 'gainesville')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for i, c in enumerate(cities):
        rows = {r['arm']: r for r in read_csv(DATA / 'best_view_emission' / f'{c}_arms.csv')
                if float(r['tier']) == 0.30 and r['frame'] == 'auto'}
        for ax, (k1, a_1), (k2, a_2), fmt in (
                (a1, ('m1_one_p90', 'random'), ('m1_one_p90', 'best'), '{:.2f} m'),
                (a2, ('covered_r5', 'all'), ('covered_r5', 'best'), '{:.3f}')):
            v1, v2 = float(rows[a_1][k1]), float(rows[a_2][k2])
            ax.bar(i - 0.17, v1, width=0.32, color=ORANGE, label=a_1 if i == 0 else None)
            ax.bar(i + 0.17, v2, width=0.32, color=BLUE, label=a_2 if i == 0 else None)
            for xx, v in ((i - 0.17, v1), (i + 0.17, v2)):
                ax.text(xx, v, fmt.format(v), ha='center', va='bottom', color=INK, fontsize=8)
    a1.set_title('p90 distance to the ramp (clause 1 passes:\nrandom - best >= 0.5 m)',
                 color=INK, fontsize=10)
    a2.set_title('covered at 5 m (clause 2 fails:\nbest must be within 1 pt of all)',
                 color=INK, fontsize=10)
    a1.set_ylim(0, 5.3)
    a2.set_ylim(0, 1.12)
    for ax in (a1, a2):
        ax.set_xticks(range(len(cities)), cities)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
        style(ax)
    fig.suptitle('Best-view emission (verified snapshots, tier 0.30): FAIL', color=INK,
                 fontsize=11, y=1.1)
    save(fig, 'best_view_emission')


def main():
    rig_persistence()
    bearing_refit()
    recall_by_tilt()
    best_view_emission()


if __name__ == '__main__':
    main()
