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
  per_rig_threshold.png   dU(per-rig - global) with 95% CI for the primary analysis and each
                          sensitivity, beside the U-optimal threshold of GoPro Max and
                          Trimble MX7 in each city (the optimum belongs to the city)
  dual_corner_split.png   covered at 5 m per arm in Bend and Gainesville (verified snapshots),
                          beside clause (iii): the rule vs a random split, 95% CI
  crosswalk_fp_filters.png  the paired precision gain of arms B and C with 95% CI, beside the
                          Disagree classes arm C removes and leaves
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


def per_rig_threshold():
    d = DATA / 'per_rig_threshold'
    summ = read_csv(d / 'summary.csv')
    best = [r for r in read_csv(d / 'rig_curves.csv')
            if r['kind'] == 'best_lam1' and r['city'] != 'ALL']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={'width_ratios': [1.1, 1]})
    fig.subplots_adjust(wspace=0.45)
    names = {'primary': 'primary (lambda 1)', 'lambda_0.5': 'lambda 0.5', 'lambda_2': 'lambda 2',
             'one_city_rigs': 'one-city rigs allowed', 'rig_x_source': 'rig x source',
             'equal_city_weight': 'equal city weight', 'exclude_top': '`top` panos excluded'}
    for i, r in enumerate(summ):
        v, lo, hi = float(r['d_A2-A1']), float(r['d_A2-A1_lo']), float(r['d_A2-A1_hi'])
        color = BLUE if r['analysis'] == 'primary' else INK2
        a1.plot([lo, hi], [i, i], color=color, linewidth=2)
        a1.plot([v], [i], 'o', color=color, markersize=7, markeredgecolor='white',
                markeredgewidth=1.5)
    a1.axvline(0, color=ORANGE, linewidth=2, label='criterion 1: CI must lie above 0')
    a1.set_yticks(range(len(summ)), [names.get(r['analysis'], r['analysis']) for r in summ])
    a1.set_ylim(len(summ) + 0.4, -0.6)          # inverted, with room for the legend
    a1.set_xlabel('dU(per-rig - global) per 100 GT, 95% CI', color=INK)
    a1.legend(frameon=False, fontsize=8, loc='lower right')
    style(a1)
    a1.grid(axis='x', color=GRID, linewidth=0.6)
    a1.set_title('Per-rig vs one global threshold (held-out cities)', color=INK, fontsize=10)
    rigs = [('gopro_max', 'GoPro Max'), ('trimble_mx7', 'Trimble MX7')]
    for j, (rig, label) in enumerate(rigs):
        pts = sorted((float(r['threshold']), r['city']) for r in best
                     if r['rig'] == rig and int(r['gt']) >= 20)
        a2.plot([t for t, _c in pts], [j] * len(pts), 'o', color=BLUE, markersize=8,
                markeredgecolor='white', markeredgewidth=1.5)
        for k, (t, c) in enumerate(pts):
            a2.text(t, j + (0.22 if k % 2 == 0 else -0.22), c.replace('_mapillary', ''),
                    ha='center', va='center', color=INK2, fontsize=7)
    a2.axvline(0.30, color=ORANGE, linewidth=2, label='production 0.30')
    a2.set_yticks(range(len(rigs)), [r[1] for r in rigs])
    a2.set_ylim(-0.6, len(rigs) - 0.4)
    a2.invert_yaxis()
    a2.set_xlim(0.05, 0.55)
    a2.set_xlabel('U-optimal threshold in one city (lambda 1, >= 20 GT)', color=INK)
    a2.legend(frameon=False, fontsize=8, loc='lower right')
    style(a2)
    a2.grid(axis='x', color=GRID, linewidth=0.6)
    a2.set_title('One rig, different cities: the optimum moves with the city', color=INK,
                 fontsize=10)
    fig.suptitle('Per-rig threshold: FAIL (no gain over one global threshold; 0.30 holds)',
                 color=INK, fontsize=11, y=1.03)
    save(fig, 'per_rig_threshold')


def dual_corner_split():
    cities = ('bend', 'gainesville')
    arms = (('all', INK2), ('best', ORANGE), ('best+split', BLUE),
            ('best+random_split', '#8fbcef'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={'width_ratios': [1.5, 1]})
    fig.subplots_adjust(wspace=0.3)
    for i, c in enumerate(cities):
        rows = {r['arm']: r for r in read_csv(DATA / 'dual_corner_split' / f'{c}_arms.csv')
                if float(r['tier']) == 0.30 and r['frame'] == 'auto' and r['setting'] == 'rule'}
        w = 0.2
        for k, (arm, color) in enumerate(arms):
            x = i + (k - 1.5) * w
            v = float(rows[arm]['covered_r5'])
            a1.bar(x, v, width=w * 0.92, color=color, label=arm if i == 0 else None)
            a1.text(x, v - 0.003, f'{v:.3f}', ha='center', va='top', color='white', fontsize=7,
                    rotation=90)
        bar = float(rows['all']['covered_r5']) - 0.010
        a1.plot([i - 2 * w, i + 2 * w], [bar, bar], color=INK, linewidth=1, linestyle='--',
                label='clause (i): all - 1 pt' if i == 0 else None)
    a1.set_ylim(0.80, 0.96)
    a1.set_xticks(range(len(cities)), ['Bend (tuning)', 'Gainesville (confirmatory)'])
    a1.set_ylabel('covered at 5 m', color=INK)
    a1.legend(frameon=False, fontsize=7, loc='upper left', ncol=3)
    style(a1)
    a1.set_title('Coverage per arm (tier 0.30, auto, verified snapshots)', color=INK,
                 fontsize=10)
    for i, c in enumerate(cities):
        b = next(r for r in read_csv(DATA / 'dual_corner_split' / f'{c}_bootstrap.csv')
                 if float(r['tier']) == 0.30 and r['frame'] == 'auto' and r['setting'] == 'rule')
        v, lo, hi = (100 * float(b[f'cov_diff_vs_best_random_split{s}']) for s in ('', '_lo', '_hi'))
        a2.plot([lo, hi], [i, i], color=BLUE, linewidth=2)
        a2.plot([v], [i], 'o', color=BLUE, markersize=8, markeredgecolor='white',
                markeredgewidth=1.5)
        a2.text(hi + 0.04, i, f'{v:+.2f} [{lo:+.2f}, {hi:+.2f}]', va='center', color=INK,
                fontsize=8)
    a2.axvline(0, color=ORANGE, linewidth=2, label='clause (iii): CI must lie above 0')
    a2.set_yticks(range(len(cities)), ['Bend', 'Gainesville'])
    a2.set_ylim(-0.6, len(cities) - 0.4)
    a2.invert_yaxis()
    a2.set_xlim(-0.4, 1.2)
    a2.set_xlabel('covered: best+split - best+random_split (pt), 95% CI', color=INK)
    a2.legend(frameon=False, fontsize=8, loc='lower right')
    style(a2)
    a2.grid(axis='x', color=GRID, linewidth=0.6)
    a2.set_title('The rule vs a random split of the same sites', color=INK, fontsize=10)
    fig.suptitle('Dual-corner split: FAIL in Gainesville (all three clauses)', color=INK,
                 fontsize=11, y=1.03)
    save(fig, 'dual_corner_split')


def crosswalk_fp_filters():
    d = DATA / 'crosswalk_fp_filters'
    arms = {r['arm']: r for r in read_csv(d / 'arms.csv') if r['mode'] == 'primary'}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [1, 1.2]})
    fig.subplots_adjust(wspace=0.55)
    show = (('B', 'B: dip > 35 deg'), ('C', 'C: dip 30-40 deg, abeam +/-45'))
    for i, (k, label) in enumerate(show):
        r = arms[k]
        v, lo, hi = (100 * float(r[c]) for c in ('delta', 'delta_lo', 'delta_hi'))
        a1.plot([lo, hi], [i, i], color=BLUE, linewidth=2)
        a1.plot([v], [i], 'o', color=BLUE, markersize=8, markeredgecolor='white',
                markeredgewidth=1.5)
        a1.text(hi + 0.2, i, f'{v:+.1f} [{lo:+.1f}, {hi:+.1f}]\ncontrol p {float(r["control_p"]):.3f}',
                va='center', color=INK, fontsize=8)
    a1.axvline(0, color=ORANGE, linewidth=2, label='criterion (i): CI must lie above 0')
    a1.set_yticks(range(len(show)), [s[1] for s in show])
    a1.set_ylim(len(show) + 0.1, -0.6)          # inverted, with room for the legend
    a1.set_xlim(-1, 10)
    a1.set_xlabel('weighted precision gain (pt), 95% CI, random sample (79 labels)', color=INK)
    a1.legend(frameon=False, fontsize=8, loc='lower right')
    style(a1)
    a1.grid(axis='x', color=GRID, linewidth=0.6)
    a1.set_title('Arms that passed tuning (A and D failed it)', color=INK, fontsize=10)
    fp = [r for r in read_csv(d / 'remaining_fp.csv')
          if r['arm'] == 'C' and r['disagree_left'] != ''][:6]
    fp.reverse()
    y = range(len(fp))
    rem = [int(r['disagree_removed']) for r in fp]
    left = [int(r['disagree_left']) for r in fp]
    a2.barh(y, rem, color=BLUE, label='removed by C')
    a2.barh(y, left, left=rem, color=GRID, label='left')
    for yi, (rv, lv) in enumerate(zip(rem, left)):
        a2.text(rv + lv + 0.6, yi, f'{rv} of {rv + lv}', va='center', color=INK, fontsize=8)
    a2.set_yticks(list(y), [r['fp_class'].split(' (')[0].replace(' / access-aisle', '')
                            for r in fp], fontsize=8)
    a2.set_xlim(0, 62)
    a2.set_xlabel('Disagree votes (all voted labels, exploratory)', color=INK)
    a2.legend(frameon=False, fontsize=8, loc='lower right')
    style(a2)
    a2.grid(axis='x', color=GRID, linewidth=0.6)
    a2.set_title('What C removes: brick sidewalk, never the car roof', color=INK, fontsize=10)
    fig.suptitle('Crosswalk FP filters (Juneau): C passes the registered rule; not independent of '
                 'its design', color=INK, fontsize=11, y=1.03)
    save(fig, 'crosswalk_fp_filters')


def main():
    rig_persistence()
    bearing_refit()
    recall_by_tilt()
    best_view_emission()
    per_rig_threshold()
    dual_corner_split()
    crosswalk_fp_filters()


if __name__ == '__main__':
    main()
