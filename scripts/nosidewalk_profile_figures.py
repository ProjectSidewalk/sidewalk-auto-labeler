"""Figures of the NoSidewalk profile study (issue #212), from committed files only.

Kept apart from scripts/nosidewalk_profile.py on purpose: that file's sha256 is pinned in
prereg.json, and adding a figure (stage 2 adds `face_reread`) must not invalidate the
pre-registration (review 1 of PR 216, S3). Run through `nosidewalk_profile.py figures`.
Reads no band score: the dev figures read dev.json, dev_views.csv and the stretch files.
"""
import json
import random
from pathlib import Path

import numpy as np

import nosidewalk_profile as npf

nl, nz = npf.nl, npf.nz
SEED, SOURCES, CANDIDATES, TIERS = npf.SEED, npf.SOURCES, npf.CANDIDATES, npf.TIERS
_bool, groups_from_rows, within_face_rate = npf._bool, npf.groups_from_rows, npf.within_face_rate

C_ABSENT, C_PRESENT, C_EXCL = nl.FIG_ABSENT, nl.FIG_PRESENT, '#9c9c9c'
INK, INK2, GRID = nl.FIG_INK, nl.FIG_INK2, nl.FIG_GRID
SRC_LABEL = {'mly': 'Mapillary', 'gsv': 'GSV'}
SRC_MARK = {'mly': 'o', 'gsv': 's'}
N_EXAMPLES = 6

ALT = {
    'view_reach': 'Two panels. Left: bar histogram of where the band samples fall along the '
                  'street at 3 to 8 m from the camera; they span about plus or minus 7.75 m, '
                  'most within 3 m. Right: cumulative share of study faces against the share '
                  'of a face within that reach of one of its views; the median is about 0.6 for '
                  'Mapillary and 0.57 for GSV.',
    'dev_face_pooling': 'Dot-and-interval chart, two panels: Laurens dev streets and Seattle '
                        'dev split. For each face statistic (q75, min, min2, run2) and source, '
                        'the face AUC with its 95% street-bootstrap interval. On Laurens dev, '
                        'GSV min and min2 sit above q75 and Mapillary q75 is highest; on '
                        'Seattle dev, GSV min falls below q75.',
    'dev_within_face': 'Per-face dots and pooled estimate, one panel per source and two tiers '
                       'of present stretches. Each dot is a dev face; the pooled within-face '
                       'rate with its street-bootstrap interval sits over a gray band showing '
                       'the 95% range of the within-face permutation null; 0.5 is marked. '
                       'Both sources overlap the null.',
    'profile_examples': 'Six small panels, one per seeded dev partial face that has both an '
                        'absent and a present stretch on at least one source. Each plots the '
                        'walkway share of every view against its station along the street, '
                        'coloured by stretch truth (absent, present, excluded) with circles for '
                        'Mapillary and squares for GSV; triangles along the bottom mark own '
                        'expert label feet and opposite-side anchors.'}


def _fig_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nl._fig_style(plt)
    plt.rcParams['svg.hashsalt'] = 'nosidewalk-profile'
    return matplotlib, plt


def csv_fields(rows):
    """The union of the rows' keys, in first-seen order (nz.write_csv would otherwise take the
    header from the first row and silently drop the rest: review 1, S2)."""
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    return fields


def _fig_save(fig, out, stem, data_rows):
    paths = nl._save(fig, out, stem)
    nz.write_csv(out / f'{stem}.csv', data_rows, csv_fields(data_rows))
    return paths + [out / f'{stem}.csv']


def _fig_view_reach(plt, data, out):
    foot = nz.read_csv(data / 'reach_footprint.csv')
    reach = nz.read_csv(data / 'view_reach.csv')
    summ = json.loads((data / 'stretches_summary.json').read_text(encoding='utf-8'))['reach']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    lo = np.array([float(r['along_lo_m']) for r in foot])
    n = np.array([int(r['n_samples']) for r in foot])
    a1.bar(lo + 0.125, n / n.sum(), width=0.21, color=INK2)
    a1.axvline(-summ['max_along_m'], color=INK, lw=1, ls='--')
    a1.axvline(summ['max_along_m'], color=INK, lw=1, ls='--')
    a1.text(summ['max_along_m'] + 0.2, (n / n.sum()).max() * 0.95,
            f"±{summ['max_along_m']:.2f} m", fontsize=8, color=INK)
    a1.set_xlabel('along-street offset from the view station (m)')
    a1.set_ylabel('share of band samples')
    a1.set_title('Where one view sees, 3–8 m from the camera', loc='left', fontsize=9.5)
    a1.set_xlim(-9.5, 9.5)
    rows = []
    for src, ls in (('mly', '-'), ('gsv', '--')):
        v = np.sort([float(r['share_within_reach']) for r in reach if r['source'] == src])
        a2.step(np.concatenate([[0], v]), np.concatenate([[0], np.arange(1, len(v) + 1) / len(v)]),
                where='post', color=INK, lw=2, ls=ls,
                label=f"{SRC_LABEL[src]} (n={len(v)} faces, median {np.median(v):.2f})")
    for r in reach:
        rows.append({'panel': 'per_face', **r})
    for r in foot:
        rows.append({'panel': 'footprint', **r})
    a2.set_xlabel(f"share of the face within ±{summ['max_along_m']:.2f} m of one of its views")
    a2.set_ylabel('share of study faces at or below')
    a2.set_title('How much of a side the views reach', loc='left', fontsize=9.5)
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1.02)
    a2.legend(frameon=False, fontsize=7.5, loc='upper left')
    for ax in (a1, a2):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle('Reach of one view along the street, and of all views of a side (study faces)',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    paths = _fig_save(fig, out, 'view_reach', rows)
    plt.close(fig)
    return paths


def _fig_dev_face_pooling(plt, data, out):
    dev = json.loads((data / 'dev.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    rows = []
    for ax, (pop, title) in zip(axes, (('laurens', 'Laurens dev streets (unweighted AUC)'),
                                        ('seattle', "Seattle dev split (#201's weights)"))):
        for j, c in enumerate(CANDIDATES):
            for src, dy in (('mly', -0.15), ('gsv', 0.15)):
                if pop == 'laurens':
                    L = dev['laurens_dev'][src]
                    v, ci = L['point'][f'auc|{c}'], L['ci95'].get(f'auc|{c}')
                    n = L['n_faces']
                else:
                    S = dev['seattle_dev'][src]
                    v, ci = S['weighted_auc'][c], S['weighted_auc_ci95'][c]
                    n = S['n_faces']
                sel = dev['selection'][src]['selected'] == c
                rows.append({'population': pop, 'source': src, 'statistic': c, 'auc': v,
                             'ci_lo': ci[0] if ci else '', 'ci_hi': ci[1] if ci else '',
                             'n_faces': n, 'selected': sel})
                if ci:
                    ax.plot(ci, [j + dy] * 2, color=INK, lw=2, solid_capstyle='round')
                ax.plot([v], [j + dy], marker=SRC_MARK[src], ms=7, color=INK,
                        mfc=INK if src == 'mly' else 'white', mew=1.5, ls='none',
                        label=(f"{SRC_LABEL[src]}" if j == 0 else None))
                if sel and pop == 'laurens':
                    ax.text((ci[1] if ci else v) + 0.01, j + dy, 'selected', fontsize=7.5,
                            color=INK, va='center')
        ax.set_yticks(range(len(CANDIDATES)), CANDIDATES)
        ax.set_ylim(len(CANDIDATES) - 0.5, -0.6)
        ax.set_xlim(0.45, 1.06)
        ax.axvline(0.5, color=INK2, lw=1, ls=':')
        ax.set_xlabel('face AUC, absent vs present (95% street-bootstrap CI)')
        ax.set_title(title, loc='left', fontsize=9.5)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7.5, loc='lower left')
    fig.suptitle('Dev only: does an any-stretch-absent face statistic rank faces better than q75?',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    paths = _fig_save(fig, out, 'dev_face_pooling', rows)
    plt.close(fig)
    return paths


def _dev_groups(views, src, tier):
    rows = [dict(r, observed=_bool(r['observed']), share=nl._f(r['share']))
            for r in views if r['source'] == src]
    return groups_from_rows(rows, TIERS[tier])


def _fig_dev_within_face(plt, data, out):
    dev = json.loads((data / 'dev.json').read_text(encoding='utf-8'))
    views = nz.read_csv(data / 'dev_views.csv')
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rows = []
    for ax, src in zip(axes, SOURCES):
        for j, tier in enumerate(TIERS):
            g = _dev_groups(views, src, tier)
            per = {k: within_face_rate({k: v})['pooled'] for k, v in g.items()}
            t = dev['laurens_dev'][src]['stretch']['within_face'][tier]
            if t['null_q025'] is not None:
                ax.fill_betweenx([j - 0.3, j + 0.3], t['null_q025'], t['null_q975'],
                                 color=GRID, lw=0)
            xs = [per[k] for k in sorted(per)]
            ax.scatter(xs, j + 0.18 + rng.uniform(-0.08, 0.08, len(xs)), s=16, color=C_ABSENT,
                       edgecolors='white', linewidths=0.5, zorder=3,
                       label='one dev face' if j == 0 else None)
            if t['ci95']:
                ax.plot(t['ci95'], [j - 0.12] * 2, color=INK, lw=2)
            if t['pooled'] is not None:
                ax.plot([t['pooled']], [j - 0.12], marker='D', ms=7, color=INK, ls='none',
                        label='pooled rate, 95% CI' if j == 0 else None)
                ax.text(0.02, j - 0.38, f"pooled {t['pooled']:.2f}, {t['n_faces']} faces, "
                        f"one-sided p = {t['p_one_sided']:.2f}", fontsize=7.5, va='center',
                        color=INK, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
            for k in sorted(per):
                rows.append({'source': src, 'tier': tier, 'face_uid': k, 'face_rate': per[k],
                             'n_absent': len(g[k][0]), 'n_present': len(g[k][1])})
            rows.append({'source': src, 'tier': tier, 'face_uid': 'POOLED',
                         'face_rate': t['pooled'], 'ci_lo': (t['ci95'] or ['', ''])[0],
                         'ci_hi': (t['ci95'] or ['', ''])[1], 'null_q025': t['null_q025'],
                         'null_q975': t['null_q975'], 'p_one_sided': t['p_one_sided']})
        ax.axvline(0.5, color=INK, lw=1, ls='--')
        ax.set_yticks(range(len(TIERS)), ['anchor + bounded + loose', 'anchor + bounded'])
        ax.set_ylim(len(TIERS) - 0.5, -0.55)
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(f'{SRC_LABEL[src]} (gray: 95% of the permutation null)', loc='left',
                     fontsize=9.5)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.supxlabel('within-face rate: an absent stretch scores below a present one on the same '
                  'face (ties count ½)', fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, loc='upper right', ncol=2,
               bbox_to_anchor=(0.995, 0.995))
    fig.suptitle('Dev only: do views beside labels show less walkway than other views of the '
                 'same side?', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    paths = _fig_save(fig, out, 'dev_within_face', rows)
    plt.close(fig)
    return paths


def _fig_profile_examples(plt, data, out):
    views = nz.read_csv(data / 'dev_views.csv')
    feet = nz.read_csv(data / 'label_feet.csv')
    lens = {r['face_uid']: float(r['len_m']) for r in nz.read_csv(data / 'view_reach.csv')}
    both = set()
    for src in SOURCES:
        both |= set(_dev_groups(views, src, 'all'))
    partial = sorted({r['face_uid'] for r in views if r['face_tier'] == 'partial'} & both)
    pick = sorted(random.Random(SEED).sample(partial, min(N_EXAMPLES, len(partial))),
                  key=lambda u: (int(u.split(':')[1]), u))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey=True)
    color = {'absent': C_ABSENT, 'present': C_PRESENT, 'excluded': C_EXCL}
    rows = []
    for ax, uid in zip(axes.ravel(), pick):
        for r in views:
            if r['face_uid'] != uid:
                continue
            obs = _bool(r['observed'])
            y = nl._f(r['share']) if obs else -0.06
            c = color[r['truth']]
            ax.plot([float(r['s_m'])], [y], marker=SRC_MARK[r['source']], ms=7, ls='none',
                    color=c if obs else 'white', mec=c if obs else INK2, mew=1.2)
            rows.append({'face_uid': uid, 'kind': 'view', 'source': r['source'],
                         's_m': r['s_m'], 'share': r['share'], 'observed': obs,
                         'truth': r['truth'], 'klass': r['klass']})
        for f in feet:
            if f['face_uid'] != uid:
                continue
            own = f['kind'] == 'own'
            ax.plot([float(f['s_m'])], [-0.13], marker='v' if own else '^', ms=6, ls='none',
                    color=C_ABSENT if own else C_PRESENT)
            rows.append({'face_uid': uid, 'kind': f['kind'], 's_m': f['s_m'],
                         'label_uid': f['label_uid'], 'ends_abruptly': f['ends_abruptly']})
        ax.axhline(0, color=GRID, lw=0.8)
        ax.set_xlim(0, lens.get(uid, ax.get_xlim()[1]))
        ax.set_ylim(-0.18, 1.0)
        ax.set_title(uid, loc='left', fontsize=9)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel('station along the street (m)')
    for ax in axes[:, 0]:
        ax.set_ylabel('walkway share of the view')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='none', color=C_ABSENT, label='absent stretch'),
               Line2D([], [], marker='o', ls='none', color=C_PRESENT, label='present stretch'),
               Line2D([], [], marker='o', ls='none', color=C_EXCL, label='excluded stretch'),
               Line2D([], [], marker='o', ls='none', color=INK, mfc='white',
                      label='Mapillary (circle)'),
               Line2D([], [], marker='s', ls='none', color=INK, mfc='white', label='GSV (square)'),
               Line2D([], [], marker='o', ls='none', mfc='white', mec=INK2,
                      label='unobserved view (below 0)'),
               Line2D([], [], marker='v', ls='none', color=C_ABSENT, label='own expert label'),
               Line2D([], [], marker='^', ls='none', color=C_PRESENT,
                      label='anchor (opposite label: this side has one)')]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, loc='lower left', ncol=4,
               bbox_to_anchor=(0.01, 0.0))
    fig.suptitle(f'Dev partial faces with both stretch classes ({len(pick)} of {len(partial)}, '
                 f'seed {SEED}): walkway share by station', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    paths = _fig_save(fig, out, 'profile_examples', rows)
    plt.close(fig)
    return paths


def cmd_figures(args):
    """Stage-1 figures, one question each, from committed files in --data only (no bands)."""
    matplotlib, plt = _fig_setup()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for fn in (_fig_view_reach, _fig_dev_face_pooling, _fig_dev_within_face,
               _fig_profile_examples):
        written += fn(plt, data, out)
    nz.write_json(out / 'figures_manifest.json', {
        'files_sha256': {p.name: nz.sha256_file(p) for p in written},
        'alt_text': ALT, 'matplotlib': matplotlib.__version__, 'numpy': np.__version__})
    print(f'figures: {len(written)} files -> {out}')
