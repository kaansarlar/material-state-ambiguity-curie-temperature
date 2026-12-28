"""Draw Figures 2-5 from the generated output tables.
Usage: python revision_2026/make_figures.py OUTPUT_DIR
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent
BLUE, RUST, GREEN, GREY = '#1b5480', '#b5502a', '#2f7d5b', '#6b6b6b'
FAM = ['3d-TM', 'RE-rich', 'TM-metalloid']
TREE = ROOT / 'tree_models'


def figure2():
    p = pd.read_csv(ROOT / 'full_reproduction/strict_tc_grouped_cv/strict_oof_predictions.csv')
    s = pd.read_csv(ROOT / 'full_reproduction/strict_tc_grouped_cv/strict_model_summary.csv').sort_values('oof_r2', ascending=False)
    f = pd.read_csv(ROOT.parent / 'conservative_reanalysis/data/strict_experimental_tc_72.csv').set_index('source_row').chemistry_family
    p['fam'] = p.source_row.map(f)
    M = np.array([[r2_score(z.y_true_TC, z.y_pred_TC) for g in FAM for z in [p[(p.model == m) & (p.fam == g)]]] for m in s.model])
    lab = {'RandomForest': 'Random forest', 'GradientBoosting': 'Gradient boosting', 'DummyMean': 'Global mean'}
    fig, ax = plt.subplots(figsize=(6.0, 3.2), layout='constrained')
    im = ax.imshow(M, cmap='RdBu', norm=TwoSlopeNorm(0, -3, 3), aspect='auto')
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f'{v:.2f}'.replace('-', '−'), ha='center', va='center', color='white' if v < -2 else 'black')
    ax.set_xticks(range(3), ['3d-TM (25)', 'RE-rich (25)', 'TM–metalloid (22)'])
    ax.set_yticks(range(len(s)), [lab.get(m, m) for m in s.model]); ax.tick_params(length=0)
    for k in ax.spines.values():
        k.set_visible(False)
    c = fig.colorbar(im, ax=ax, extend='min', ticks=[-3, -2, -1, 0, 1, 2, 3], shrink=.9); c.set_label('Within-family R²')
    return fig


def figure3():
    rows = [('family_mean', 'Family mean'), ('pooled_classic', 'Classical Ridge, pooled'), ('residual_classic', 'Classical Ridge, residual'), ('pooled_physics', 'Magnetic Ridge, pooled'),
            ('residual_physics', 'Magnetic Ridge, residual'), ('residual_combined', 'Combined Ridge, residual'), ('random_forest_classical', 'Classical random forest'),
            ('random_forest_magnetic', 'Magnetic random forest'), ('random_forest_fractions', 'Element-fraction random forest')]
    t = pd.read_csv(TREE / 'paired_contrasts.csv')
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout='constrained')
    for c, col, mk, off, lab in [('primary', BLUE, 'o', -.16, 'Conservative (72)'), ('broader', RUST, 'D', .16, 'Broader (79)')]:
        a = pd.read_csv(ROOT / f'final_checks/{c}_median_contrasts.csv').rename(columns={'delta_MAE_K': 'delta_MAE', 'low': 'lo', 'high': 'hi'})
        b = t[(t.cohort == c + '_local') & (t.baseline == 'family_median') & t.model.str.contains('forest')]
        q = pd.concat([a, b]).set_index('model')
        for i, (k, _) in enumerate(rows):
            x = q.loc[k]; ax.errorbar(x.delta_MAE, i + off, xerr=[[x.delta_MAE - x.lo], [x.hi - x.delta_MAE]], color=col, marker=mk, ms=5, capsize=2.5, lw=1.4, label=lab if i == 0 else None)
    ax.axvline(0, color=GREY, ls='--', lw=1); ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel('MAE(model) − MAE(family median) (K)'); ax.grid(axis='x', color='#e8e8e8', lw=.7); ax.set_axisbelow(True)
    fig.legend(loc='outside upper center', ncols=2)
    return fig


def figure4():
    rows = [('family_mean', 'Family mean'), ('family_median', 'Family median'), ('nearest_neighbor', 'Nearest neighbor'), ('pooled_physics', 'Magnetic Ridge, pooled'), ('residual_physics', 'Magnetic Ridge, residual'),
            ('random_forest_classical', 'Classical random forest'), ('extra_trees_classical', 'Classical extra trees'), ('random_forest_fractions', 'Element-fraction random forest'), ('extra_trees_fractions', 'Element-fraction extra trees'),
            ('random_forest_magnetic', 'Magnetic random forest'), ('extra_trees_magnetic', 'Magnetic extra trees')]
    s = pd.read_csv(TREE / 'summary.csv'); s = s[s.scope == 'all'].set_index(['cohort', 'model'])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout='constrained')
    for i, (k, _) in enumerate(rows):
        l, f = s.loc[('external_local', k)], s.loc[('external_frozen', k)]
        ax.errorbar(l.MAE_mean, i - .13, xerr=l.MAE_std, color=BLUE, marker='o', ms=5, capsize=2.5, lw=1.4, label='Fitted locally (mean ± partition SD)' if i == 0 else None)
        ax.plot(f.MAE_mean, i + .13, ls='', color=RUST, marker='D', ms=5.5, label='Frozen from the conservative cohort' if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis(); ax.margins(x=.05)
    ax.set_xlabel('MAE on 405 external records (K)'); ax.grid(axis='x', color='#e8e8e8', lw=.7); ax.set_axisbelow(True)
    fig.legend(loc='outside upper center', ncols=2)
    return fig


def figure5():
    a = pd.read_csv(ROOT / 'reviewer_extension/cross_component_rank_intervals.csv'); b = pd.read_csv(TREE / 'rank_intervals.csv').replace({'primary_local': 'primary'})
    q = pd.concat([a, b]).set_index(['cohort', 'model', 'family'])
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 4.0), layout='constrained')
    left = [('pooled_classic', BLUE, 'o', 'Classical Ridge, pooled'), ('residual_physics', RUST, 's', 'Magnetic Ridge, residual'), ('random_forest_magnetic', GREEN, '^', 'Magnetic random forest')]
    right = [('pooled_physics', BLUE, 'o', 'Magnetic Ridge, pooled'), ('residual_physics', RUST, 's', 'Magnetic Ridge, residual'), ('random_forest_magnetic', GREEN, '^', 'Magnetic random forest')]
    for i, f in enumerate(FAM):
        for j, (m, c, mk, _) in enumerate(left):
            x = q.loc[('primary', m, f)]; y = i + (j - 1) * .22
            ax[0].plot([x.lo, x.hi], [y, y], color=c, lw=1.5); ax[0].plot(x.concordance, y, mk, color=c, ms=5.5)
        for j, (m, c, mk, _) in enumerate(right):
            for coh, off, fill, ls in [('external_local', -.055, c, '-'), ('external_frozen', .055, 'white', ':')]:
                x = q.loc[(coh, m, f)]; y = i + (j - 1) * .26 + off
                ax[1].plot([x.lo, x.hi], [y, y], color=c, lw=1.4, ls=ls); ax[1].plot(x.concordance, y, mk, mfc=fill, mec=c, ms=5)
    for z, L, t in [(ax[0], left, 'Conservative cohort (72)'), (ax[1], right, 'External cohort (405)')]:
        z.axvline(.5, color=GREY, ls='--', lw=1); z.set_xlim(-.04, 1.04); z.set_ylim(2.5, -.5); z.set_xticks([0, .25, .5, .75, 1])
        z.set_xlabel('Cross-component concordance'); z.set_title(t, loc='left'); z.grid(axis='x', color='#eeeeee', lw=.7); z.set_axisbelow(True)
        h = [Line2D([], [], color=c, marker=mk, ms=5, label=n) for _, c, mk, n in L]
        if z is ax[1]:
            h += [Line2D([], [], color='#444444', marker='o', ms=5, label='Local'), Line2D([], [], color='#444444', marker='o', mfc='white', ls=':', ms=5, label='Frozen')]
        z.legend(handles=h, loc='upper center', bbox_to_anchor=(.5, -.17), frameon=False)
    ax[0].set_yticks(range(3), ['3d-TM', 'RE-rich', 'TM–metalloid']); ax[1].set_yticks(range(3), [])
    return fig


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for n, f in [(2, figure2), (3, figure3), (4, figure4), (5, figure5)]:
        fig = f(); fig.savefig(out / f'figure{n}.png', dpi=400); plt.close(fig)
