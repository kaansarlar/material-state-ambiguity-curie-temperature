"""Nonlinear reference models and cohort sensitivities under the same connected partitions.

Random forest and extremely randomized trees with fixed settings (500 trees, one third of the
features per split, no tuning), averaged over five random seeds. Magnetic proxies, five classical
descriptors and elemental fractions (elements present in the training set). Internal and external local fits reuse the saved outer partitions; frozen models are
fitted to the 72-record cohort and applied to the 405 external records without refitting.
Run after analyze.py, final_checks/, last_checks/ and reviewer_extension/.
"""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.spatial.distance import cdist

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
LC = {'__file__': str(ROOT / 'last_checks/run_last_checks.py')}
exec((ROOT / 'last_checks/run_last_checks.py').read_text().split('allb=[];')[0], LC)
RX = runpy.run_path(str(ROOT / 'reviewer_extension/run_reviewer_extension.py'), run_name='import_only')
PHYS = LC['PHYS']
CLASSIC = ['dX', 'VEC', 'sigma', 'dHmix', 'dSmix']
SEEDS = range(5)
KINDS = {'random_forest': RandomForestRegressor, 'extra_trees': ExtraTreesRegressor}


def ensemble(kind, X, y, Z, leaf=1):
    return np.mean([KINDS[kind](500, max_features=1 / 3, min_samples_leaf=leaf, random_state=s, n_jobs=2)
                    .fit(X, y).predict(Z) for s in SEEDS], axis=0)


def scores(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** .5, R2=r2_score(y, p))


def contrast(p, base, cohort):
    a = p.assign(ae=abs(p.TC - p.prediction)).groupby(['model', 'group', 'source_row'], as_index=False).ae.mean()
    b = a[a.model == base].rename(columns={'ae': 'b'})[['source_row', 'b']]
    rows = []
    for m, z in a.groupby('model'):
        if m == base:
            continue
        z = z.merge(b, on='source_row', validate='one_to_one'); z['d'] = z.ae - z.b
        g = z.groupby('group').d.agg(['sum', 'size', 'mean'])
        ix = np.random.default_rng(125375).integers(0, len(g), (10000, len(g)))
        v = g['sum'].values[ix].sum(1) / g['size'].values[ix].sum(1); e = g['mean'].values[ix].mean(1)
        rows.append(dict(cohort=cohort, model=m, baseline=base, delta_MAE=z.d.mean(), lo=np.quantile(v, .025), hi=np.quantile(v, .975),
                         delta_equal_group=g['mean'].mean(), eq_lo=np.quantile(e, .025), eq_hi=np.quantile(e, .975), groups=len(g)))
    return rows


def main():
    metrics, contrasts, ranks = [], [], []
    store = {}
    for name in ['primary', 'broader', 'external']:
        d, p, alt, F = LC['data'](name)
        if name != 'external':
            src = 'strict_experimental_tc_72.csv' if name == 'primary' else 'strict_experimental_tc_79_broader.csv'
            t = pd.read_csv(ROOT.parent / 'conservative_reanalysis/data' / src).set_index('source_row')
            C = t.loc[d.source_row, CLASSIC].to_numpy()
        else:
            C = alt
        store[name] = (d, alt, F)
        y = d.TC.to_numpy(); g = d.group.to_numpy(); rows = []
        for (seed, fold), z in p[p.model == 'family_mean'].groupby(['seed', 'fold']):
            te = np.flatnonzero(d.source_row.isin(z.source_row)); tr = np.flatnonzero(~d.source_row.isin(z.source_row))
            assert set(g[tr]).isdisjoint(g[te])
            for rep, X in [('magnetic', d[PHYS].to_numpy()), ('classical', C), ('fractions', F[:, F[tr].any(0)])]:
                for kind in KINDS:
                    q = ensemble(kind, X[tr], y[tr], X[te])
                    rows += [dict(seed=seed, fold=fold, model=f'{kind}_{rep}', source_row=d.source_row.iloc[i], family=d.family.iloc[i],
                                  group=g[i], TC=y[i], prediction=h) for i, h in zip(te, q)]
        new = pd.DataFrame(rows); new.to_csv(OUT / f'{name}_tree_predictions.csv', index=False)
        keep = ['family_mean', 'family_median', 'pooled_physics', 'residual_physics', 'pooled_classic', 'residual_classic']
        nn = pd.read_csv(ROOT / f'last_checks/{name}_new_predictions.csv').query("model=='nearest_neighbor'")
        allp = pd.concat([p[p.model.isin(keep)], nn, new], ignore_index=True)
        for (m, s), z in allp.groupby(['model', 'seed']):
            metrics.append(dict(cohort=name + '_local', model=m, seed=s, scope='all', **scores(z.TC, z.prediction)))
        for b in ['family_mean', 'family_median', 'pooled_physics', 'nearest_neighbor']:
            contrasts += contrast(allp, b, name + '_local')
        rr, _ = RX['rank_intervals'](name + '_local', new, sorted(new.model.unique())); ranks += rr
        print(name, 'done', flush=True)
    # frozen transfer
    a, altA, FA = store['primary']; e, altE, FE = store['external']
    fr = pd.concat([pd.read_csv(ROOT / 'results/external_frozen_transfer_predictions.csv'),
                    pd.read_csv(ROOT / 'final_checks/external_frozen_median_predictions.csv')])[['source_row', 'model', 'TC', 'prediction', 'family']]
    out = [fr]
    add = lambda m, q: out.append(pd.DataFrame(dict(source_row=e.source_row, model=m, TC=e.TC, prediction=q, family=e.family)))
    use = FA.any(0)
    for rep, X, Z in [('magnetic', a[PHYS].to_numpy(), e[PHYS].to_numpy()), ('classical', altA, altE), ('fractions', FA[:, use], FE[:, use])]:
        for kind in KINDS:
            for leaf in [1, 3, 5]:
                add(f'{kind}_{rep}' + ('' if leaf == 1 else f'_leaf{leaf}'), ensemble(kind, X, a.TC.to_numpy(), Z, leaf))
    D = cdist(FE, FA, 'cityblock') / 2; q = []
    fa = a.family.to_numpy(); ya = a.TC.to_numpy(); nd = []
    for i, f in enumerate(e.family):
        k = fa == f; m = D[i, k].min(); nd.append(m); q.append(ya[k & np.isclose(D[i], m, atol=1e-10, rtol=0)].mean())
    add('nearest_neighbor', q)
    fr = pd.concat(out, ignore_index=True); fr['group'] = fr.source_row.map(e.set_index('source_row').group); fr['seed'] = 0; fr['fold'] = 0
    fr.to_csv(OUT / 'external_frozen_predictions.csv', index=False)
    for m, z in fr.groupby('model'):
        for s, w in [('all', z), *z.groupby('family')]:
            metrics.append(dict(cohort='external_frozen', model=m, seed=0, scope=s, **scores(w.TC, w.prediction)))
    for b in ['family_mean', 'family_median', 'residual_physics']:
        contrasts += contrast(fr, b, 'external_frozen')
    rr, _ = RX['rank_intervals']('external_frozen', fr, [f'{k}_{r}' for k in KINDS for r in ['magnetic', 'classical', 'fractions']])
    ranks += rr
    print('external nearest training distance quantiles', np.quantile(nd, [.1, .25, .5, .75, .9]).round(3))
    M = pd.DataFrame(metrics); M.to_csv(OUT / 'metrics_by_partition.csv', index=False)
    s = M.groupby(['cohort', 'model', 'scope'])[['MAE', 'RMSE', 'R2']].agg(['mean', 'std']); s.columns = ['_'.join(c) for c in s.columns]
    s.reset_index().to_csv(OUT / 'summary.csv', index=False)
    pd.DataFrame(contrasts).to_csv(OUT / 'paired_contrasts.csv', index=False)
    pd.DataFrame(ranks).to_csv(OUT / 'rank_intervals.csv', index=False)
    sensitivity()


def sensitivity():
    """Three cohort restrictions, each with regenerated connected partitions."""
    ns = {'__file__': str(ROOT / 'analyze.py')}
    exec((ROOT / 'analyze.py').read_text().split('primary=add_features(PRIMARY)')[0], ns)
    ns['OUT'] = OUT; P = ns['add_features'](ns['PRIMARY'])
    sets = {'all_72': P,
            'one_record_per_sample': P.drop_duplicates(['key', 'reference_id', 'TC']),
            'without_MnNiSi_FeCoGe_series': P[P.reference_id != '[13]'],
            'without_first_order_records': P[~P.reference_id.isin(['[13]', '[31]'])]}
    rows = []
    for lab, d in sets.items():
        d = d.reset_index(drop=True)
        p, _, _ = ns['nested'](d, 'sensitivity_' + lab, [('family_mean', [], 'base'), ('pooled_classic', CLASSIC, 'pool'), ('residual_classic', CLASSIC, 'resid'),
                                                       ('pooled_physics', PHYS, 'pool'), ('residual_physics', PHYS, 'resid')], range(5))
        b = p[p.model == 'family_mean']; med = []
        for (s, f), z in b.groupby(['seed', 'fold']):
            t = b[(b.seed == s) & (b.fold != f)]; med.append(z.assign(model='family_median', prediction=z.family.map(t.groupby('family').TC.median()).fillna(t.TC.median())))
        trees = []
        if lab != 'all_72':  # the full cohort is covered by main()
            fr = [LC['fractions'](k) for k in d.key]; els = sorted({e for f in fr for e in f})
            reps = {'magnetic': d[PHYS].to_numpy(), 'classical': d[CLASSIC].to_numpy(), 'fractions': np.array([[f.get(e, 0) for e in els] for f in fr])}
            for (s, f), z in b.groupby(['seed', 'fold']):
                te = d.source_row.isin(z.source_row).to_numpy(); g = z.set_index('source_row').group
                for rep, X in reps.items():
                    use = X[~te].any(0)
                    for kind in KINDS:
                        q = ensemble(kind, X[~te][:, use], d.TC.to_numpy()[~te], X[te][:, use])
                        trees.append(pd.DataFrame(dict(seed=s, fold=f, model=f'{kind}_{rep}', source_row=d.source_row[te], family=d.chemistry_family[te],
                                                       group=d.source_row[te].map(g), TC=d.TC[te], prediction=q)))
        p = pd.concat([p, *med, *trees], ignore_index=True)
        c = {r['model']: r for r in contrast(p, 'family_median', lab)}
        for m, z in p.groupby('model'):
            v = z.groupby('seed').apply(lambda q: pd.Series(scores(q.TC, q.prediction)), include_groups=False)
            r = c.get(m, {})
            rows.append(dict(cohort=lab, n=len(d), groups=z.group.nunique(), model=m, MAE=v.MAE.mean(), MAE_sd=v.MAE.std(), R2=v.R2.mean(), R2_sd=v.R2.std(),
                             delta_vs_median=r.get('delta_MAE', 0.), lo=r.get('lo', np.nan), hi=r.get('hi', np.nan)))
    for f in OUT.glob('sensitivity_*'):
        if f.name != 'cohort_sensitivity.csv': f.unlink()
    pd.DataFrame(rows).to_csv(OUT / 'cohort_sensitivity.csv', index=False)


def largest_errors():
    """Record-level errors in the 72-record cohort, averaged over the five partitions."""
    a = pd.concat([pd.read_csv(ROOT / 'final_checks/primary_all_predictions.csv'), pd.read_csv(OUT / 'primary_tree_predictions.csv')])
    keep = ['family_median', 'pooled_classic', 'pooled_physics', 'random_forest_magnetic', 'random_forest_fractions']
    a = a[a.model.isin(keep)].assign(ae=lambda x: abs(x.TC - x.prediction))
    pr = a.groupby(['source_row', 'model']).prediction.mean().unstack().add_prefix('prediction_'); ae = a.groupby(['source_row', 'model']).ae.mean().unstack()
    d = pd.read_csv(ROOT.parent / 'conservative_reanalysis/data/strict_experimental_tc_72.csv').set_index('source_row')[['composition', 'reference_id', 'TC', 'chemistry_family']]
    q = d.join(pr).join(ae.add_prefix('absolute_error_')); q['mean_absolute_error'] = ae.mean(axis=1)
    q.sort_values('mean_absolute_error', ascending=False).to_csv(OUT / 'record_errors.csv')


if __name__ == '__main__':
    import sys
    if 'sensitivity' in sys.argv:
        sensitivity()
    elif 'errors' not in sys.argv:
        main()
    largest_errors()
