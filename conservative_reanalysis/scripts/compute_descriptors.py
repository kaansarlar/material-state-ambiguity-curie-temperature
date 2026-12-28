"""Five nominal-composition descriptors from atomic fractions.

VEC = sum c_i V_i; delta = 100 sqrt(sum c_i (1 - r_i/rbar)^2); dX = sqrt(sum c_i (chi_i - chibar)^2);
dHmix = 4 sum_{i<j} c_i c_j H_ij (kJ/mol); dSmix = -R sum c_i ln c_i (J/mol/K).
c_i are atomic fractions normalized to unit sum. Element constants: element_constants.csv;
binary liquid mixing enthalpies: pair_enthalpies.csv (same folder as this file's data directory).
Usage: python compute_descriptors.py            (checks the tracked tables)
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'
R = 8.314462618
FEATURES = ['dX', 'VEC', 'sigma', 'dHmix', 'dSmix']
_E = pd.read_csv(DATA / 'element_constants.csv', index_col='element')
_H = {(a, b): h for a, b, h in pd.read_csv(DATA / 'pair_enthalpies.csv', keep_default_na=False).itertuples(index=False)}


def descriptors(fractions):
    """fractions: dict element -> amount (atomic, any positive scale)."""
    e = sorted(fractions)
    c = np.array([float(fractions[x]) for x in e]); c = c / c.sum()
    v, r, x = _E.loc[e, ['valence_electrons', 'radius_angstrom', 'electronegativity']].to_numpy().T
    h = 4 * sum(c[i] * c[j] * _H[(e[i], e[j])] for i, j in itertools.combinations(range(len(e)), 2))
    return dict(dX=np.sqrt(c @ (x - c @ x) ** 2), VEC=c @ v, sigma=100 * np.sqrt(c @ (1 - r / (c @ r)) ** 2),
                dHmix=h, dSmix=-R * (c @ np.log(c)))


def key_to_dict(key):
    return {a: float(b) for a, b in (t.split(':') for t in key.split(';'))}


def check():
    src = (Path(__file__).resolve().parents[2] / 'revision_2026/analyze.py').read_text().split('primary=add_features(PRIMARY)')[0]
    ns = {'__file__': str(Path(__file__).resolve().parents[2] / 'revision_2026/analyze.py')}
    exec(src, ns)
    for f in ['strict_experimental_tc_72.csv', 'strict_experimental_tc_79_broader.csv', 'record_audit_141_conservative.csv']:
        d = pd.read_csv(DATA / f)
        n = pd.DataFrame([descriptors(ns['normalized'](s)) for s in d.composition])
        assert np.allclose(d[FEATURES], n[FEATURES], atol=1e-6), f
        print('PASS', f, len(d))


if __name__ == '__main__':
    check()
