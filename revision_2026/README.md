# Predicting Curie temperature from composition alone in magnetocaloric alloys: Material-state ambiguity and limits of within-family ranking

## Revision analysis
Revision analysis, 26 December 2026. The original source and v1.3.0 archive remain unchanged; the GitHub repository has been renamed without replacing its history. All new tests are exploratory. Original model reproduction and new validation designs are distinct.

## Run
Use Python 3.12 and the repository's pinned requirements. From the repository root:
```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p revision_2026/external
# Download the external source directly from its publisher's repository:
# https://github.com/malaei/Magnetic_data/blob/main/FM/curie_temperature_of_ferromagnetic_materials.csv
# Save unchanged as revision_2026/external/external_curated_tc.csv.
# SHA-256: 84d713235116ea90dd8317718cd35bd84fa1b5d1c1ba1825159b8df188596bc6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python revision_2026/analyze.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python revision_2026/final_checks/run_checks.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python revision_2026/final_checks/run_independent_five.py
```
Output predictions and metrics are generated locally. The raw external data are not redistributed; source DOI: 10.1016/j.commatsci.2026.114663. The original model suites can be reproduced by the unchanged root instructions.
 
## Descriptor sensitivity
Four descriptors calculated from the six-decimal nominal identity key using the supplied element constants. Five-descriptor sensitivity adds binary mixing enthalpies via 4 sum_{i<j}(c_i c_j H_ij). All 110 pairs needed for the 72- and 79-record cohorts are present, none imputed. The compact pair table was extracted from matminer v0.10.1, file matminer/utils/data_files/MiedemaLiquidDeltaHf.tsv, wheel SHA-256 eb66571c2a961b996855fa2a4cc90a67bdc7a12fa24e254e02681910c3f2e31f (license included). Source: Takeuchi & Inoue, Mater. Trans. 46 (2005), 2817–2829, doi:10.2320/matertrans.46.2817 (radii Fig. 1 and binary enthalpies); Ward et al., Comput. Mater. Sci. 152 (2018), 60–69, doi:10.1016/j.commatsci.2018.05.018; Allred-revised Pauling values https://seshadri-resources.materials.ucsb.edu/pauling-electronegativity-table.html. RE VEC convention is 3. This is an alternative implementation, not an exact recreation of the unspecified historical element parameters. The archived values are retained.

## Interpretation
The main MAE baseline is the outer-training family median, and the group-safe rank analysis excludes same-component pairs in a sensitivity. The conditional bootstrap resamples component loss sums after averaging per-record loss across partitions; partitions are not independent. The grouping-only comparison holds tuning and fold counts fixed but is not a paired counterfactual. The nominal-key and archived-vector collision minima are empirical, not population irreducible error. The external local-refit and frozen-transfer experiments are distinct. The author's full-text check was completed; independent human second-reader adjudication was not performed. No new Zenodo version was created.

## Final targeted revision (27 December 2026)
See [reviewer_extension/](reviewer_extension/) and [last_checks/](last_checks/) for matched classification baselines, conditional rank/transfer intervals, the matched external representation comparison, nearest-neighbor baseline, composition-distance ranking, and equal-component MAE. The author confirmed completion of the 141-record full-text check without any data or membership changes; no independent human second reader was involved. All newly tracked outputs are compact aggregate tables. No external raw data, manuscripts or private worksheets are tracked; Zenodo is unchanged.
