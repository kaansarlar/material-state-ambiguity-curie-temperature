# Final targeted robustness checks (27 December 2026)
After running the original and revision_2026 connected-group workflows, from repository root:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python revision_2026/last_checks/run_last_checks.py
python revision_2026/last_checks/extra_contrasts.py
```
The same saved outer partitions are used. External local Ridge models compare fixed elemental fractions, five alternate classical descriptors (Magpie column, covalent radius, electronegativity; liquid mixing enthalpies; ideal entropy), and magnetic proxies. Vendor tables are pinned by blob IDs and licensed; source descriptions Ward et al. 2016 doi:10.1038/npjcompumats.2016.28 and Takeuchi & Inoue 2005 doi:10.2320/matertrans.46.2817. All 47 external elements and 322 required pairs were covered. No imputation; exact original descriptor parameterization is not claimed. Same-family nearest-neighbor distance is half the L1 norm of normalized elemental fractions; ties average training targets and missing families fall back to all training rows. Equal-component MAE gives each group one vote. Ranking bins are [0,.10), [.10,.25), [.25,1]. Conditional intervals resample whole components, not models; sparse support and invalid draw counts reported. The original Zenodo archive is unchanged. Public compact metric summaries only; no raw external data or private manuscript.
