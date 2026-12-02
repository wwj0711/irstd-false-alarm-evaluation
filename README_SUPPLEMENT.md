# Supplementary Material — Budget-Consistent Evaluation of Area-Based False Alarms in IRSTD

Accompanying supplementary archive for:
**Rethinking False Alarm Evaluation in Infrared Small Target Detection: Non-Monotonicity, Implementation Bias, and Budget Consistency**  
Weijie Weng, Hui Ma* (Chengdu Technological University, Chengdu, China)

## Contents
- `internal_ledgers_43/`: All 43 archived internal validation integer ROC ledgers (`val_roc_curve_dense.csv`, 12,823 total sampled points; strict validation splits only, no official test-set evaluation).
- `external_ledgers_14/`: All 14 external third-party integer ROC ledgers (`a6_ledger_*.csv`, 2,814 total sampled points across 7 frozen model-dataset pairs x 2 pinned `PyIRSTDMetrics` matching strategies).
- `scripts/`:
  - `verify_internal_43.py`: Standalone exact-rational (`fractions.Fraction`) verification reproducing all 43 internal curves, Table 2, and all budget summaries.
  - `verify_external_14.py`: Standalone exact-rational verification reproducing all 14 external curves and Table 4 (448/448 exact rational checks).
  - `official_evaluator_check.py`: Synthetic 7-case x 5-protocol verification script for the four pinned public evaluation repositories.
  - `verify_empty_sets.py`: Synthetic 4-case x 2-strategy empty-set boundary test for pinned `PyIRSTDMetrics` (`DistanceOnlyMatching` vs. `OPDCMatching`).
  - `a6_external_eval.py`: Pre-registered read-only CPU batch scanner interfaced with pinned `PyIRSTDMetrics` (`7a828d6ff47e43af37f03954a1b9d5910e3dd24a`).
- `provenance_and_verification/`:
  - `official_verification_results.json` & `repository_commits.csv`: Complete 35/35 measured outputs, exact commit SHAs, and audited source-file SHA256 digests.
  - `empty_set_results.json`: Complete 8/8 measured empty-set boundary outputs.
  - `a6_provenance_and_boundary_audit.json` & `a6_map_gt_sha256_manifest.csv`: Redacted external checkpoint URLs/SHA256s, split-list hashes, 2,822 per-image map/GT hashes, `XDU785`/`Misc_111` mask audits, OPDC empty-set impact audit, and `float32` supremum endpoint measurement.
  - `a6_external_summary_redacted.json`: Complete 14-run external evaluation metadata (local machine paths redacted).
- `tables/`: All derived summary CSV/JSON/Markdown tables and `reference_metadata.csv`.
- `SHA256SUMS.txt`: Full SHA256 integrity manifest for every file in this archive.

## Quick Verification (CPU-Only, Pure Python Standard Library)
```bash
python3 scripts/verify_internal_43.py
python3 scripts/verify_external_14.py
```

To replay the official synthetic software checks (requires clean checkouts of the pinned commits listed in `provenance_and_verification/repository_commits.csv` plus NumPy, SciPy, scikit-image, and CPU PyTorch):
```bash
python3 scripts/official_evaluator_check.py --repos /path/to/pinned_repos --out official_verification_results.json
python3 scripts/verify_empty_sets.py /path/to/pinned_repos/PyIRSTDMetrics
```
