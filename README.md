# Rethinking False Alarm Evaluation in Infrared Small Target Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Verification: CPU-Only](https://img.shields.io/badge/Verification-CPU--Only%20%7C%20Exact%20Rational-2ea44f.svg)](#quick-verification-no-external-dependencies)
[![Archive Parity: 84/84 SHA256](https://img.shields.io/badge/Supplement%20Parity-84%2F84%20SHA256-brightgreen.svg)](SHA256SUMS.txt)

Official code, pinned-evaluator synthetic fixtures, provenance manifests, and complete exact integer count ledgers accompanying:

> **Rethinking False Alarm Evaluation in Infrared Small Target Detection: Non-Monotonicity, Implementation Bias, and Budget Consistency**  
> [Weijie Weng](https://orcid.org/0009-0009-5307-0815), Hui Ma\*  
> *Chengdu Technological University, Chengdu, China*  
> \*Corresponding author: `mahuiswjtu@163.com`

---

## Overview

Area-based false alarms ($F_a$) in segmentation-derived infrared small target detection (IRSTD) count pixels belonging to unmatched predicted connected components. Raising the binarization threshold monotonically shrinks the foreground mask, yet rematching components to ground-truth targets can **increase** unmatched false-alarm area via the exact **Matched-Pixel Demotion Identity**:

$$\Delta U = D - R - P$$

where $D$ is the count of previously matched pixels demoted to unmatched components, $R$ is the count of previously unmatched pixels removed below threshold, and $P$ is the count of previously unmatched pixels promoted into matched components. This repository provides:

1. **Executable software witnesses** across five protocols from four version-pinned public evaluation repositories (35/35 checks), plus an 8-case empty-set boundary audit identifying placeholder-counting bias in pinned `OPDC`.
2. **Complete integer count ledgers** for 43 archived internal validation curves (12,823 sampled points) and 14 external third-party SOTA curves (2,814 sampled points across 7 frozen model–dataset pairs $\times$ 2 matching strategies).
3. **Zero-dependency exact-rational (`fractions.Fraction`) verification scripts** that reproduce every table and summary metric reported in the manuscript bit-for-bit on CPU in seconds.

---

## Key Reproducible Findings

| Audit Component | Scope | Key Verified Outcome | Verification Script |
| :--- | :--- | :--- | :--- |
| **Pinned Official Evaluators (A1)** | 4 public repos $\times$ 5 protocols $\times$ 7 synthetic cases | **35/35 PASS** separating structural non-monotonicity from implementation counting artifacts | `scripts/official_evaluator_check.py` |
| **OPDC Empty-Set Audit** | 4 empty/non-empty mask pairs $\times$ 2 strategies (`PyIRSTDMetrics @ 7a828d6f`) | **8/8 PASS** isolating dummy-object `fn_objs`/`fp_objs` inflation (`XDU785`: 294 vs. 295 GT denominator) | `scripts/verify_empty_sets.py` |
| **Archived Internal Ledgers** | 43 validation curves (`12,823` points; official test splits sealed) | **43/43** exhibit area rebounds (`623` total; `443` within $H=10\text{ ppm}$; `48` upward crossings); interpolation error `[-69.6442, +2.5944]` pp | `scripts/verify_internal_43.py` |
| **External Third-Party Replication (A6)** | 3 frozen SOTA families (`MSHNet`, `SCTransNet`, `DNANet-R18`) $\times$ 7 splits $\times$ 2 strategies = 14 curves | **14/14** exhibit rebounds (`91` total; `63` within $H=10\text{ ppm}$ on `12/14` curves); uniform 201-point grid interpolation gaps up to **+87.20 / +92.00 pp** (`MSHNet/NUDT-SIRST`) | `scripts/verify_external_14.py` |

---

## Repository Structure

All 85 files inside the accompanying manuscript `Supplementary_Material.zip` are preserved **byte-for-byte** in this repository and verified by `SHA256SUMS.txt` (`README_SUPPLEMENT.md` is retained verbatim for archive parity).

```text
.
├── README.md                                  # Project overview and reproduction guide (this file)
├── README_SUPPLEMENT.md                       # Verbatim archive README matching Supplementary_Material.zip
├── SHA256SUMS.txt                             # Complete SHA256 integrity manifest for all 84 archived data/code files
├── LICENSE                                    # MIT License for verification scripts and metadata
├── requirements.txt                           # Optional dependencies for pinned third-party evaluator replay
├── scripts/
│   ├── verify_internal_43.py                  # Exact-rational verification of all 43 internal validation ledgers
│   ├── verify_external_14.py                  # Exact-rational verification of all 14 external SOTA ledgers (Table 4)
│   ├── official_evaluator_check.py            # 7-case x 5-protocol synthetic check across 4 pinned public repos
│   ├── verify_empty_sets.py                   # 4-case x 2-strategy empty-set boundary test for pinned PyIRSTDMetrics
│   └── a6_external_eval.py                    # Pre-registered read-only CPU batch scanner for PyIRSTDMetrics
├── internal_ledgers_43/                       # 43 archived internal validation integer ROC ledgers (val splits only)
├── external_ledgers_14/                       # 14 external third-party integer ROC ledgers (Table 4 raw counts)
├── provenance_and_verification/               # Pinned commit SHAs, 35/35 & 8/8 JSON outputs, 2,822-image hash manifest
└── tables/                                    # Derived CSV, JSON, and Markdown tables matching manuscript Tables 1–4
```

> **Note on directory names under `internal_ledgers_43/`:** Original historical experiment run identifiers are preserved verbatim (without renaming or filtering) to maintain exact 1-to-1 correspondence with `SHA256SUMS.txt` and the manuscript's `Supplementary_Material.zip`.

---

## Quick Verification (No External Dependencies)

The core rational-arithmetic verification scripts use **only the Python 3 standard library** (`csv`, `json`, `fractions`, `hashlib`, `bisect`) and run on CPU in ~2 seconds:

```bash
python3 scripts/verify_internal_43.py
python3 scripts/verify_external_14.py
```

Expected output:

```text
[PASS] Internal 43/43 ledgers verified: points=12823, rebounds=623, zero_bgfp=21/43, checks=860
[PASS] H=10 within=443 (43/43), crossings=48 (24/43), Raw-E range=[-69.6442, +2.5944] pp
[PASS] External 14/14 ledgers verified: points=2814, total_rebounds=91, H=10 within=63 (12/14), crossings=2, exact_rational_checks=448
```

To verify full byte-level integrity against `SHA256SUMS.txt` (84/84 files):

```bash
sha256sum -c SHA256SUMS.txt
```

---

## Replaying Pinned Official Evaluator Audits (Optional)

Replaying the live synthetic checks against the unmodified upstream evaluators requires CPU packages in `requirements.txt` and clean checkouts of the exact commits recorded in `provenance_and_verification/repository_commits.csv`:

| Repository | Upstream URL | Pinned Commit SHA | Audited File |
| :--- | :--- | :--- | :--- |
| **PyIRSTDMetrics** | `lartpang/PyIRSTDMetrics` | `7a828d6ff47e43af37f03954a1b9d5910e3dd24a` | `py_irstd_metrics/targetwise_metrics.py` |
| **BasicIRSTD** | `XinyiYing/BasicIRSTD` | `95650c3970da070473ae7cbd98d1d610aa69fd5b` | `metrics.py` |
| **DNANet** | `YeRen123455/Infrared-Small-Target-Detection` | `21584be00d19bc3080c78deee0953af250bed99b` | `model/metric.py` |
| **ISNet** | `RuiZhang97/ISNet` | `c5a7548a9abca04208fdf7bd5a5ee97e33cc056d` | `model/metric.py` |

```bash
pip install -r requirements.txt
python3 scripts/official_evaluator_check.py --repos /path/to/pinned_repos --out official_verification_results.json
python3 scripts/verify_empty_sets.py /path/to/pinned_repos/PyIRSTDMetrics
```

---

## Data Isolation & Provenance Policy

- **Internal validation pool (43 curves):** Strictly evaluated on deterministic validation splits (`strict_val`); official test splits of all internal models remain sealed (`test_evaluated = False`).
- **External replication pool (14 curves):** Evaluated using frozen, publicly released third-party checkpoints (`MSHNet`, `SCTransNet`, `DNANet-R18`) on their respective official public test splits with zero train/test overlap. Public benchmark images and third-party checkpoints remain hosted by their original authors; full download URLs, checkpoint SHA256 digests, and 2,822 per-image prediction/ground-truth hashes are archived in `provenance_and_verification/`.

---

## Citation

If you find these evaluation diagnostics, synthetic fixtures, or ledgers useful in your research, please cite:

```bibtex
@article{weng2026rethinking,
  title   = {Rethinking False Alarm Evaluation in Infrared Small Target Detection: Non-Monotonicity, Implementation Bias, and Budget Consistency},
  author  = {Weng, Weijie and Ma, Hui},
  journal = {Infrared Physics \& Technology},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

---

## License

The original verification scripts, synthetic fixtures, and derived ledgers in this repository are released under the [MIT License](LICENSE). Third-party evaluator repositories, pretrained checkpoints, and benchmark datasets remain subject to their respective upstream licenses.
