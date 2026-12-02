#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
a6_external_eval.py — Pre-registered, read-only CPU batch evaluator for A6 External Replication.

Strictly imports the unmodified official `PyIRSTDMetrics` repository pinned at:
  commit: 7a828d6ff47e43af37f03954a1b9d5910e3dd24a
  file  : py_irstd_metrics/targetwise_metrics.py
  sha256: 3ca085a1552c8c1ca920af4212b752f372485818aac30061183b056a623796d1

Runs BOTH official matching strategies in `MatchingBasedMetrics`:
  1. `DistanceOnlyMatching()` (default distance_threshold=3)
  2. `OPDCMatching()`         (default overlap_threshold=0.5, distance_threshold=3)

Grid & exact rational protocol (locked before running):
  - Uniform threshold grid via `num_bins=200` (`np.linspace(0, 1, 200, endpoint=False)`),
    strictly increasing z_0=0.000 < z_1=0.005 < ... < z_199=0.995.
  - Explicit empty-prediction endpoint appended at z=1.0: (fp_area=0, tp_objs=0, fn_objs=gt_targets).
  - Exact rational arithmetic (`fractions.Fraction`) from integer accumulators
    `fp_area`, `total_area`, `tp_objs`, `gt_targets` — matching `IPT_draft_v3_r2.md` / `build_from_v2_r2.py`.
  - Multiprocessing across disjoint image chunks strictly sums the additive integer accumulators
    of unmodified `MatchingBasedMetrics` (verified bit-for-bit identical to sequential via `--self-test`).
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from PIL import Image

EXPECTED_COMMIT = "7a828d6ff47e43af37f03954a1b9d5910e3dd24a"
EXPECTED_SOURCE_REL = "py_irstd_metrics/targetwise_metrics.py"
EXPECTED_SOURCE_SHA256 = "3ca085a1552c8c1ca920af4212b752f372485818aac30061183b056a623796d1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pyirstd_repo(repo_dir: Path) -> dict:
    repo_dir = repo_dir.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    src_file = repo_dir / EXPECTED_SOURCE_REL
    if not src_file.is_file():
        raise FileNotFoundError(f"Missing official file: {src_file}")
    src_sha = sha256_file(src_file)
    if commit != EXPECTED_COMMIT:
        raise RuntimeError(f"PyIRSTDMetrics commit mismatch: got {commit}, expected {EXPECTED_COMMIT}")
    if dirty:
        raise RuntimeError(f"PyIRSTDMetrics has modified tracked files: {dirty}")
    if src_sha != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"targetwise_metrics.py SHA256 mismatch: got {src_sha}, expected {EXPECTED_SOURCE_SHA256}")
    return {
        "repo_dir": str(repo_dir),
        "commit": commit,
        "source_file": EXPECTED_SOURCE_REL,
        "source_sha256": src_sha,
        "dirty": False,
    }


def load_prob_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32, copy=False)
    else:
        im = Image.open(path)
        arr = np.asarray(im, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.max() > 1.0:
            arr = arr / 255.0
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D prob map in {path}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in prob map {path}")
    # Strictly enforce [0, 1] without silently normalizing out-of-range logits
    if arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
        raise ValueError(f"Prob map {path} out of [0, 1]: min={arr.min()}, max={arr.max()}")
    return np.clip(arr, 0.0, 1.0)


def load_gt_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr.squeeze()
        return arr.astype(bool)
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr > 127


def _eval_chunk(args):
    repo_dir_str, strategy, num_bins, pairs = args
    sys.path.insert(0, repo_dir_str)
    from py_irstd_metrics import targetwise_metrics as m

    assert Path(m.__file__).resolve() == (Path(repo_dir_str) / EXPECTED_SOURCE_REL).resolve()
    matcher = m.DistanceOnlyMatching() if strategy == "DistanceOnly" else m.OPDCMatching()
    ev = m.MatchingBasedMetrics(num_bins=num_bins, matching_method=matcher)

    bg_fp = np.zeros(num_bins, dtype=np.int64)
    pred_pix = np.zeros(num_bins, dtype=np.int64)
    inter_05 = 0
    union_05 = 0
    unique_prob_counts = []

    for prob_path_str, gt_path_str in pairs:
        prob = load_prob_array(Path(prob_path_str))
        mask = load_gt_mask(Path(gt_path_str))
        if prob.shape != mask.shape:
            raise ValueError(f"Shape mismatch: {prob_path_str} {prob.shape} vs {gt_path_str} {mask.shape}")
        unique_prob_counts.append(int(np.unique(prob).size))

        ev.update(prob, mask)

        # Read-only pixel-level audit counters (same strict > thr convention as PyIRSTDMetrics line 310)
        not_mask = ~mask
        for idx, thr in enumerate(ev.thresholds):
            b = prob > thr
            pred_pix[idx] += int(np.count_nonzero(b))
            bg_fp[idx] += int(np.count_nonzero(b & not_mask))

        b05 = prob > 0.5
        inter_05 += int(np.count_nonzero(b05 & mask))
        union_05 += int(np.count_nonzero(b05 | mask))

    return {
        "thresholds": ev.thresholds.tolist(),
        "tp_objs": ev.tp_objs.astype(np.int64),
        "fp_objs": ev.fp_objs.astype(np.int64),
        "fn_objs": ev.fn_objs.astype(np.int64),
        "fp_area": ev.fp_area.astype(np.int64),
        "total_area": int(ev.total_area),
        "bg_fp": bg_fp,
        "pred_pix": pred_pix,
        "inter_05": inter_05,
        "union_05": union_05,
        "unique_prob_counts": unique_prob_counts,
    }


def run_official_scan(repo_dir: Path, strategy: str, num_bins: int, pairs: list, workers: int) -> dict:
    repo_str = str(repo_dir.resolve())
    pair_strs = [(str(p), str(g)) for p, g in pairs]

    if workers <= 1 or len(pair_strs) < 2:
        partials = [_eval_chunk((repo_str, strategy, num_bins, pair_strs))]
    else:
        n_chunks = min(workers, len(pair_strs))
        chunks = [pair_strs[i::n_chunks] for i in range(n_chunks)]
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            partials = list(ex.map(_eval_chunk, [(repo_str, strategy, num_bins, c) for c in chunks]))

    thresholds = partials[0]["thresholds"]
    tp_objs = sum(p["tp_objs"] for p in partials)
    fp_objs = sum(p["fp_objs"] for p in partials)
    fn_objs = sum(p["fn_objs"] for p in partials)
    fp_area = sum(p["fp_area"] for p in partials)
    total_area = sum(p["total_area"] for p in partials)
    bg_fp = sum(p["bg_fp"] for p in partials)
    pred_pix = sum(p["pred_pix"] for p in partials)
    inter_05 = sum(p["inter_05"] for p in partials)
    union_05 = sum(p["union_05"] for p in partials)
    uniq_counts = [u for p in partials for u in p["unique_prob_counts"]]

    gt_per_bin = tp_objs + fn_objs
    assert len(set(gt_per_bin.tolist())) == 1, f"Inconsistent gt_targets across bins: {set(gt_per_bin.tolist())}"
    gt_targets = int(gt_per_bin[0])
    assert gt_targets > 0, "gt_targets must be > 0"
    assert total_area > 0, "total_area must be > 0"

    # Verify non-increasing predicted_pixels and background_fp_pixels across thresholds (exact set nesting check)
    assert np.all(np.diff(pred_pix) <= 0), "predicted_pixels increased with threshold!"
    assert np.all(np.diff(bg_fp) <= 0), "background_fp_pixels increased with threshold!"

    # Build full ledger including explicit empty-prediction endpoint at z=1.0
    ledger_rows = []
    for idx in range(num_bins):
        u = int(fp_area[idx])
        tp = int(tp_objs[idx])
        fa_q = Q(u * 10**6, total_area)
        pd_q = Q(tp * 100, gt_targets)
        ledger_rows.append(
            {
                "bin_idx": idx,
                "threshold": float(thresholds[idx]),
                "fp_area": u,
                "total_area": total_area,
                "tp_objs": tp,
                "fp_objs": int(fp_objs[idx]),
                "fn_objs": int(fn_objs[idx]),
                "gt_targets": gt_targets,
                "background_fp_pixels": int(bg_fp[idx]),
                "predicted_pixels": int(pred_pix[idx]),
                "Fa_ppm": float(fa_q),
                "Pd_pct": float(pd_q),
            }
        )
    # Explicit empty-prediction endpoint (z=1.0 -> prob > 1.0 is everywhere False)
    ledger_rows.append(
        {
            "bin_idx": num_bins,
            "threshold": 1.0,
            "fp_area": 0,
            "total_area": total_area,
            "tp_objs": 0,
            "fp_objs": 0,
            "fn_objs": gt_targets,
            "gt_targets": gt_targets,
            "background_fp_pixels": 0,
            "predicted_pixels": 0,
            "Fa_ppm": 0.0,
            "Pd_pct": 0.0,
        }
    )

    return {
        "ledger": ledger_rows,
        "gt_targets": gt_targets,
        "total_area": total_area,
        "num_images": len(pairs),
        "mIoU_05_pct": (100.0 * inter_05 / union_05) if union_05 > 0 else 0.0,
        "median_unique_prob_vals": float(np.median(uniq_counts)),
        "min_unique_prob_vals": int(np.min(uniq_counts)),
    }


def compute_exact_rational_metrics(ledger_rows: list, budgets=(2, 5, 10, 20)) -> dict:
    """Exact rational-number evaluation matching IPT_draft_v3_r2.md / build_from_v2_r2.py."""
    t_pts = [
        (Q(int(r["fp_area"]) * 10**6, int(r["total_area"])), Q(int(r["tp_objs"]) * 100, int(r["gt_targets"])))
        for r in ledger_rows
    ]
    n_pts = len(t_pts)
    n_trans = n_pts - 1
    total_rebounds = sum(a[0] < b[0] for a, b in zip(t_pts, t_pts[1:]))
    zero_bgfp_nonzero_fa = any(
        int(r["background_fp_pixels"]) == 0 and int(r["fp_area"]) > 0 for r in ledger_rows
    )
    max_fa = max(f for f, _ in t_pts)

    # Tie-resolved points (sorted by exact Fa, maximum Pd at equal Fa)
    tie = {}
    for f, p in t_pts:
        tie[f] = max(tie.get(f, Q(0)), p)
    fs = sorted(tie)
    ys = [tie[f] for f in fs]
    # Prefix maximum envelope E(f)
    es, cur = [], Q(0)
    for y in ys:
        cur = max(cur, y)
        es.append(cur)

    # Fixed threshold 0.5 point (exact idx if 0.5 in thresholds)
    row_05 = next((r for r in ledger_rows if abs(r["threshold"] - 0.5) < 1e-12), None)

    out = {
        "valid_sampled_points": n_pts,
        "adjacent_transitions": n_trans,
        "total_fa_rebounds": int(total_rebounds),
        "zero_bgfp_nonzero_fa": bool(zero_bgfp_nonzero_fa),
        "max_fa_ppm": float(max_fa),
        "Pd_at_05_pct": row_05["Pd_pct"] if row_05 else None,
        "Fa_at_05_ppm": row_05["Fa_ppm"] if row_05 else None,
        "budgets": {},
    }

    for h_int in budgets:
        H = Q(h_int)
        within = sum(a[0] < b[0] <= H for a, b in zip(t_pts, t_pts[1:]))
        cross = sum(a[0] <= H < b[0] for a, b in zip(t_pts, t_pts[1:]))
        E_H = max(p for f, p in t_pts if f <= H)

        if fs[-1] < H:
            raw_H = None
            raw_minus_E = None
            raw_auc = None
        else:
            idx_hi = next(i for i, f in enumerate(fs) if f >= H)
            if fs[idx_hi] == H:
                raw_H = ys[idx_hi]
            else:
                raw_H = ys[idx_hi - 1] + (ys[idx_hi] - ys[idx_hi - 1]) * (H - fs[idx_hi - 1]) / (
                    fs[idx_hi] - fs[idx_hi - 1]
                )
            raw_minus_E = raw_H - E_H

            # Raw trapezoidal area over [0, H]
            raw_area = Q(0)
            for i in range(len(fs) - 1):
                f0, f1 = fs[i], fs[i + 1]
                if f0 >= H:
                    break
                if f1 <= H:
                    raw_area += (ys[i] + ys[i + 1]) * (f1 - f0) / 2
                else:
                    raw_area += (ys[i] + raw_H) * (H - f0) / 2
                    break
            raw_auc = raw_area / H

        # Step-integrated area A_step(H) = (1/H) * int_0^H E(h) dh
        step_area = Q(0)
        for i, f in enumerate(fs):
            if f >= H:
                break
            nxt = min(fs[i + 1], H) if (i + 1 < len(fs)) else H
            step_area += es[i] * (nxt - f)
        step_auc = step_area / H

        # Linear-envelope area over [0, H] (interpolating prefix maxima es, capped flat after fs[-1])
        lin_area = Q(0)
        for i, f in enumerate(fs):
            if f >= H:
                break
            if i + 1 < len(fs):
                f1 = fs[i + 1]
                if f1 <= H:
                    lin_area += (es[i] + es[i + 1]) * (f1 - f) / 2
                else:
                    e_at_H = es[i] + (es[i + 1] - es[i]) * (H - f) / (f1 - f)
                    lin_area += (es[i] + e_at_H) * (H - f) / 2
            else:
                lin_area += es[i] * (H - f)
        lin_auc = lin_area / H

        out["budgets"][str(h_int)] = {
            "within_rebounds": int(within),
            "upward_crossings": int(cross),
            "E_H": float(E_H),
            "E_H_exact": f"{E_H.numerator}/{E_H.denominator}",
            "Raw_H": float(raw_H) if raw_H is not None else None,
            "Raw_minus_E_pp": float(raw_minus_E) if raw_minus_E is not None else None,
            "Step_area": float(step_auc),
            "Step_area_exact": f"{step_auc.numerator}/{step_auc.denominator}",
            "Lin_area": float(lin_auc),
            "Raw_area": float(raw_auc) if raw_auc is not None else None,
            "Lin_minus_Step_pp": float(lin_auc - step_auc),
            "Step_minus_Raw_pp": float(step_auc - raw_auc) if raw_auc is not None else None,
        }

    return out


def match_prediction_gt_pairs(prob_dir: Path, gt_dir: Path, split_txt: Path | None) -> list:
    prob_map = {}
    for ext in ("*.npy", "*.png", "*.bmp", "*.tif", "*.tiff"):
        for p in sorted(prob_dir.glob(ext)):
            prob_map.setdefault(p.stem, p)
    gt_map = {}
    for ext in ("*.npy", "*.png", "*.bmp", "*.tif", "*.tiff"):
        for p in sorted(gt_dir.glob(ext)):
            gt_map.setdefault(p.stem, p)

    if split_txt is not None:
        ids = [l.strip() for l in split_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        ids = sorted(prob_map.keys())

    pairs = []
    missing = []
    for img_id in ids:
        if img_id not in prob_map or img_id not in gt_map:
            missing.append(img_id)
        else:
            pairs.append((prob_map[img_id], gt_map[img_id]))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} paired files (first 5: {missing[:5]})")
    if not pairs:
        raise RuntimeError(f"No matched pairs found between {prob_dir} and {gt_dir}")
    return pairs


def run_self_test(repo_dir: Path, pairs: list):
    """Assert exact integer equality between workers=1 and workers=4 on up to 8 images."""
    subset = pairs[: min(8, len(pairs))]
    for strat in ("DistanceOnly", "OPDC_default"):
        r1 = run_official_scan(repo_dir, strat, num_bins=20, pairs=subset, workers=1)
        r4 = run_official_scan(repo_dir, strat, num_bins=20, pairs=subset, workers=4)
        assert r1["ledger"] == r4["ledger"], f"Parallel mismatch on {strat}!"
    print(f"[SELF-TEST PASS] Sequential == Parallel bit-for-bit on {len(subset)} images (DistanceOnly & OPDC_default)")


def write_ledger_csv(path: Path, ledger_rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ledger_rows[0].keys()))
        w.writeheader()
        w.writerows(ledger_rows)


def main():
    ap = argparse.ArgumentParser(description="Pre-registered A6 External Evaluator using pinned PyIRSTDMetrics.")
    ap.add_argument("--pyirstd-repo", type=Path, required=True, help="Path to clean PyIRSTDMetrics repo checkout.")
    ap.add_argument("--manifest", type=Path, required=True, help="JSON list of pre-registered external sources.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for ledgers, JSON, CSV, Table 4.")
    ap.add_argument("--num-bins", type=int, default=200, help="Uniform threshold bins in [0, 1) (default 200).")
    ap.add_argument("--workers", type=int, default=6, help="CPU worker processes (strictly additive).")
    ap.add_argument("--self-test", action="store_true", help="Run sequential-vs-parallel equivalence self-test first.")
    args = ap.parse_args()

    repo_info = verify_pyirstd_repo(args.pyirstd_repo)
    print(f"[VERIFIED] PyIRSTDMetrics @ {repo_info['commit']} (sha256={repo_info['source_sha256'][:16]}...)")

    sources = json.loads(args.manifest.read_text(encoding="utf-8"))
    if isinstance(sources, dict) and "sources" in sources:
        sources = sources["sources"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledgers_dir = args.out_dir / "ledgers"
    ledgers_dir.mkdir(exist_ok=True)

    summary_rows = []
    full_report = {
        "protocol": {
            "evaluator_repo": repo_info,
            "num_bins": args.num_bins,
            "empty_endpoint_appended": True,
            "expected_valid_points": args.num_bins + 1,
            "strategies": ["DistanceOnly", "OPDC_default"],
            "budgets_ppm": [2, 5, 10, 20],
            "cpu_only": True,
            "zero_training": True,
        },
        "runs": [],
    }

    did_self_test = False
    for src in sources:
        src_id = src["id"]
        label = src["label"]
        prob_dir = Path(src["prob_dir"])
        gt_dir = Path(src["gt_dir"])
        split_txt = Path(src["split_txt"]) if src.get("split_txt") else None
        pairs = match_prediction_gt_pairs(prob_dir, gt_dir, split_txt)

        if args.self_test and not did_self_test:
            run_self_test(args.pyirstd_repo, pairs)
            did_self_test = True

        for strat in ("DistanceOnly", "OPDC_default"):
            t0 = time.time()
            scan = run_official_scan(args.pyirstd_repo, strat, args.num_bins, pairs, args.workers)
            metrics = compute_exact_rational_metrics(scan["ledger"], budgets=(2, 5, 10, 20))
            elapsed = time.time() - t0

            ledger_path = ledgers_dir / f"a6_ledger_{src_id}_{strat}.csv"
            write_ledger_csv(ledger_path, scan["ledger"])
            ledger_sha = sha256_file(ledger_path)

            b10 = metrics["budgets"]["10"]
            eval_tag = f"PyIRSTD ({strat}) @ {repo_info['commit'][:7]}"
            raw_minus_e_str = f"{b10['Raw_minus_E_pp']:+.2f}" if b10["Raw_minus_E_pp"] is not None else "N/A"

            row = {
                "id": src_id,
                "source_and_dataset": label,
                "strategy": strat,
                "evaluator_commit": eval_tag,
                "num_images": scan["num_images"],
                "gt_targets": scan["gt_targets"],
                "total_area": scan["total_area"],
                "mIoU_05_pct": round(scan["mIoU_05_pct"], 2),
                "Pd_05_pct": round(metrics["Pd_at_05_pct"], 2) if metrics["Pd_at_05_pct"] is not None else None,
                "Fa_05_ppm": round(metrics["Fa_at_05_ppm"], 2) if metrics["Fa_at_05_ppm"] is not None else None,
                "median_unique_prob_vals": scan["median_unique_prob_vals"],
                "min_unique_prob_vals": scan["min_unique_prob_vals"],
                "valid_sampled_points": metrics["valid_sampled_points"],
                "total_fa_rebounds": metrics["total_fa_rebounds"],
                "within_H10_rebounds": b10["within_rebounds"],
                "upward_crossings_H10": b10["upward_crossings"],
                "E_10_pct": round(b10["E_H"], 4),
                "Raw_10_pct": round(b10["Raw_H"], 4) if b10["Raw_H"] is not None else None,
                "Raw_minus_E10_pp": round(b10["Raw_minus_E_pp"], 4) if b10["Raw_minus_E_pp"] is not None else None,
                "Step_area_10_pct": round(b10["Step_area"], 4),
                "Lin_area_10_pct": round(b10["Lin_area"], 4),
                "Raw_area_10_pct": round(b10["Raw_area"], 4) if b10["Raw_area"] is not None else None,
                "zero_bgfp_nonzero_fa": metrics["zero_bgfp_nonzero_fa"],
                "ledger_file": ledger_path.name,
                "ledger_sha256": ledger_sha,
                "elapsed_sec": round(elapsed, 2),
            }
            summary_rows.append(row)
            full_report["runs"].append(
                {
                    "source": src,
                    "strategy": strat,
                    "scan_meta": {k: v for k, v in scan.items() if k != "ledger"},
                    "metrics": metrics,
                    "ledger_file": ledger_path.name,
                    "ledger_sha256": ledger_sha,
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"[{src_id:24s} | {strat:12s}] n={scan['num_images']:3d} mIoU@0.5={scan['mIoU_05_pct']:5.2f}% "
                f"Pd@0.5={metrics['Pd_at_05_pct']:5.2f}% Fa@0.5={metrics['Fa_at_05_ppm']:5.2f} | "
                f"pts={metrics['valid_sampled_points']} tot_reb={metrics['total_fa_rebounds']:3d} "
                f"w10={b10['within_rebounds']:3d} x10={b10['upward_crossings']:2d} "
                f"E10={b10['E_H']:5.2f}% Raw-E10={raw_minus_e_str:>7s} Step10={b10['Step_area']:5.2f}% ({elapsed:.1f}s)"
            )

    # Re-verify PyIRSTDMetrics remained 100% untouched after execution
    verify_pyirstd_repo(args.pyirstd_repo)

    # Write JSON, CSV, and Table 4 Markdown
    (args.out_dir / "a6_external_summary.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "a6_external_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "**Table 4. Pre-registered independent external replication using pinned official `PyIRSTDMetrics` (`num_bins=200` uniform grid plus empty endpoint, exact rational counts).**",
        "",
        "| Source and dataset | Evaluator / commit | Valid sampled points | Within H=10 rebounds | Upward crossings | Raw − E(10) | Step area |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        rme = f"{r['Raw_minus_E10_pp']:+.2f} pp" if r["Raw_minus_E10_pp"] is not None else "N/A"
        md_lines.append(
            f"| {r['source_and_dataset']} | {r['evaluator_commit']} | {r['valid_sampled_points']} | "
            f"{r['within_H10_rebounds']} | {r['upward_crossings_H10']} | {rme} | {r['Step_area_10_pct']:.2f}% |"
        )
    (args.out_dir / "a6_table4.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote a6_external_summary.json, a6_external_summary.csv, a6_table4.md to {args.out_dir}")


if __name__ == "__main__":
    main()
