#!/usr/bin/env python3
"""Standalone exact-rational verification of all 43 archived internal integer ROC ledgers."""
import csv, hashlib, math
from bisect import bisect_right
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_ROOT = ROOT / "internal_ledgers_43"
REF_TABLE = ROOT / "tables" / "roc_recomputed_43runs.csv"
REF_LOW = ROOT / "tables" / "low_budget_rebounds.csv"

def eval_curve(rows):
    pts = [
        (Q(int(r["false_alarm_pixels"]) * 10**6, int(r["total_pixels"])),
         Q(int(r["matched_targets"]) * 100, int(r["gt_targets"])))
        for r in rows
    ]
    n = len(pts)
    rebounds = sum(b[0] > a[0] for a, b in zip(pts, pts[1:]))
    zero_bgfp = any(int(r["background_fp_pixels"]) == 0 and int(r["false_alarm_pixels"]) > 0 for r in rows)
    fs = sorted({f for f, _ in pts})
    raw_y = [max(p for f, p in pts if f == x) for x in fs]
    env_y = [max(raw_y[: i + 1]) for i in range(len(fs))]

    def interp(x, ys):
        j = bisect_right(fs, x) - 1
        if j == len(fs) - 1:
            return ys[j]
        return ys[j] + (ys[j + 1] - ys[j]) * (x - fs[j]) / (fs[j + 1] - fs[j])

    def feas(x):
        return max(p for f, p in pts if f <= x)

    budgets = {}
    for h in (2, 5, 10, 20):
        H = Q(h)
        knots = sorted({Q(0), H, *[f for f in fs if f < H]})
        segs = list(zip(knots, knots[1:]))
        E = feas(H)
        R = interp(H, raw_y)
        step = sum((b - a) * feas((a + b) / 2) for a, b in segs) / H
        lin = sum((b - a) * interp((a + b) / 2, env_y) for a, b in segs) / H
        raw_auc = sum((b - a) * interp((a + b) / 2, raw_y) for a, b in segs) / H
        within = sum(a[0] < b[0] <= H for a, b in zip(pts, pts[1:]))
        cross = sum(a[0] <= H < b[0] for a, b in zip(pts, pts[1:]))
        budgets[h] = dict(E=E, Raw=R, Step=step, Lin=lin, RawAUC=raw_auc, within=within, cross=cross)
    return n, rebounds, zero_bgfp, budgets

def main():
    ref_rows = list(csv.DictReader(REF_TABLE.open(encoding="utf-8")))
    assert len(ref_rows) == 43
    tot_pts, tot_reb, tot_zbg = 0, 0, 0
    low_acc = {h: [0, 0, 0, 0] for h in (2, 5, 10, 20)}
    checks = 0
    min_raw_obs, max_raw_obs = Q(10**9), Q(-10**9)

    for ref in ref_rows:
        exp = ref["exp_name"]
        p = LEDGER_ROOT / exp / "val_roc_curve_dense.csv"
        assert p.is_file(), f"Missing {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == ref["csv_sha256"], f"SHA256 mismatch: {exp}"
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        n, reb, zbg, buds = eval_curve(rows)
        assert n == int(ref["points"]) and reb == int(ref["fa_rebounds"])
        assert str(zbg) == ref["zero_bgfp_nonzero_fa"]
        tot_pts += n
        tot_reb += reb
        tot_zbg += int(zbg)
        for h in (2, 5, 10, 20):
            b = buds[h]
            low_acc[h][0] += b["within"]
            low_acc[h][1] += int(b["within"] > 0)
            low_acc[h][2] += b["cross"]
            low_acc[h][3] += int(b["cross"] > 0)
            for k, col in [("E", f"Pd_obs_Fa{h}"), ("Raw", f"Pd_raw_Fa{h}"), ("Step", f"EAUC_step_Fa{h}"), ("Lin", f"EAUC_lin_Fa{h}"), ("RawAUC", f"AUC_raw_Fa{h}")]:
                assert math.isclose(float(b[k]), float(ref[col]), abs_tol=1e-9, rel_tol=1e-11), (exp, h, k)
                checks += 1
        d10 = buds[10]["Raw"] - buds[10]["E"]
        min_raw_obs = min(min_raw_obs, d10)
        max_raw_obs = max(max_raw_obs, d10)

    ref_low = list(csv.DictReader(REF_LOW.open(encoding="utf-8")))
    for r in ref_low:
        h = int(r["budget_ppm"])
        assert low_acc[h] == [int(r["within_budget_rebounds"]), int(r["runs_within"]), int(r["upward_budget_crossings"]), int(r["runs_crossing"])]

    print(f"[PASS] Internal 43/43 ledgers verified: points={tot_pts}, rebounds={tot_reb}, zero_bgfp={tot_zbg}/43, checks={checks}")
    print(f"[PASS] H=10 within={low_acc[10][0]} ({low_acc[10][1]}/43), crossings={low_acc[10][2]} ({low_acc[10][3]}/43), Raw-E range=[{float(min_raw_obs):+.4f}, {float(max_raw_obs):+.4f}] pp")

if __name__ == "__main__":
    main()
