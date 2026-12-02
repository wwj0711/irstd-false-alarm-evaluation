#!/usr/bin/env python3
"""Standalone exact-rational verification of all 14 external third-party integer ROC ledgers."""
import csv, hashlib, json, math
from bisect import bisect_right
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_ROOT = ROOT / "external_ledgers_14"
SUMMARY = ROOT / "provenance_and_verification" / "a6_external_summary_redacted.json"
EXACT_REF = ROOT / "tables" / "a6_exact_fractions.json"

def main():
    report = json.loads(SUMMARY.read_text(encoding="utf-8"))
    exact_ref = {(r["id"], r["strategy"], int(r["H"])): r for r in json.loads(EXACT_REF.read_text(encoding="utf-8"))}
    assert len(report["runs"]) == 14
    checks = 0
    tot_pts, tot_reb = 0, 0
    w10_sum, w10_curves, x10_sum = 0, 0, 0

    for run in report["runs"]:
        sid = run["source"]["id"]
        strat = run["strategy"]
        p = LEDGER_ROOT / run["ledger_file"]
        assert p.is_file(), f"Missing {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == run["ledger_sha256"]
        rr = list(csv.DictReader(p.open(encoding="utf-8")))
        assert len(rr) == 201
        tot_pts += len(rr)
        cols = ["fp_area", "total_area", "tp_objs", "fp_objs", "fn_objs", "gt_targets", "background_fp_pixels", "predicted_pixels"]
        ints = [{k: int(r[k]) for k in cols} for r in rr]
        assert all(a[k] >= b[k] for a, b in zip(ints, ints[1:]) for k in ("background_fp_pixels", "predicted_pixels"))
        pts = [(Q(x["fp_area"] * 10**6, x["total_area"]), Q(x["tp_objs"] * 100, x["gt_targets"])) for x in ints]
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

        reb = sum(b[0] > a[0] for a, b in zip(pts, pts[1:]))
        assert reb == run["metrics"]["total_fa_rebounds"]
        tot_reb += reb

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
            if h == 10:
                w10_sum += within
                w10_curves += int(within > 0)
                x10_sum += cross

            ref_e = exact_ref[(sid, strat, h)]
            for k, v in [("E_H", E), ("Raw_H", R), ("Step_area", step), ("Lin_area", lin), ("Raw_area", raw_auc), ("Raw_minus_E_pp", R - E), ("Lin_minus_Step_pp", lin - step), ("Step_minus_Raw_pp", step - raw_auc)]:
                assert Q(ref_e[k]) == v, (sid, strat, h, k)
                checks += 1
            assert int(ref_e["within"]) == within and int(ref_e["crossings"]) == cross

    print(f"[PASS] External 14/14 ledgers verified: points={tot_pts}, total_rebounds={tot_reb}, H=10 within={w10_sum} ({w10_curves}/14), crossings={x10_sum}, exact_rational_checks={checks}")

if __name__ == "__main__":
    main()
