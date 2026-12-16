# -*- coding: utf-8 -*-
"""
E13b - Paired per-section statistics and equivalence judgement for decimation.

E13 reported only per-metric means. From the cached per-section arrays
(Input_Data/derived_cache/e13_sampling.npz), compute for each survey x metric:
  * mean(k=4) - mean(k=1) with a 95% CI (percentile bootstrap, 10,000 paired
    resamples of sections);
  * equivalence judgement from whether the paired-difference CI falls inside
    the bound (dimensionless metrics +/-0.01; cc_mean in px +/-1 px);
  * dz = delta / SD(k=1) for comparing effect sizes across metrics.

Outputs: Model_Weights/tables/e13_paired.csv, e13_paired_summary.csv.
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TAB_DIR, CACHE_DIR  # noqa: E402

METRICS = ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac", "coherence"]
DOMAINS = ["F3", "Penobscot", "Parihaka"]
EQ_TOL = {"density": 0.01, "cc_mean": 1.0, "endpoint_r": 0.01,
          "orient_R": 0.01, "horiz_frac": 0.01, "coherence": 0.01}
N_BOOT = 10000


def main():
    d = np.load(os.path.join(CACHE_DIR, "e13_sampling.npz"))
    rng = np.random.default_rng(7)
    rows, summ = [], []
    for dom in DOMAINS:
        for m in METRICS:
            a = d[f"{dom}__{m}__k1"].astype(float)
            b = d[f"{dom}__{m}__k4"].astype(float)
            diff = b - a
            n = len(diff)
            idx = rng.integers(0, n, (N_BOOT, n))
            boot = diff[idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            sd1 = a.std(ddof=1)
            tol = EQ_TOL[m]
            equiv = bool((lo > -tol) and (hi < tol))
            rows.append(dict(domain=dom, metric=m, n=n,
                             mean_k1=round(float(a.mean()), 4),
                             mean_k4=round(float(b.mean()), 4),
                             delta=round(float(diff.mean()), 4),
                             ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                             sd_k1=round(float(sd1), 4),
                             dz=round(float(diff.mean() / sd1), 4) if sd1 > 0 else "n/a",
                             eq_tol=tol, equivalent=equiv))
            print(f"{dom:10s} {m:11s} Δ={diff.mean():+.4f} "
                  f"[{lo:+.4f},{hi:+.4f}] dz={diff.mean()/sd1:+.3f} "
                  f"{'equivalent' if equiv else 'NOT within tol'}", flush=True)

    with open(os.path.join(TAB_DIR, "e13_paired.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Per-metric summary: largest absolute paired change across the three surveys and whether all fall within the equivalence bound
    for m in METRICS:
        sub = [r for r in rows if r["metric"] == m]
        maxabs = max(abs(r["delta"]) for r in sub)
        all_eq = all(r["equivalent"] for r in sub)
        summ.append(dict(metric=m, units="px" if m == "cc_mean" else "dimensionless",
                         max_abs_paired_delta=round(maxabs, 4),
                         eq_tol=EQ_TOL[m], equivalent_in_all_three=all_eq,
                         note="paired by section; 95% CI from 10,000 paired bootstraps"))
    with open(os.path.join(TAB_DIR, "e13_paired_summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    print("[saved] e13_paired.csv, e13_paired_summary.csv")


if __name__ == "__main__":
    main()
