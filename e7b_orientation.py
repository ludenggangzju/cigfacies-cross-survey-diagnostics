# -*- coding: utf-8 -*-
"""
E7 - Programmable orientation-convention self-check.

The official pipeline uses (trace, time); the model expects (time, trace). The
two differ by one transpose, and omitting it is equivalent to rotating the input
by 90 degrees, which systematically flips the predictions (Table 2: Penobscot
98.3% chaotic vs 57.8% parallel). This criterion can be applied before any
cross-survey inference:

  structure tensor -> tangent angle -> circular mean mu and resultant R in the
  2theta domain; compare with the source-domain reference mu0 (verified as the
  correct layout); if |mu - mu0| > 45 deg, the orientation differs and a
  transpose is needed.

Also reports the change in mu after one extra transpose. Secondary criterion:
sedimentary reflections are mostly near-horizontal, so a correctly oriented
skeleton has a substantial horizontal/sub-horizontal fraction; an extra
transpose maps 0 deg to 90 deg and drives it to exactly zero, so horiz_frac
< 5% raises an alarm.

Output: Model_Weights/tables/e7b_orientation.csv.
"""
import os
import sys
import csv
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, load_dat, source_valid_items, load_f3, load_penobscot, skel_for_model,
)

N_SAMPLE = 60
N_SRC = 150


def orientation_stats(sk):
    """Orientation statistics identical to E2: circular mean in the 2theta domain, resultant R, horizontal pixel fraction."""
    skf = sk.astype(np.float32)
    if skf.sum() < 30:
        return np.nan, np.nan, np.nan
    f = ndi.gaussian_filter(skf, 1.0)
    gy, gx = np.gradient(f)
    Jxx = ndi.gaussian_filter(gx * gx, 2.0)
    Jyy = ndi.gaussian_filter(gy * gy, 2.0)
    Jxy = ndi.gaussian_filter(gx * gy, 2.0)
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2   # Tangent
    ang = np.mod(theta, np.pi)
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-12)
    w = (skf > 0) * coh
    s = w.sum()
    if s <= 0:
        return np.nan, np.nan, np.nan
    a2 = 2 * ang
    C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
    R = float(np.hypot(C, S))
    mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
    horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
    return mu, R, horiz


def ang_diff(a, b):
    d = abs((a - b) % 180)
    return min(d, 180 - d)


def circ_mean_deg(ms):
    """Circular mean of an axial angle in [0,180): 0 and 180 are equivalent, so average in the 2theta domain. A plain arithmetic mean of angles near 0/180 would give a spurious ~90."""
    a = np.radians(2.0 * np.asarray(ms, dtype=float))
    return float(np.degrees(0.5 * np.arctan2(np.sin(a).mean(),
                                             np.cos(a).mean())) % 180)


# Criterion: sedimentary reflections are mostly near-horizontal, so a correctly oriented skeleton has many horizontal/sub-horizontal pixels.
# An extra transpose maps 0 deg to 90 deg and drives that fraction to exactly zero; horiz_frac < 5% therefore raises an alarm.
HORIZ_MIN = 0.05


def verdict_of(horiz):
    return "ALERT: axis reversed" if horiz < HORIZ_MIN else "ok"


def main():
    rows = []

    # (1) Source reference: .dat files are already skeletons; read directly, no re-skeletonization
    items = source_valid_items()
    rng = np.random.default_rng(0)
    sel = rng.choice(len(items), min(N_SRC, len(items)), replace=False)
    ms, Rs, hs = [], [], []
    for i in sel:
        mu, R, h = orientation_stats(load_dat(items[i][0]) > 0)
        if not np.isnan(mu):
            ms.append(mu); Rs.append(R); hs.append(h)
    mu0 = circ_mean_deg(ms)
    print("[source] mu0=%.1f deg  R=%.3f  horiz=%.3f  (n=%d)"
          % (mu0, np.mean(Rs), np.mean(hs), len(ms)))
    h0 = float(np.mean(hs))
    rows.append(dict(domain="cigFacies", layout="reference (time,trace)", n=len(ms),
                     mu_deg=round(mu0, 1), R=round(float(np.mean(Rs)), 3),
                     horiz_frac=round(h0, 3), delta_deg=0.0,
                     verdict="reference (" + verdict_of(h0) + ")"))

    # (2) Two target surveys: correct layout vs one extra transpose (equivalent to a 90 deg rotation)
    for dom, loader in [("F3", load_f3), ("Penobscot", load_penobscot)]:
        vol, _ = loader()
        n = int(vol.shape[0])
        idx = np.linspace(40, n - 40, N_SAMPLE).astype(int)
        secs = []
        for i in idx:
            s = np.asarray(vol[i], dtype=np.float64)   # vol[i] is already (trace, time)
            t0 = (s.shape[1] - 230) // 2                # Official crop protocol: 100 traces x 230 samples
            secs.append(s[:100, t0:t0 + 230])

        # Correct layout
        ms, Rs, hs = [], [], []
        for s in secs:
            sk, _ = skel_for_model(s)         # Pipeline output + .T = model input convention
            mu, R, h = orientation_stats(sk)
            if not np.isnan(mu):
                ms.append(mu); Rs.append(R); hs.append(h)
        h1 = float(np.mean(hs))
        d = ang_diff(circ_mean_deg(ms), mu0)
        print("[%-10s correct ] mu=%.1f R=%.3f horiz=%.3f -> %s"
              % (dom, circ_mean_deg(ms), np.mean(Rs), h1, verdict_of(h1)))
        rows.append(dict(domain=dom, layout="correct (time,trace)", n=len(ms),
                         mu_deg=round(circ_mean_deg(ms), 1),
                         R=round(float(np.mean(Rs)), 3),
                         horiz_frac=round(h1, 3),
                         delta_deg=round(d, 1), verdict=verdict_of(h1)))

        # Missing transpose
        ms2, Rs2, hs2 = [], [], []
        for s in secs:
            sk, _ = skel_for_model(s)
            mu, R, h = orientation_stats(sk.T)
            if not np.isnan(mu):
                ms2.append(mu); Rs2.append(R); hs2.append(h)
        h2 = float(np.mean(hs2))
        d2 = ang_diff(circ_mean_deg(ms2), mu0)
        print("[%-10s extra .T] mu=%.1f R=%.3f horiz=%.3f -> %s"
              % (dom, circ_mean_deg(ms2), np.mean(Rs2), h2, verdict_of(h2)))
        rows.append(dict(domain=dom, layout="extra .T (rotated 90)", n=len(ms2),
                         mu_deg=round(circ_mean_deg(ms2), 1),
                         R=round(float(np.mean(Rs2)), 3),
                         horiz_frac=round(h2, 3),
                         delta_deg=round(d2, 1), verdict=verdict_of(h2)))

    with open(os.path.join(TAB_DIR, "e7b_orientation.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "layout", "n", "mu_deg", "R",
                                          "horiz_frac", "delta_deg", "verdict"])
        w.writeheader(); w.writerows(rows)
    print("[saved] e7b_orientation.csv")


if __name__ == "__main__":
    main()
