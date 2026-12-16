# -*- coding: utf-8 -*-
"""
E2 - Skeleton geometry statistics: how the three surveys differ.

The model sees only 128x128 binary skeletons, so any domain difference must
appear in their geometry. Per-survey statistics:

  density      fraction of non-zero pixels        (reflection density)
  cc_mean      mean connected-component size     (skeleton continuity)
  endpoint_r   endpoints / skeleton pixels      (fragmentation; higher = more broken)
  orient_mu    structure-tensor main direction (deg, 0 = horizontal)
  orient_R     orientation resultant (0 = isotropic, 1 = fully parallel)
  horiz_frac   pixel-weight fraction within +/-10 deg of horizontal

Orientation comes from the structure tensor of the skeleton (gradient direction
+ 90 deg = reflection tangent), weighted by coherence.

Outputs: Model_Weights/tables/e2_skeleton_stats.csv;
         Input_Data/derived_cache/e2_stats.npz.
"""
import os
import sys
import csv
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, set_threads, skel_for_model, load_dat,
    source_valid_items, load_f3, load_penobscot,
)

N_SAMPLE = 150
RNG = np.random.default_rng(7)


def neighbor_count(sk):
    k = np.ones((3, 3), dtype=np.int32)
    k[1, 1] = 0
    return ndi.convolve(sk.astype(np.int32), k, mode="constant")


def orientation_stats(sk):
    """Structure-tensor orientation statistics. Returns (weighted mean angle, resultant R, horizontal fraction, mean coherence)."""
    f = ndi.gaussian_filter(sk.astype(np.float64), 1.2)
    gy, gx = np.gradient(f)
    Jxx = ndi.gaussian_filter(gx * gx, 3.0)
    Jyy = ndi.gaussian_filter(gy * gy, 3.0)
    Jxy = ndi.gaussian_filter(gx * gy, 3.0)
    tr = Jxx + Jyy
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-12)
    # Gradient direction
    theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    theta_t = theta_g + np.pi / 2.0            # Tangent = reflection strike
    ang = np.mod(theta_t, np.pi)               # [0, pi)
    w = coh * sk                              # Skeleton pixels only, weighted by coherence
    s = w.sum()
    if s <= 0:
        return np.nan, 0.0, 0.0, 0.0
    # Circular statistics (period pi -> doubled angle)
    a2 = 2 * ang
    C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
    R = float(np.hypot(C, S))
    mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
    horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
    return mu, R, horiz, float((w * coh).sum() / s)


def stats_of(sk):
    sk = sk.astype(np.uint8)
    npx = int(sk.sum())
    lab, ncc = ndi.label(sk, structure=np.ones((3, 3)))
    nc = neighbor_count(sk)
    endpoints = int(((nc == 1) & (sk > 0)).sum())
    mu, R, horiz, coh = orientation_stats(sk)
    return dict(density=sk.mean(), cc_mean=npx / max(ncc, 1), endpoint_r=endpoints / max(npx, 1),
                orient_mu=mu, orient_R=R, horiz_frac=horiz, coherence=coh)


def run_domain(name, sections):
    rows = []
    for n, sec in enumerate(sections):
        sk, _ = skel_for_model(sec)
        rows.append(stats_of(sk))
        if (n + 1) % 25 == 0:
            print(f"  {name} {n+1}/{len(sections)}", flush=True)
    keys = rows[0].keys()
    return name, {k: np.array([r[k] for r in rows], dtype=float) for k in keys}


def main():
    set_threads()
    out = {}

    # ---- Source domain: cigFacies training samples (already skeletons, read directly)
    items = source_valid_items()
    sel = RNG.choice(len(items), min(N_SAMPLE, len(items)), replace=False)
    rows = [stats_of(load_dat(items[i][0]) > 0) for i in sel]
    out["cigFacies"] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    print(f"[cigFacies] {len(rows)} samples done", flush=True)

    # ---- F3 (vol[i] is (crossline=701, time=255) = (trace, time); no transpose)
    f3, _ = load_f3()
    idx = RNG.choice(f3.shape[0], N_SAMPLE, replace=False)
    name, d = run_domain("F3", [np.asarray(f3[i]) for i in idx])
    out[name] = d

    # ---- Penobscot
    pen, _ = load_penobscot()
    idx = np.sort(RNG.choice(pen.shape[0], N_SAMPLE, replace=False))
    name, d = run_domain("Penobscot", [np.asarray(pen[i]) for i in idx])
    out[name] = d

    np.savez(os.path.join(CACHE_DIR, "e2_stats.npz"), **{f"{k}__{m}": v for k, dd in out.items() for m, v in dd.items()})

    keys = ["density", "cc_mean", "endpoint_r", "orient_mu", "orient_R", "horiz_frac", "coherence"]
    with open(os.path.join(TAB_DIR, "e2_skeleton_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "metric", "mean", "std", "p05", "p50", "p95"])
        for dom, d in out.items():
            for k in keys:
                v = d[k][np.isfinite(d[k])]
                w.writerow([dom, k, f"{v.mean():.4f}", f"{v.std():.4f}",
                            f"{np.percentile(v,5):.4f}", f"{np.percentile(v,50):.4f}",
                            f"{np.percentile(v,95):.4f}"])
    print("\n[result]")
    for dom, d in out.items():
        print(f"  {dom:11s} dens={d['density'].mean():.3f} cc={d['cc_mean'].mean():6.1f} "
              f"endpt={d['endpoint_r'].mean():.3f} R={d['orient_R'].mean():.3f} "
              f"horiz={d['horiz_frac'].mean():.3f} coh={d['coherence'].mean():.3f}")
    print(f"[saved] {os.path.join(TAB_DIR,'e2_skeleton_stats.csv')}")


if __name__ == "__main__":
    main()
