# -*- coding: utf-8 -*-
"""
E8a - Skeletonization-operator ablation: is fragmentation caused by the data or
by the implementation?

The official find_2D_peaks (verified in source) does:
    data = data.T                       # -> (time, trace)
    for each trace: exponential_filter(alpha=1)  # identity, no smoothing
    mark strict local maxima along time
i.e. peaks are picked trace by trace with no lateral-continuity constraint - the
structural source of fragmentation.

Six operator variants, all applied to the official data_process output to
isolate the operator:
  V0 official      official per-trace strict local maxima (reproduced baseline)
  V1 alpha0.3      exponential smoothing along time (alpha=0.3) before picking
  V2 local2d_3     2-D local maxima (3x3 neighbourhood)
  V3 peaklink      official peaks + lateral connectivity filter (drop if no
                   neighbour within +/-2 traces)
  V4 morph_p70     threshold p70 + skimage.skeletonize
  V5 morph_p85     threshold p85 + skimage.skeletonize

For each variant x {F3, Penobscot}: (a) geometry statistics, (b) z-scores
against the source reference distribution (official .dat, no pipeline),
(c) zero-shot class distribution of the official weights (200 crops of
100x230, as in E1b).

Outputs: Model_Weights/tables/e8a_operator.csv, e8a_operator_zeroshot.csv.
"""
import os
import sys
import csv
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, CLASSES, set_threads, load_dat, load_f3,
    load_penobscot, source_valid_items, data_process_official, normalize_sample,
    make_model, predict_proba,
)
import torch  # noqa: E402

# Required by the official find_2D_peaks
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "Third_Party_Modules", "cigFaciesNet"))
from utils_dataprocess import find_2D_peaks, exponential_filter  # noqa: E402

from skimage.morphology import skeletonize as morph_skeletonize  # noqa: E402

WIN_X, WIN_T = 100, 230      # Official crop protocol (trace x time)
N_CROP = 200
RNG = np.random.default_rng(11)


# ---------------------------------------------------------------- Operator variants
def op_official(proc):
    return (find_2D_peaks(proc, find_through=False) > 0)


def op_alpha03(proc):
    """Exponential smoothing along time (alpha=0.3), then pick peaks trace by trace."""
    t = proc.T                                   # (time, trace)
    sm = np.stack([np.asarray(exponential_filter(t[:, i], 0.3), dtype=np.float64)
                   for i in range(t.shape[1])], axis=1)
    return (find_2D_peaks(sm.T, find_through=False) > 0)


def op_local2d(proc):
    mx = ndi.maximum_filter(proc, size=3, mode="nearest")
    thr = np.percentile(proc, 60)
    return (proc >= mx) & (proc > thr)


def op_peaklink(proc, radius=2, tol=3):
    """Official peaks + lateral connectivity filter: drop a peak if no neighbour lies within +/-radius traces and +/-tol samples."""
    pk = op_official(proc).astype(np.uint8)      # (trace, time)
    if pk.sum() == 0:
        return pk.astype(bool)
    keep = np.zeros_like(pk)
    nt_, ntr = pk.shape
    ys, xs = np.where(pk)
    for y, x in zip(ys, xs):
        x0, x1 = max(0, x - radius), min(ntr, x + radius + 1)
        y0, y1 = max(0, y - tol), min(nt_, y + tol + 1)
        if pk[y0:y1, x0:x1].sum() > 1:           # Has a neighbour other than itself
            keep[y, x] = 1
    return keep.astype(bool)


def make_morph(pct):
    def f(proc):
        b = proc > np.percentile(proc, pct)
        return morph_skeletonize(b)
    return f


OPS = {
    "V0 official":   op_official,
    "V1 alpha0.3":   op_alpha03,
    "V2 local2d_3":  op_local2d,
    "V3 peaklink":   op_peaklink,
    "V4 morph_p70":  make_morph(70),
    "V5 morph_p85":  make_morph(85),
}


# ---------------------------------------------------------------- Geometry statistics (same definitions as E2)
def neighbor_count(sk):
    k = np.ones((3, 3), dtype=np.int32)
    k[1, 1] = 0
    return ndi.convolve(sk.astype(np.int32), k, mode="constant")


def orientation_stats(sk):
    f = ndi.gaussian_filter(sk.astype(np.float64), 1.2)
    gy, gx = np.gradient(f)
    Jxx = ndi.gaussian_filter(gx * gx, 3.0)
    Jyy = ndi.gaussian_filter(gy * gy, 3.0)
    Jxy = ndi.gaussian_filter(gx * gy, 3.0)
    tr = Jxx + Jyy
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-12)
    theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    ang = np.mod(theta_g + np.pi / 2.0, np.pi)
    w = coh * sk
    s = w.sum()
    if s <= 0:
        return np.nan, 0.0, 0.0
    a2 = 2 * ang
    C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
    R = float(np.hypot(C, S))
    mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
    horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
    return mu, R, horiz


def stats_of(sk):
    sk = sk.astype(np.uint8)
    npx = int(sk.sum())
    lab, ncc = ndi.label(sk, structure=np.ones((3, 3)))
    nc = neighbor_count(sk)
    endpoints = int(((nc == 1) & (sk > 0)).sum())
    mu, R, horiz = orientation_stats(sk)
    return dict(density=float(sk.mean()), cc_mean=npx / max(ncc, 1),
                endpoint_r=endpoints / max(npx, 1), orient_mu=mu, orient_R=R,
                horiz_frac=horiz, n_classes=int(ncc), npx=npx)


# ---------------------------------------------------------------- Sampling
def sample_crops(seis, n):
    """Draw n random (inline, x0, t0) crops; returns [(trace,time) views, ...].

    Both volumes are stored as (inline, crossline, sample), so seis[i] is already
    (trace, time); the official pipeline uses the same convention. No transpose."""
    idx = RNG.choice(seis.shape[0], n, replace=True)
    out = []
    for i in idx:
        sec = np.asarray(seis[i], dtype=np.float64)
        nr, nc = sec.shape
        x0 = int(RNG.integers(0, max(1, nr - WIN_X + 1)))
        t0 = int(RNG.integers(0, max(1, nc - WIN_T + 1)))
        out.append(sec[x0:x0 + WIN_X, t0:t0 + WIN_T])
    return out


def main():
    set_threads()
    torch.set_num_threads(16)
    model = make_model(1)
    model.eval()

    # ---- Source reference distribution (official .dat files are already skeletons; no pipeline)
    items = source_valid_items()
    sel = RNG.choice(len(items), 150, replace=False)
    ref = [stats_of(load_dat(items[i][0]) > 0) for i in sel]
    ref = {k: np.array([r[k] for r in ref], dtype=float) for k in ref[0]}
    ref_mu = {k: float(np.nanmean(v)) for k, v in ref.items()}
    ref_sd = {k: float(np.nanstd(v)) for k, v in ref.items()}
    print("[ref: cigFacies] " + " ".join(
        f"{k}={ref_mu[k]:.3f}" for k in ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac"]))

    f3, _ = load_f3()
    pen, _ = load_penobscot()
    domains = {
        "F3": sample_crops(f3, N_CROP),
        "Penobscot": sample_crops(pen, N_CROP),
    }

    geo_rows, zs_rows, zshot_rows = [], [], []

    for op_name, op in OPS.items():
        for dom, crops in domains.items():
            sts, preds = [], []
            for crop in crops:
                proc = data_process_official(crop)
                sk_tt = op(proc).T               # -> (time, trace) model input convention
                if sk_tt.shape != (128, 128):
                    raise RuntimeError(f"unexpected skel shape {sk_tt.shape}")
                sts.append(stats_of(sk_tt))
                x = normalize_sample(sk_tt.astype(np.float64))[None]
                preds.append(predict_proba(model, x.astype(np.float32))[0])
            g = {k: float(np.nanmean([s[k] for s in sts])) for k in sts[0]}
            geo_rows.append(dict(op=op_name, domain=dom, **{k: round(v, 4) for k, v in g.items()}))
            z = {k: (g[k] - ref_mu[k]) / (ref_sd[k] + 1e-9) for k in ["density", "cc_mean", "endpoint_r", "orient_R"]}
            zs_rows.append(dict(op=op_name, domain=dom, **{k: round(v, 2) for k, v in z.items()}))
            P = np.stack(preds)
            dist = np.bincount(P.argmax(1), minlength=5) / len(P)
            zshot_rows.append(dict(op=op_name, domain=dom,
                                   **{c: round(float(dist[k]), 4) for k, c in enumerate(CLASSES)},
                                   mean_conf=round(float(P.max(1).mean()), 4),
                                   n_used=int((dist > 0.02).sum())))
            print(f"[{op_name:14s}] {dom:10s} dens={g['density']:.3f} endpt={g['endpoint_r']:.3f} "
                  f"R={g['orient_R']:.3f} horiz={g['horiz_frac']:.3f} | "
                  f"pred top={CLASSES[int(dist.argmax())]} {dist.max():.2f} "
                  f"chaotic={dist[4]:.2f} meanconf={P.max(1).mean():.3f}", flush=True)

    with open(os.path.join(TAB_DIR, "e8a_operator.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(geo_rows[0].keys()))
        w.writeheader()
        w.writerows(geo_rows)
    with open(os.path.join(TAB_DIR, "e8a_operator_zscores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zs_rows[0].keys()))
        w.writeheader()
        w.writerows(zs_rows)
    with open(os.path.join(TAB_DIR, "e8a_operator_zeroshot.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zshot_rows[0].keys()))
        w.writeheader()
        w.writerows(zshot_rows)

    # Summary: is the cross-survey ordering of endpoints consistent across the 6 operators?
    print("\n[check] endpoint_r ordering (F3 > Penobscot ?)")
    for op_name in OPS:
        a = next(r for r in geo_rows if r["op"] == op_name and r["domain"] == "F3")
        b = next(r for r in geo_rows if r["op"] == op_name and r["domain"] == "Penobscot")
        print(f"  {op_name:14s} F3={a['endpoint_r']:.3f} Pen={b['endpoint_r']:.3f} "
              f"ratio={a['endpoint_r'] / max(b['endpoint_r'], 1e-6):.2f}x "
              f"-> {'F3 more fragmented' if a['endpoint_r'] > b['endpoint_r'] else 'Reversed!'}")
    print(f"[saved] {os.path.join(TAB_DIR, 'e8a_operator.csv')}")


if __name__ == "__main__":
    main()
