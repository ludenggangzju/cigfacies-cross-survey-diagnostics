# -*- coding: utf-8 -*-
"""
E9c - MTD area fraction vs chaotic prediction-rate gradient.

MTD is only 4% of the Parihaka volume and scattered in fragments, so windows of
60% purity are not available; a gradient response is a more robust and stricter
test. If the model recognises chaotic reflections as a facies semantic,
p_chaotic should rise monotonically with MTD fraction; if it matches source-domain
skeleton style, the gradient should vanish. Also tests Canyon fraction vs fill
probability and reports the Spearman matrix of six facies fractions against five
prediction probabilities.

Outputs: Model_Weights/tables/e9c_mtd_gradient.csv, e9c_phase_corr.csv;
         Input_Data/derived_cache/e9c.npz.
"""
import os
import sys
import csv
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    predict_proba, normalize_sample, skel_for_model,
)

PAR_DIR = os.path.join(CB, "Parihaka")
CROP_TR, CROP_T = 100, 230
N_WIN = 500
RNG = np.random.default_rng(47)

PHASES = {0: "Basement", 1: "MudstoneA", 2: "MTD", 3: "MudstoneB",
          4: "SlopeValley", 5: "Canyon"}


def main():
    set_threads()
    seis = np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
    model = make_model(1)

    F, P, D = [], [], []
    tried = 0
    while len(F) < N_WIN and tried < N_WIN * 6:
        tried += 1
        i = int(RNG.integers(0, seis.shape[0]))
        x0 = int(RNG.integers(0, 590 - CROP_TR + 1))
        t0 = int(RNG.integers(0, 1006 - CROP_T + 1))
        lc = np.asarray(lab[i, x0:x0 + CROP_TR, t0:t0 + CROP_T])
        v = lc[lc > 0]
        if v.size < 0.5 * lc.size:      # Discard windows where valid labels cover less than half the crop
            continue
        fr = np.array([(v == k).mean() for k in range(6)], dtype=float)
        sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
        sk, _ = skel_for_model(sec)
        p = predict_proba(model, normalize_sample(sk)[None])[0]
        F.append(fr); P.append(p); D.append(float(sk.mean()))
        if len(F) % 100 == 0:
            print(f"  {len(F)}/{N_WIN}", flush=True)

    F = np.array(F); P = np.array(P); D = np.array(D)
    print(f"[collected] {len(F)} windows")

    # ---- Gradient table: binned by MTD area fraction
    bins = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.01]
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (F[:, 2] >= a) & (F[:, 2] < b)
        if m.sum() == 0:
            continue
        rows.append(dict(bin=f"{a:.2f}-{min(b,1):.2f}", n=int(m.sum()),
                         mtd=float(F[m, 2].mean()),
                         chaotic=float((P[m].argmax(1) == 4).mean()),
                         parallel=float((P[m].argmax(1) == 0).mean()),
                         p_chaotic=float(P[m, 4].mean())))

    # ---- Gradient table: binned by Canyon area fraction (vs fill probability)
    crows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (F[:, 5] >= a) & (F[:, 5] < b)
        if m.sum() == 0:
            continue
        crows.append(dict(bin=f"{a:.2f}-{min(b,1):.2f}", n=int(m.sum()),
                          canyon=float(F[m, 5].mean()),
                          fill=float((P[m].argmax(1) == 2).mean()),
                          p_fill=float(P[m, 2].mean())))

    # ---- Correlation
    r_mtd, p_mtd = spearmanr(F[:, 2], P[:, 4])
    r_can, p_can = spearmanr(F[:, 5], P[:, 2])
    hi = F[:, 2] >= 0.10
    lo = F[:, 2] <= 0.005
    if hi.sum() >= 5 and lo.sum() >= 5:
        u_stat, u_p = mannwhitneyu(P[hi, 4], P[lo, 4], alternative="greater")
    else:
        u_p = np.nan

    with open(os.path.join(TAB_DIR, "e9c_mtd_gradient.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mtd_frac_bin", "n", "mean_mtd_frac", "pred_chaotic_rate", "pred_parallel_rate", "mean_p_chaotic"])
        for r in rows:
            w.writerow([r["bin"], r["n"], f"{r['mtd']:.3f}", f"{r['chaotic']:.3f}",
                        f"{r['parallel']:.3f}", f"{r['p_chaotic']:.4f}"])
        w.writerow([])
        w.writerow(["canyon_frac_bin", "n", "mean_canyon_frac", "pred_fill_rate", "", "mean_p_fill"])
        for r in crows:
            w.writerow([r["bin"], r["n"], f"{r['canyon']:.3f}", f"{r['fill']:.3f}", "", f"{r['p_fill']:.4f}"])
        w.writerow([])
        w.writerow(["spearman_mtd_vs_p_chaotic", f"{r_mtd:.3f}", f"p={p_mtd:.4g}"])
        w.writerow(["spearman_canyon_vs_p_fill", f"{r_can:.3f}", f"p={p_can:.4g}"])
        w.writerow(["MWU p(hi_mtd > lo_mtd, p_chaotic)", f"{u_p:.4g}"])

    # ---- Facies-vs-prediction correlation matrix
    with open(os.path.join(TAB_DIR, "e9c_phase_corr.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase"] + [f"rho_{c}" for c in CLASSES] + [f"p_{c}" for c in CLASSES])
        for k in range(6):
            rhos, ps = [], []
            for j in range(N_CLS):
                r, pv = spearmanr(F[:, k], P[:, j])
                rhos.append(f"{r:+.3f}"); ps.append(f"{pv:.3g}")
            w.writerow([PHASES[k]] + rhos + ps)

    np.savez(os.path.join(CACHE_DIR, "e9c.npz"), frac=F, prob=P, dens=D)

    print("\n[MTD gradient]")
    for r in rows:
        print(f"  MTD {r['bin']:9s} n={r['n']:3d}  chaotic={r['chaotic']*100:5.1f}%  parallel={r['parallel']*100:5.1f}%")
    print(f"  Spearman(MTD frac, p_chaotic) = {r_mtd:+.3f}  (p={p_mtd:.3g}); MWU p={u_p:.3g}")
    print("\n[Canyon gradient]")
    for r in crows:
        print(f"  Canyon {r['bin']:9s} n={r['n']:3d}  fill={r['fill']*100:5.1f}%")
    print(f"  Spearman(Canyon frac, p_fill) = {r_can:+.3f}  (p={p_can:.3g})")


if __name__ == "__main__":
    main()
