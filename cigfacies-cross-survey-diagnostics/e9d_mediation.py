# -*- coding: utf-8 -*-
"""
E9d - Geometry mediation: are outputs driven by skeleton geometry or facies labels?

E9c shows a striking pair: MudstoneA and MTD have almost the same correlation
with chaotic (+0.389 and +0.410) despite opposite geological meanings,
suggesting the model responds to skeleton sparsity/fragmentation rather than
facies concepts. Tests: (1) output vs geometry quantities (horiz_frac ->
p_parallel, endpoint_r -> p_chaotic); (2) the same correlations within a single
facies belt; (3) explanatory power of linear regression R2 (geometry features vs
facies one-hot) predicting p_parallel.

Outputs: Model_Weights/tables/e9d_mediation.csv;
         Input_Data/derived_cache/e9d.npz.
"""
import os
import sys
import csv
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    predict_proba, normalize_sample, skel_for_model,
)
from e2_skeleton_stats import stats_of  # noqa: E402

PAR_DIR = os.path.join(CB, "Parihaka")
CROP_TR, CROP_T = 100, 230
N_WIN = 500
RNG = np.random.default_rng(47)     # Same as E9c -> reuse the same window set

PHASES = {1: "MudstoneA", 2: "MTD", 3: "MudstoneB", 4: "SlopeValley", 5: "Canyon"}
GEOM = ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac", "coherence"]


def main():
    set_threads()
    seis = np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
    model = make_model(1)

    F, P, G = [], [], []
    tried = 0
    while len(F) < N_WIN and tried < N_WIN * 6:
        tried += 1
        i = int(RNG.integers(0, seis.shape[0]))
        x0 = int(RNG.integers(0, 590 - CROP_TR + 1))
        t0 = int(RNG.integers(0, 1006 - CROP_T + 1))
        lc = np.asarray(lab[i, x0:x0 + CROP_TR, t0:t0 + CROP_T])
        v = lc[lc > 0]
        if v.size < 0.5 * lc.size:
            continue
        fr = np.array([(v == k).mean() for k in range(6)], dtype=float)
        sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
        sk, _ = skel_for_model(sec)
        p = predict_proba(model, normalize_sample(sk)[None])[0]
        g = stats_of(sk)
        F.append(fr); P.append(p)
        G.append([g[k] for k in GEOM])
        if len(F) % 100 == 0:
            print(f"  {len(F)}/{N_WIN}", flush=True)

    F, P, G = np.array(F), np.array(P), np.array(G)
    dom = F[:, 1:].argmax(1) + 1          # Dominant facies 1..5 (valid labels only)
    print(f"[collected] {len(F)} windows")

    rows = []

    def rep(tag, x, y):
        r, pv = spearmanr(x, y)
        rows.append([tag, len(x), f"{r:+.3f}", f"{pv:.3g}"])

    # (1) All samples: geometry vs output
    ih = GEOM.index("horiz_frac"); ie = GEOM.index("endpoint_r"); ir = GEOM.index("orient_R")
    rep("all | horiz_frac -> p_parallel", G[:, ih], P[:, 0])
    rep("all | endpoint_r -> p_chaotic", G[:, ie], P[:, 4])
    rep("all | orient_R -> p_parallel", G[:, ir], P[:, 0])
    rep("all | MTD_frac -> p_chaotic", F[:, 2], P[:, 4])
    rep("all | MTD_frac -> p_parallel", F[:, 2], P[:, 0])

    # (2) Within facies belts: does geometry still matter?
    for ph, name in PHASES.items():
        m = dom == ph
        if m.sum() < 15:
            continue
        rep(f"{name}(n={int(m.sum())}) | horiz_frac -> p_parallel", G[m, ih], P[m, 0])
        rep(f"{name}(n={int(m.sum())}) | endpoint_r -> p_chaotic", G[m, ie], P[m, 4])

    # (3) Explanatory-power comparison (5-fold CV R2 predicting p_parallel)
    kf = KFold(5, shuffle=True, random_state=0)
    Xg = G
    Xp = np.eye(5)[dom - 1]
    r2g = cross_val_score(LinearRegression(), Xg, P[:, 0], cv=kf, scoring="r2").mean()
    r2p = cross_val_score(LinearRegression(), Xp, P[:, 0], cv=kf, scoring="r2").mean()
    r2gp = cross_val_score(LinearRegression(), np.hstack([Xg, Xp]), P[:, 0], cv=kf, scoring="r2").mean()

    with open(os.path.join(TAB_DIR, "e9d_mediation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "n", "spearman_rho", "p"])
        for r in rows:
            w.writerow(r)
        w.writerow([])
        w.writerow(["CV R2 (5-fold) predicting p_parallel", "geometry_only", f"{r2g:.3f}"])
        w.writerow(["CV R2 (5-fold) predicting p_parallel", "phase_onehot_only", f"{r2p:.3f}"])
        w.writerow(["CV R2 (5-fold) predicting p_parallel", "geometry+phase", f"{r2gp:.3f}"])

    np.savez(os.path.join(CACHE_DIR, "e9d.npz"), frac=F, prob=P, geom=G, dom=dom)

    print("\n[correlations]")
    for r in rows:
        print(f"  {r[0]:58s} n={r[1]:3d}  rho={r[2]}  p={r[3]}")
    print(f"\n[CV R2 -> p_parallel]  geometry={r2g:.3f}  phase={r2p:.3f}  geom+phase={r2gp:.3f}")


if __name__ == "__main__":
    main()
