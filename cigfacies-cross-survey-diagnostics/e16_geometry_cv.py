# -*- coding: utf-8 -*-
"""
E16 - Geometry statistics explaining prediction probability under spatially
grouped cross-validation.

R2 = 0.675 (geometry) vs 0.055 (facies one-hot) was obtained with random 5-fold
CV; 500 windows from spatially correlated volumes let train and test share
near-identical local structure and can overstate explanatory power. Here:
  (1) replay the E9d sampling order (seed 47) to recover each window's inline;
  (2) compare pooled out-of-fold R2 for random 5-fold and spatially grouped
      5-fold: geometry(6) / facies one-hot(5) / combined(11);
  (3) block bootstrap over 10 contiguous inline blocks for the 95% CI of
      delta R2 = R2(geometry) - R2(facies).

Outputs: Model_Weights/tables/e16_geometry_cv.csv, e16_geometry_boot.csv.
"""
import os
import sys
import csv
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CB, TAB_DIR, CACHE_DIR  # noqa: E402

PAR_DIR = os.path.join(CB, "Parihaka")
CROP_TR, CROP_T = 100, 230
N_WIN = 500


def replay_inline():
    """Recover each window's inline by replaying the exact E9d random-call sequence."""
    lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
    n_in = lab.shape[0]
    rng = np.random.default_rng(47)
    iid, tried = [], 0
    while len(iid) < N_WIN and tried < N_WIN * 6:
        tried += 1
        i = int(rng.integers(0, n_in))
        x0 = int(rng.integers(0, 590 - CROP_TR + 1))
        t0 = int(rng.integers(0, 1006 - CROP_T + 1))
        lc = np.asarray(lab[i, x0:x0 + CROP_TR, t0:t0 + CROP_T])
        v = lc[lc > 0]
        if v.size < 0.5 * lc.size:
            continue
        iid.append(i)
    assert len(iid) == N_WIN, f"replay produced {len(iid)} windows"
    return np.array(iid)


def oof_pred(X, y, folds):
    pred = np.empty(len(y))
    for k in np.unique(folds):
        m = folds == k
        lr = LinearRegression().fit(X[~m], y[~m])
        pred[m] = lr.predict(X[m])
    return pred


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def report(tag, X, y, folds, rows):
    p = oof_pred(X, y, folds)
    pooled = r2(y, p)
    per = []
    for k in np.unique(folds):
        m = folds == k
        lr = LinearRegression().fit(X[~m], y[~m])
        per.append(r2(y[m], lr.predict(X[m])))
    rows.append(dict(scheme=tag, n=len(y), pooled_oof_r2=round(pooled, 4),
                     fold_r2_mean=round(float(np.mean(per)), 4),
                     fold_r2_sd=round(float(np.std(per, ddof=1)), 4),
                     fold_r2_min=round(float(np.min(per)), 4),
                     fold_r2_max=round(float(np.max(per)), 4)))
    print(f"[{tag}] pooled R2={pooled:.3f}  folds {np.mean(per):.3f}±"
          f"{np.std(per, ddof=1):.3f} ({np.min(per):.3f}-{np.max(per):.3f})", flush=True)
    return pooled


def main():
    d = np.load(os.path.join(CACHE_DIR, "e9d.npz"))
    geom, prob, frac, dom = d["geom"], d["prob"][:, 0], d["frac"], d["dom"]
    iid = replay_inline()
    n = len(prob)
    assert len(iid) == n, (len(iid), n)
    print(f"[data] {n} windows over inlines {iid.min()}-{iid.max()}", flush=True)

    Xg = geom
    Xp = np.eye(5)[dom - 1]
    Xb = np.hstack([Xg, Xp])

    rows = []
    # Original setting: sklearn KFold(shuffle=True, random_state=0), identical to E9d
    rand = np.empty(n, int)
    for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(np.arange(n))):
        rand[te] = k
    nblock = 5
    blk = np.digitize(iid, np.linspace(iid.min(), iid.max() + 1e-9, nblock + 1)[1:-1])

    res = {}
    for tag, folds in [("random 5-fold", rand), ("spatially blocked 5-fold", blk)]:
        for nm, X in [("geometry (6)", Xg), ("facies one-hot (5)", Xp),
                      ("geometry + facies (11)", Xb)]:
            res[(tag, nm)] = report(f"{tag} | {nm}", X, prob, folds, rows)

    with open(os.path.join(TAB_DIR, "e16_geometry_cv.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- Block bootstrap: delta R2 = R2(geometry) - R2(facies), resampling 10 contiguous inline blocks
    nb = 10
    edges = np.linspace(iid.min(), iid.max() + 1e-9, nb + 1)
    b10 = np.clip(np.digitize(iid, edges[1:-1]), 0, nb - 1)
    brng = np.random.default_rng(3)
    deltas, r2g, r2p = [], [], []
    for _ in range(500):
        pick = brng.integers(0, nb, nb)
        idx = np.concatenate([np.where(b10 == b)[0] for b in pick])
        yy = prob[idx]
        if yy.std() == 0:
            continue
        folds = b10[idx]
        pg = oof_pred(Xg[idx], yy, folds)
        pp = oof_pred(Xp[idx], yy, folds)
        a, b = r2(yy, pg), r2(yy, pp)
        r2g.append(a); r2p.append(b); deltas.append(a - b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"[bootstrap] R2 geom={np.mean(r2g):.3f} facies={np.mean(r2p):.3f} "
          f"Δ={np.mean(deltas):.3f} [{lo:.3f},{hi:.3f}]  P(Δ>0)="
          f"{np.mean(np.array(deltas) > 0):.3f}", flush=True)
    with open(os.path.join(TAB_DIR, "e16_geometry_boot.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["statistic", "value"])
        w.writerow(["n_windows", n])
        w.writerow(["n_blocks", nb])
        w.writerow(["mean_R2_geometry", round(float(np.mean(r2g)), 4)])
        w.writerow(["mean_R2_facies", round(float(np.mean(r2p)), 4)])
        w.writerow(["mean_delta", round(float(np.mean(deltas)), 4)])
        w.writerow(["delta_ci_lo", round(float(lo), 4)])
        w.writerow(["delta_ci_hi", round(float(hi), 4)])
        w.writerow(["P_delta_gt_0", round(float(np.mean(np.array(deltas) > 0)), 4)])
        w.writerow(["note", "block bootstrap over 10 contiguous inline blocks, 500 draws; "
                            "grouped out-of-fold predictions recomputed within each draw"])
    print("[saved] e16_geometry_cv.csv, e16_geometry_boot.csv")


if __name__ == "__main__":
    main()
