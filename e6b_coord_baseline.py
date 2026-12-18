# -*- coding: utf-8 -*-
"""
E6b - Joint coordinate baseline on the depth-balanced task.

Single-coordinate checks (t0-only 0.568, x0-only 0.638) exceed the 0.5 binary
chance level, so the task weakens but does not fully remove position information.
Computes t0+x0+inline baselines with the same five-block protocol as E14, on the
same windows cached by E6.

Output: Model_Weights/tables/e6b_coord_baseline.csv.
"""
import os
import sys
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TAB_DIR, CACHE_DIR, PEN_TRAIN_I, PEN_TEST_I  # noqa: E402

BLOCKS = [(0, 92), (92, 184), (184, 276), (276, 368), (368, 460)]
BUF = 10


def bacc(p, y):
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))


def main():
    d = np.load(os.path.join(CACHE_DIR, "e6_cache.npz"))
    y, iid = d["y"], d["iid"]
    t0 = d["t0"].astype(float)
    x0 = d["x0"].astype(float)
    pos = np.c_[t0, x0, iid.astype(float)]
    rows = []

    def run(tag, itr, ite):
        for nm, cols in [("t0 only", [0]), ("x0 only", [1]), ("t0+x0", [0, 1]),
                         ("t0+x0+inline", [0, 1, 2])]:
            Ftr, Fte = pos[itr][:, cols], pos[ite][:, cols]
            sc = StandardScaler().fit(Ftr)
            clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
            clf.fit(sc.transform(Ftr), y[itr])
            p = clf.predict(sc.transform(Fte))
            rows.append(dict(fold=tag, model=nm, n_train=len(itr), n_test=len(ite),
                             OA=round(float((p == y[ite]).mean()), 4),
                             bAcc=round(bacc(p, y[ite]), 4)))
            print(f"  {tag:14s} {nm:14s} bAcc={rows[-1]['bAcc']:.3f}", flush=True)

    itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
    ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
    run("single block", itr, ite)
    for bi, (a, b) in enumerate(BLOCKS):
        ite = np.where((iid >= a) & (iid < b))[0]
        itr = np.where((iid < a - BUF) | (iid >= b + BUF))[0]
        if len(np.unique(y[ite])) < 2:
            continue
        run(f"block {bi+1}", itr, ite)

    with open(os.path.join(TAB_DIR, "e6b_coord_baseline.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for nm in ["t0 only", "x0 only", "t0+x0", "t0+x0+inline"]:
        v = np.array([r["bAcc"] for r in rows if r["fold"].startswith("block")
                      and r["model"] == nm])
        print(f"[5-block] {nm:14s} {v.mean():.3f} ± {v.std(ddof=1):.3f} "
              f"({v.min():.3f}-{v.max():.3f})", flush=True)
    print("[saved] e6b_coord_baseline.csv")


if __name__ == "__main__":
    main()
