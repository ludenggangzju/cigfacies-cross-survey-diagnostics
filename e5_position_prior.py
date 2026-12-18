# -*- coding: utf-8 -*-
"""
E5 - Position-prior control: how much of the label is answerable without seismic data?

Window labels are set by the dominant class of a depth band, and intervals are
near-horizontal, so depth alone carries class information. Trains logistic
regression on position-only features (t0, x0, inline) and verifies the pipeline
with a label-permutation control.

Output: Model_Weights/tables/e5_position_prior.csv.
"""
import os
import sys
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TAB_DIR, basic_metrics  # noqa: E402
from pen_windows import build, split_idx  # noqa: E402


def bacc(pred, y):
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def main():
    d = build()
    y, iid, x0, t0 = d["y"], d["iid"], d["x0"].astype(float), d["t0"].astype(float)
    itr, ite = split_idx(iid)
    yt = y[ite]
    rows = []

    def add(name, pred):
        oa, b = (pred == yt).mean(), bacc(pred, yt)
        rows.append(dict(feature=name, OA=round(float(oa), 4), bAcc=round(b, 4)))
        print(f"[{name:16s}] OA={oa:.4f} bAcc={b:.4f}")

    maj = np.bincount(yt).argmax()
    add("majority", np.full(len(ite), maj))

    feats = {
        "depth t0 only": t0[itr][:, None],
        "xline x0 only": x0[itr][:, None],
        "inline id only": iid[itr][:, None].astype(float),
        "t0 + x0": np.c_[t0[itr], x0[itr]],
    }
    for name, F in feats.items():
        sc = StandardScaler().fit(F)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(F), y[itr])
        Fte = {"depth t0 only": t0[ite][:, None], "xline x0 only": x0[ite][:, None],
               "inline id only": iid[ite][:, None].astype(float),
               "t0 + x0": np.c_[t0[ite], x0[ite]]}[name]
        add(name, clf.predict(sc.transform(Fte)))

    # Label-permutation control (pipeline leakage check): fit random labels with position features
    rng = np.random.default_rng(0)
    ysh = rng.permutation(y[itr])
    sc = StandardScaler().fit(feats["t0 + x0"])
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(feats["t0 + x0"]), ysh)
    p = clf.predict(sc.transform(np.c_[t0[ite], x0[ite]]))
    add("shuffled-label control", p)

    with open(os.path.join(TAB_DIR, "e5_position_prior.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["feature", "OA", "bAcc"])
        w.writeheader()
        w.writerows(rows)
    print("[saved] e5_position_prior.csv")


if __name__ == "__main__":
    main()
