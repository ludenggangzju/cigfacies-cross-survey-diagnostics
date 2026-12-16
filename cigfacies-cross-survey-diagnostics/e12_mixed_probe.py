# -*- coding: utf-8 -*-
"""
E12 - Mixed probe: is position information accessible or merely unguided?

Concatenate explicit t0 with frozen convolutional features under the same N=150
budget as E8b (whose unfreezing scan peaked at 0.730, far below the 0.964
position-only baseline). Nearing 0.964 means position is present but needs
explicit guidance; staying far below means the frozen pathway lacks absolute
position. Same task as E4/E8b: Penobscot three-class interval windows, official
train/test blocks, N=150 per class, 5 seeds, logistic-regression probe.

Feature sets: skel / amp / t0 / t0+x0 / skel+t0 / skel+t0+x0 /
PCA-16(skel)+t0 / amp+t0.

Outputs: Model_Weights/tables/e12_mixed_probe.csv;
         Input_Data/derived_cache/e12_mixed_probe.npz.
"""
import os
import sys
import csv
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, set_threads, make_model, FeatureExtractor,
)
from pen_windows import build, split_idx  # noqa: E402

N = 150
SEEDS = [0, 1, 2, 3, 4]
OUT_CSV = os.path.join(TAB_DIR, "e12_mixed_probe.csv")
OUT_NPZ = os.path.join(CACHE_DIR, "e12_mixed_probe.npz")


def balanced_take(y, pool, n, rng):
    take = []
    cls = np.unique(y[pool])
    per = {int(k): n // len(cls) + (1 if i < n % len(cls) else 0)
           for i, k in enumerate(cls)}
    for k in cls:
        pk = pool[y[pool] == k]
        take += list(rng.choice(pk, min(per[int(k)], len(pk)), replace=False))
    return np.array(take)


def bacc(p, y):
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))


def probe(F, y, itr, ite, seed):
    rng = np.random.default_rng(seed)
    take = balanced_take(y, itr, N, rng)
    sc = StandardScaler().fit(F[take])
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    clf.fit(sc.transform(F[take]), y[take])
    p = clf.predict(sc.transform(F[ite]))
    return bacc(p, y[ite])


def frozen_feats(X, model, tag):
    ex = FeatureExtractor(model)
    t0 = time.time()
    F = []
    for s in range(0, len(X), 32):
        xb = torch.from_numpy(np.asarray(X[s:s + 32], dtype=np.float32))[:, None]
        F.append(ex(xb))
    ex.close()
    F = np.concatenate(F, 0)
    print(f"[feat] {tag:5s} {F.shape} ({time.time() - t0:.0f}s)", flush=True)
    return F.astype(np.float32)


def main():
    set_threads()
    d = build()
    y = d["y"]
    iid = d["iid"]
    t0 = d["t0"].astype(np.float64)
    x0 = d["x0"].astype(np.float64)
    itr, ite = split_idx(iid)
    print(f"train {len(itr)}  test {len(ite)}", flush=True)

    model = make_model(1)
    F_skel = frozen_feats(d["skel"], model, "skel")
    F_amp = frozen_feats(d["amp"], model, "amp")

    pos = np.stack([t0, x0], 1)
    # Normalise by window height so the position prior has interpretable units
    pos = pos / np.array([128.0, 128.0])

    blocks = {
        "skel": F_skel,
        "amp": F_amp,
        "t0": pos[:, :1],
        "t0+x0": pos,
        "skel+t0": np.concatenate([F_skel, pos[:, :1]], 1),
        "skel+t0+x0": np.concatenate([F_skel, pos], 1),
        "amp+t0": np.concatenate([F_amp, pos[:, :1]], 1),
    }

    rows, store = [], {}
    for name, F in blocks.items():
        vals = [probe(F, y, itr, ite, s) for s in SEEDS]
        vals = np.array(vals)
        store[name] = vals
        print(f"  {name:12s} bAcc={vals.mean():.3f}±{vals.std():.3f}", flush=True)

    # "Few convolutional features": PCA-16 fitted on the training folds, then concatenated with t0
    vals = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        take = balanced_take(y, itr, N, rng)
        pca = PCA(n_components=16, random_state=0).fit(F_skel[take])
        Fm = np.concatenate([pca.transform(F_skel), pos[:, :1]], 1)
        sc = StandardScaler().fit(Fm[take])
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
        clf.fit(sc.transform(Fm[take]), y[take])
        vals.append(bacc(clf.predict(sc.transform(Fm[ite])), y[ite]))
    vals = np.array(vals)
    store["skel16+t0"] = vals
    print(f"  {'skel16+t0':12s} bAcc={vals.mean():.3f}±{vals.std():.3f}", flush=True)

    for name, vals in store.items():
        rows.append(dict(probe=name, n_per_class=N // 3, seeds=len(SEEDS),
                         bAcc_mean=round(float(vals.mean()), 4),
                         bAcc_sd=round(float(vals.std()), 4)))

    os.makedirs(TAB_DIR, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(OUT_NPZ, **store)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
