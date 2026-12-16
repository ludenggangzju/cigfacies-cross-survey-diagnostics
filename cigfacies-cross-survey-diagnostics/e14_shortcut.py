# -*- coding: utf-8 -*-
"""
E14 - Spatial shortcut audit: multi-block repeats and information gain of three
model families.

(A) Five contiguous inline blocks (92 inlines each) held out in turn, with a
    +/-10 inline buffer (window width 100 traces; 10 inlines is 1/10 of the
    window and well below the empirical spatial-correlation scale). Six models
    per fold: t0 / x0 / t0+x0 / t0+x0+inline / image / image+coords. Metrics:
    OA, balanced accuracy, multi-class log-loss; plus a label-permutation control.
(B) The original single split (train 0-400 / test 411-460) as a reference row.
(C) Moran's I encoding: one-vs-rest binary indicators per class, and the
    variability of ordinary Moran's I under random re-encodings.

Outputs: Model_Weights/tables/e14_shortcut_blocks.csv,
         e14_shortcut_delta.csv, e14_moran_byclass.csv,
         e14_moran_encoding.csv; Input_Data/derived_cache/e14_feats.npz.
"""
import os
import sys
import csv
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, CLASSES, set_threads, make_model, FeatureExtractor,
    moran_i, moran_perm_p,
)
from pen_windows import build  # noqa: E402

BLOCKS = [(0, 92), (92, 184), (184, 276), (276, 368), (368, 460)]
BUF = 10                     # inline buffer (excluded on both sides of the held-out block)
FEAT_CACHE = os.path.join(CACHE_DIR, "e14_feats.npz")


def bacc(p, y):
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))


def feats(d, tag="skel"):
    if os.path.exists(FEAT_CACHE):
        z = np.load(FEAT_CACHE)
        if f"F_{tag}" in z.files:
            return z[f"F_{tag}"]
    model = make_model(1)
    ex = FeatureExtractor(model)
    X = d[tag].astype(np.float32)
    out, t0 = [], time.time()
    for s in range(0, len(X), 32):
        out.append(ex(torch.from_numpy(np.asarray(X[s:s + 32], dtype=np.float32))[:, None]))
    ex.close()
    F = np.concatenate(out, 0).astype(np.float32)
    print(f"[feat] {tag} {F.shape} {time.time()-t0:.0f}s", flush=True)
    store = {}
    if os.path.exists(FEAT_CACHE):
        z = np.load(FEAT_CACHE)
        store = {k: z[k] for k in z.files}
    store[f"F_{tag}"] = F
    np.savez_compressed(FEAT_CACHE, **store)
    return F


def fit_eval(Ftr, ytr, Fte, yte):
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced")
    clf.fit(sc.transform(Ftr), ytr)
    Z = sc.transform(Fte)
    p = clf.predict(Z)
    pr = clf.predict_proba(Z)
    return dict(OA=float((p == yte).mean()), bAcc=bacc(p, yte),
                logloss=float(log_loss(yte, pr, labels=[0, 1, 2])))


def main():
    set_threads()
    d = build()
    y, iid = d["y"], d["iid"]
    x0 = d["x0"].astype(float)
    t0 = d["t0"].astype(float)
    F = feats(d, "skel")
    pos = np.c_[t0, x0, iid.astype(float)]

    rows = []

    def run(tag, itr, ite):
        yt = y[ite]
        maj = np.bincount(y[itr]).argmax()
        base = dict(OA=float((np.full(len(ite), maj) == yt).mean()),
                    bAcc=bacc(np.full(len(ite), maj), yt), logloss=float("nan"))
        ncls = {f"n_test_cls{k}": int((yt == k).sum()) for k in range(3)}
        rows.append(dict(fold=tag, model="majority", n_train=len(itr), n_test=len(ite),
                         n_test_cls0=ncls["n_test_cls0"], n_test_cls1=ncls["n_test_cls1"],
                         n_test_cls2=ncls["n_test_cls2"],
                         **{k: round(v, 4) if v == v else "n/a" for k, v in base.items()}))
        models = {
            "t0 only": ([0], False),
            "x0 only": ([1], False),
            "t0+x0": ([0, 1], False),
            "t0+x0+inline": ([0, 1, 2], False),
            "image only": ([], True),
            "image+t0+x0": ([0, 1], True),
        }
        for name, (cols, use_img) in models.items():
            parts_tr, parts_te = [], []
            if use_img:
                parts_tr.append(F[itr])
                parts_te.append(F[ite])
            if cols:
                parts_tr.append(pos[itr][:, cols])
                parts_te.append(pos[ite][:, cols])
            Ftr = np.hstack(parts_tr)
            Fte = np.hstack(parts_te)
            r = fit_eval(Ftr, y[itr], Fte, yt)
            rows.append(dict(fold=tag, model=name, n_train=len(itr), n_test=len(ite),
                             n_test_cls0=ncls["n_test_cls0"], n_test_cls1=ncls["n_test_cls1"],
                             n_test_cls2=ncls["n_test_cls2"],
                             **{k: round(v, 4) for k, v in r.items()}))
            print(f"  {tag:14s} {name:14s} OA={r['OA']:.3f} bAcc={r['bAcc']:.3f} "
                  f"ll={r['logloss']:.3f}", flush=True)
        # Label-permutation control: same position features + shuffled labels (20 permutations; report the distribution, not a single draw)
        rng = np.random.default_rng(0)
        perm_b, perm_o = [], []
        for _ in range(20):
            ysh = rng.permutation(y[itr])
            r = fit_eval(pos[itr], ysh, pos[ite], yt)
            perm_b.append(r["bAcc"]); perm_o.append(r["OA"])
        rows.append(dict(fold=tag, model="permuted-label control (20 draws)", n_train=len(itr),
                         n_test=len(ite), n_test_cls0=ncls["n_test_cls0"],
                         n_test_cls1=ncls["n_test_cls1"], n_test_cls2=ncls["n_test_cls2"],
                         OA=round(float(np.mean(perm_o)), 4),
                         bAcc=round(float(np.mean(perm_b)), 4),
                         logloss="n/a"))
        print(f"  {tag:14s} {'permuted':14s} bAcc={np.mean(perm_b):.3f} "
              f"(max {np.max(perm_b):.3f})", flush=True)

    # (B) Single split used in the original study
    itr = np.where((iid <= 400))[0]
    ite = np.where((iid >= 411))[0]
    run("single block", itr, ite)

    # (A) Five contiguous blocks, each held out in turn
    for bi, (a, b) in enumerate(BLOCKS):
        ite = np.where((iid >= a) & (iid < b))[0]
        itr = np.where((iid < a - BUF) | (iid >= b + BUF))[0]
        run(f"block {bi+1} [{a},{b})", itr, ite)

    with open(os.path.join(TAB_DIR, "e14_shortcut_blocks.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- Summary: 5-fold mean/dispersion and the image-only gain relative to coordinates
    folds = [r["fold"] for r in rows if r["fold"].startswith("block")]
    folds = list(dict.fromkeys(folds))
    names = ["t0 only", "x0 only", "t0+x0", "t0+x0+inline", "image only",
             "image+t0+x0", "permuted-label control (20 draws)"]
    agg = []
    for nm in names:
        b = np.array([r["bAcc"] for r in rows if r["fold"] in folds and r["model"] == nm])
        l = np.array([r["logloss"] for r in rows
                      if r["fold"] in folds and r["model"] == nm and r["logloss"] != "n/a"],
                     dtype=float)
        agg.append(dict(model=nm, bAcc_mean=round(float(b.mean()), 4),
                        bAcc_sd=round(float(b.std(ddof=1)), 4),
                        bAcc_min=round(float(b.min()), 4),
                        bAcc_max=round(float(b.max()), 4),
                        logloss_mean=round(float(l.mean()), 4) if len(l) else "n/a"))
        print(f"[5-block] {nm:24s} bAcc={b.mean():.3f}±{b.std(ddof=1):.3f} "
              f"({b.min():.3f}-{b.max():.3f})", flush=True)

    # Per-fold image gain: image+coords minus the best coordinate-only model
    deltas = []
    for fd in folds:
        sub = {r["model"]: r for r in rows if r["fold"] == fd}
        coord_best = max(sub[k]["bAcc"] for k in ("t0 only", "x0 only", "t0+x0", "t0+x0+inline"))
        coord_ll = min(sub[k]["logloss"] for k in ("t0 only", "x0 only", "t0+x0", "t0+x0+inline")
                       if sub[k]["logloss"] != "n/a")
        deltas.append(dict(fold=fd,
                           coord_best=round(coord_best, 4),
                           image_only=sub["image only"]["bAcc"],
                           image_plus_coord=sub["image+t0+x0"]["bAcc"],
                           delta_image_alone=round(sub["image only"]["bAcc"] - coord_best, 4),
                           delta_image_plus_coord=round(sub["image+t0+x0"]["bAcc"] - coord_best, 4),
                           delta_logloss=round(sub["image+t0+x0"]["logloss"] - coord_ll, 4)))
    for k in ("delta_image_alone", "delta_image_plus_coord", "delta_logloss"):
        v = np.array([x[k] for x in deltas])
        print(f"[5-block] {k}: {v.mean():+.3f} ± {v.std(ddof=1):.3f}", flush=True)

    with open(os.path.join(TAB_DIR, "e14_shortcut_delta.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(deltas[0].keys()))
        w.writeheader()
        w.writerows(deltas)

    # ---- (C) Moran's I: one-vs-rest vs ordinary encoding
    mrows, erows = [], []
    for name, path in [("F3 (whole sections)", os.path.join(CACHE_DIR, "e1_f3.npz")),
                       ("Penobscot (whole sections)", os.path.join(CACHE_DIR, "e1_pen.npz"))]:
        pred = np.load(path)["pred"]
        for k in range(5):
            b = (pred == k).astype(float)
            I, p = moran_perm_p(b, 999)
            share = float(b.mean())
            mrows.append(dict(survey=name, class_=CLASSES[k], share=round(share, 4),
                              moran_I=round(I, 4), p=round(p, 4), n=len(pred)))
            print(f"[moran] {name:26s} {CLASSES[k]:10s} share={share:.3f} "
                  f"I={I:+.3f} p={p:.3f}", flush=True)
        # Dependence of ordinary multi-class encoding on the class numbering
        base = moran_i(pred.astype(float))
        vals = [base]
        rng = np.random.default_rng(1)
        for _ in range(20):
            perm = rng.permutation(5)
            vals.append(moran_i(perm[pred].astype(float)))
        erows.append(dict(survey=name, I_natural_encoding=round(base, 4),
                          I_across_re_encodings_mean=round(float(np.mean(vals)), 4),
                          I_across_re_encodings_sd=round(float(np.std(vals, ddof=1)), 4),
                          I_min=round(float(np.min(vals)), 4),
                          I_max=round(float(np.max(vals)), 4)))
        print(f"[moran] {name} multiclass encoding: I={base:+.3f}, over 20 re-encodings "
              f"{np.mean(vals):+.3f}±{np.std(vals, ddof=1):.3f} "
              f"({np.min(vals):+.3f} to {np.max(vals):+.3f})", flush=True)

    for fn, rs in [("e14_moran_byclass.csv", mrows), ("e14_moran_encoding.csv", erows)]:
        with open(os.path.join(TAB_DIR, fn), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
    print("saved e14 tables")


if __name__ == "__main__":
    main()
