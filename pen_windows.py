# -*- coding: utf-8 -*-
"""
Penobscot labelled-window set (multi-channel version).

Builds the labelled windows (fixed seed 123) and three candidate input channels
per window:

  skel : 128x128 binary skeleton from the official pipeline, per-sample
         normalised (baseline input)
  amp  : processed amplitude section from the official pipeline (information
         discarded during skeletonization)
  dip  : cos(2theta) of the structure-tensor tangent angle in [-1,1],
         1 = horizontal, -1 = vertical

Task: three interval classes {cls5, cls6, cls7}, 600 windows each; official
split train inline 0-400 / test inline 411-460.

Cache: Input_Data/derived_cache/pen_windows.npz.
"""
import os
import sys
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CACHE_DIR, load_penobscot, skel_for_model, normalize_sample,
    PEN_TRAIN_I, PEN_TEST_I,
)

WIN_X, WIN_T = 100, 230          # Crop size from the official Strategy_1 notebook (trace x time)
PURITY = 0.55                    # At 0.60, cls6 rarely forms a dominant window; relax to 0.55 (see the manuscript)
KEEP = [5, 6, 7]
CLS2IDX = {c: i for i, c in enumerate(KEEP)}
CACHE = os.path.join(CACHE_DIR, "pen_windows.npz")


def candidates(lab):
    out = []
    for i in range(lab.shape[0]):
        lb = np.asarray(lab[i])
        for t0 in range(0, lb.shape[1] - WIN_T + 1, 40):
            for x0 in range(0, lb.shape[0] - WIN_X + 1, 60):
                sub = lb[x0:x0 + WIN_X, t0:t0 + WIN_T]
                u, c = np.unique(sub, return_counts=True)
                dom, pur = int(u[np.argmax(c)]), c.max() / sub.size
                if dom in CLS2IDX and pur >= PURITY:
                    out.append((i, x0, t0, CLS2IDX[dom], pur))
    return out


def dip_channel(proc):
    f = ndi.gaussian_filter(proc.astype(np.float64), 1.0)
    gy, gx = np.gradient(f)
    Jxx = ndi.gaussian_filter(gx * gx, 2.0)
    Jyy = ndi.gaussian_filter(gy * gy, 2.0)
    Jxy = ndi.gaussian_filter(gx * gy, 2.0)
    theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    theta_t = theta_g + np.pi / 2
    return np.cos(2 * theta_t).astype(np.float32)


def build(force=False):
    if os.path.exists(CACHE) and not force:
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    seis, lab = load_penobscot()
    cands = candidates(lab)
    rng = np.random.default_rng(123)
    sel = []
    for k in range(len(KEEP)):
        pool = sorted([c for c in cands if c[3] == k])
        rng.shuffle(pool)
        per, take = {}, 0
        for c in pool:
            if take >= 600:
                break
            if per.get(c[0], 0) >= 3:
                continue
            per[c[0]] = per.get(c[0], 0) + 1
            sel.append(c)
            take += 1
    sel.sort()
    print(f"[windows] {len(sel)} selected, dist="
          f"{np.bincount([c[3] for c in sel], minlength=3).tolist()}", flush=True)

    S, A, D, Y, I, X0, T0 = [], [], [], [], [], [], []
    for n, (i, x0, t0, k, _) in enumerate(sel):
        win = np.asarray(seis[i], dtype=np.float64)[x0:x0 + WIN_X, t0:t0 + WIN_T]
        sk, proc = skel_for_model(win)          # (time=128, trace=128) model input convention
        S.append(normalize_sample(sk).astype(np.float16))
        A.append(normalize_sample(proc).astype(np.float16))
        D.append(dip_channel(proc))
        Y.append(k)
        I.append(i)
        X0.append(x0)
        T0.append(t0)
        if (n + 1) % 300 == 0:
            print(f"  {n+1}/{len(sel)}", flush=True)
    out = dict(skel=np.stack(S), amp=np.stack(A), dip=np.stack(D),
               y=np.array(Y, np.int64), iid=np.array(I),
               x0=np.array(X0), t0=np.array(T0))
    np.savez_compressed(CACHE, **out)
    return out


def split_idx(iid):
    tr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
    te = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
    return tr, te


if __name__ == "__main__":
    d = build(force=True)
    tr, te = split_idx(d["iid"])
    print("train", len(tr), "test", len(te),
          "class dist test", np.bincount(d["y"][te], minlength=3).tolist())
    print("density skel", float(d["skel"].mean() > 0.5))
