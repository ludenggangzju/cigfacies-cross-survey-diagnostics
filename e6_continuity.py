# -*- coding: utf-8 -*-
"""
E6 - Depth-balanced continuity task (position-controlled).

E5 showed the interval-label task is a depth->class lookup, so this task removes
position information by design:

  * candidate windows: 100 traces x 230 time, spanning all depth bands;
  * geometry label: max shift-matched adjacent-trace cross-correlation
    (reflection continuity, independent of amplitude strength);
  * top 33% and bottom 33% of continuity within each depth band, class counts
    balanced per band -> identical t0 distributions across the two classes;
  * binary task: "continuous parallel reflections" vs "discontinuous/broken".

Compares skeleton / amplitude / skeleton+amplitude inputs with frozen-feature
probes and few-shot fine-tuning.

Outputs: Model_Weights/tables/e6_continuity_probe.csv, e6_continuity_ft.csv;
         Input_Data/derived_cache/e6_cache.npz.
"""
import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, set_threads, make_model, predict_proba, skel_for_model,
    normalize_sample, load_penobscot, FeatureExtractor, basic_metrics,
    PEN_TRAIN_I, PEN_TEST_I,
)

WIN_X, WIN_T = 100, 230
BAND = 40                 # Depth-band width (matches the t0 step)
FRAC = 0.33
MAX_PER_INLINE = 3
PER_CLASS = 700
SEED = 17
N_FT = [25, 100, 400]
SEEDS = [0, 1, 2]


def continuity(win):
    """Adjacent-trace cross-correlation (vertical shifts +/-6 samples), averaged in
    absolute value -> continuity measure: max |corr| over shifts per pair, then mean over pairs."""
    w = win.astype(np.float64)
    w = (w - w.mean(0, keepdims=True)) / (w.std(0, keepdims=True) + 1e-9)
    T = w.shape[1]
    a = w[:, :-1]                       # Left trace of the pair (x, x+1), shape (99, T)
    b = w[:, 1:]                        # Right trace
    best = np.zeros(a.shape[0])
    for sh in range(-6, 7):
        if sh >= 0:
            c = np.abs((a[:, sh:] * b[:, sh:]).mean(1))
        else:
            c = np.abs((a[:, :sh] * b[:, :sh]).mean(1))
        best = np.maximum(best, c)
    return float(best.mean())


def build():
    cache = os.path.join(CACHE_DIR, "e6_cache.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    seis, _ = load_penobscot()
    rng = np.random.default_rng(SEED)
    inl = np.sort(rng.choice(seis.shape[0], 120, replace=False))
    cands = []                      # (inline, x0, t0, metric)
    for n, i in enumerate(inl):
        sec = np.asarray(seis[i], dtype=np.float64)
        for t0 in range(0, sec.shape[1] - WIN_T + 1, BAND):
            for x0 in range(0, sec.shape[0] - WIN_X + 1, 90):
                m = continuity(sec[x0:x0 + WIN_X, t0:t0 + WIN_T])
                cands.append((i, x0, t0, m))
        if (n + 1) % 20 == 0:
            print(f"  metric {n+1}/{len(inl)}", flush=True)
    bands = np.array([c[2] // BAND for c in cands])
    met = np.array([c[3] for c in cands])
    per, take = {}, []
    ub = np.unique(bands)
    for b in ub:                    # Highest/lowest FRAC within each depth band
        idx = np.where(bands == b)[0]
        k = int(len(idx) * FRAC)
        hi = idx[np.argsort(met[idx])[-k:]]
        lo = idx[np.argsort(met[idx])[:k]]
        for lst, lab in [(hi, 1), (lo, 0)]:
            cnt = {}
            for j in lst:
                i = cands[j][0]
                if cnt.get(i, 0) >= MAX_PER_INLINE // 2 + 1:
                    continue
                if per.get(lab, 0) >= PER_CLASS:
                    continue
                cnt[i] = cnt.get(i, 0) + 1
                per[lab] = per.get(lab, 0) + 1
                take.append((cands[j][0], cands[j][1], cands[j][2], lab))
    take.sort()
    y = np.array([t[3] for t in take])
    print(f"[select] {len(take)} windows, class dist={np.bincount(y).tolist()}", flush=True)
    S, A = [], []
    for n, (i, x0, t0, lab) in enumerate(take):
        win = np.asarray(seis[i], dtype=np.float64)[x0:x0 + WIN_X, t0:t0 + WIN_T]
        sk, proc = skel_for_model(win)
        S.append(normalize_sample(sk).astype(np.float16))
        A.append(normalize_sample(proc).astype(np.float16))
        if (n + 1) % 200 == 0:
            print(f"  skel {n+1}/{len(take)}", flush=True)
    out = dict(skel=np.stack(S), amp=np.stack(A),
               y=np.array([t[3] for t in take], np.int64),
               iid=np.array([t[0] for t in take]), t0=np.array([t[2] for t in take]),
               x0=np.array([t[1] for t in take]))
    np.savez_compressed(cache, **out)
    return out


def stack(d, mode):
    if mode == "skel":
        return d["skel"].astype(np.float32)[:, None]
    if mode == "amp":
        return d["amp"].astype(np.float32)[:, None]
    return np.stack([d["skel"].astype(np.float32), d["amp"].astype(np.float32)], axis=1)


def main():
    set_threads()
    d = build()
    y, iid = d["y"], d["iid"]
    itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
    ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
    print(f"[data] train={len(itr)} test={len(ite)} y_test={np.bincount(y[ite]).tolist()}")

    # Position-leakage check: t0/x0-only should be near 0.5
    from sklearn.linear_model import LogisticRegression as LR
    for name, F in [("t0", d["t0"][:, None].astype(float)), ("x0", d["x0"][:, None].astype(float))]:
        sc = StandardScaler().fit(F[itr])
        clf = LR(C=1.0, max_iter=1000).fit(sc.transform(F[itr]), y[itr])
        p = clf.predict(sc.transform(F[ite]))
        print(f"[leak-check] {name}-only test bAcc="
              f"{np.mean([(p[y[ite]==k]==k).mean() for k in (0,1)]):.3f}")

    probe_rows, ft_rows = [], []
    base_state = torch.load((os.environ.get("CIG_WEIGHTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model_Weights", "weights", "best_model.pt")),
                            map_location="cpu", weights_only=False)

    for mode in ["skel", "amp", "skel_amp"]:
        X = stack(d, mode)
        n_ch = X.shape[1]
        m = make_model(1)
        if n_ch > 1:
            m.conv1 = nn.Conv2d(n_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
            from common import inflate_conv1
            m.load_state_dict(inflate_conv1(base_state, n_ch), strict=True)
        else:
            m.load_state_dict(base_state, strict=True)
        fe = FeatureExtractor(m)
        F = np.concatenate([fe(torch.from_numpy(X[s:s + 32])) for s in range(0, len(X), 32)])
        fe.close()

        sc = StandardScaler().fit(F[itr])
        clf = LR(C=1.0, max_iter=3000, class_weight="balanced").fit(sc.transform(F[itr]), y[itr])
        p = clf.predict(sc.transform(F[ite]))
        oa, bacc, _ = basic_metrics(p, y[ite])
        print(f"[probe full] {mode:9s} testOA={oa:.3f} testbAcc={bacc:.3f}", flush=True)
        probe_rows.append(dict(mode=mode, n_ch=n_ch, n="full", OA=round(oa, 4), bAcc=round(bacc, 4)))

        rng = np.random.default_rng(0)
        for n in N_FT:
            vals = []
            for seed in range(5):
                take = []
                for k in (0, 1):
                    pk = itr[y[itr] == k]
                    take += list(rng.choice(pk, min(n // 2, len(pk)), replace=False))
                c2 = LR(C=1.0, max_iter=2000, class_weight="balanced")
                c2.fit(sc.transform(F[take]), y[take])
                p2 = c2.predict(sc.transform(F[ite]))
                vals.append(np.mean([(p2[y[ite] == k] == k).mean() for k in (0, 1)]))
            probe_rows.append(dict(mode=mode, n_ch=n_ch, n=n, OA="",
                                   bAcc=f"{np.mean(vals):.4f}"))
            print(f"[probe N={n:4d}] {mode:9s} bAcc={np.mean(vals):.3f}+-{np.std(vals):.3f}", flush=True)

        # Few-shot fine-tuning
        for n in N_FT:
            for seed in SEEDS:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                take = []
                for k in (0, 1):
                    pk = itr[y[itr] == k]
                    take += list(rng.choice(pk, min(n // 2, len(pk)), replace=False))
                net = make_model(1) if n_ch == 1 else m
                net.load_state_dict(base_state if n_ch == 1 else
                                    __import__("common").inflate_conv1(base_state, n_ch), strict=True)
                net.fc = nn.Linear(net.fc.in_features, 2)
                for blk in [net.conv1, net.bn1, net.layer1, net.layer2, net.layer3]:
                    for pp in blk.parameters():
                        pp.requires_grad = False
                head = list(net.fc.parameters())
                trunk = [pp for pp in net.parameters()
                         if pp.requires_grad and id(pp) not in {id(q) for q in head}]
                opt = torch.optim.Adam([{"params": trunk, "lr": 1e-4},
                                        {"params": head, "lr": 1e-3}])
                lossf = nn.CrossEntropyLoss()
                xt = torch.from_numpy(X[take]).float()
                yt = torch.from_numpy(y[take]).long()
                net.train()
                for _ in range(40):
                    perm = torch.randperm(len(xt))
                    for s in range(0, len(xt), 16):
                        b = perm[s:s + 16]
                        opt.zero_grad()
                        lossf(net(xt[b]), yt[b]).backward()
                        opt.step()
                prob = predict_proba(net, X[ite])
                oa, bacc, _ = basic_metrics(prob.argmax(1), y[ite])
                ft_rows.append(dict(mode=mode, n_ch=n_ch, n_shot=n, seed=seed,
                                    OA=round(oa, 4), bAcc=round(bacc, 4)))
                print(f"[ft N={n:3d} seed={seed}] {mode:9s} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

    for fname, rows in [("e6_continuity_probe.csv", probe_rows), ("e6_continuity_ft.csv", ft_rows)]:
        with open(os.path.join(TAB_DIR, fname), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("[done]")


if __name__ == "__main__":
    main()
