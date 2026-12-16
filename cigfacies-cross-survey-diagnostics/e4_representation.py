# -*- coding: utf-8 -*-
"""
E4 - Input-representation ablation: is skeletonization the bottleneck?

The same Penobscot labelled windows (3 interval classes, 600 per class), swapping
only the input channels under a matched label budget:

  skel      1ch  binary skeleton (baseline = cigFacies input domain)
  amp       1ch  processed amplitude section (information discarded by skeletonization)
  skel_amp  2ch  skeleton + amplitude
  skel_dip  2ch  skeleton + local dip cos(2theta)
  all       3ch  skeleton + amplitude + dip

Three readouts: (1) linear probe on frozen layer4 features + logistic regression
(with GroupKFold by inline); (2) few-shot fine-tuning of layer4+fc; (3) a small
CNN trained from scratch on all 1,200 training windows (information ceiling).

Outputs: Model_Weights/tables/e4_probe.csv, e4_finetune.csv, e4_scratch.csv.
"""
import os
import sys
import csv
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, set_threads, make_model, predict_proba, basic_metrics, FeatureExtractor,
)
from pen_windows import build, split_idx  # noqa: E402

MODES = {
    "skel": ["skel"],
    "amp": ["amp"],
    "skel_amp": ["skel", "amp"],
    "skel_dip": ["skel", "dip"],
    "all": ["skel", "amp", "dip"],
}
N_LIST = [5, 10, 25, 50, 100, 200, 400]
N_FT = [10, 50, 200]
SEEDS = [0, 1, 2]


def stack_mode(d, mode):
    chans = [d[c].astype(np.float32) for c in MODES[mode]]
    X = np.stack(chans, axis=1)          # (N, C, 128, 128)
    return X


def balanced_take(y, pool, n, rng):
    take = []
    cls = np.unique(y[pool])
    per = {int(k): n // len(cls) + (1 if i < n % len(cls) else 0)
           for i, k in enumerate(cls)}
    for k in cls:
        pk = pool[y[pool] == k]
        take += list(rng.choice(pk, min(per[int(k)], len(pk)), replace=False))
    return np.array(take)


def probe_eval(F, y, itr, ite, groups, seed=0):
    """Returns (CV bAcc on train, test bAcc, test OA)."""
    sc = StandardScaler().fit(F[itr])
    Ftr, Fte = sc.transform(F[itr]), sc.transform(F[ite])
    gkf = GroupKFold(n_splits=5)
    accs = []
    for a, b in gkf.split(Ftr, y[itr], groups[itr]):
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
        clf.fit(Ftr[a], y[itr][a])
        p = clf.predict(Ftr[b])
        yb = y[itr][b]
        accs.append(np.mean([(p[yb == k] == k).mean() for k in np.unique(yb)]))
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(Ftr, y[itr])
    pt = clf.predict(Fte)
    oa, bacc, _ = basic_metrics(pt, y[ite])
    return float(np.mean(accs)), bacc, oa


def fewshot(base_state, n_ch, Xtr_all, ytr_all, take, Xte, seed, epochs=40):
    torch.manual_seed(seed)
    model = _make_inflated(base_state, n_ch)
    model.fc = nn.Linear(model.fc.in_features, 3)
    for blk in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
        for p in blk.parameters():
            p.requires_grad = False
    head = list(model.fc.parameters())
    trunk = [p for p in model.parameters() if p.requires_grad and id(p) not in {id(q) for q in head}]
    opt = torch.optim.Adam([{"params": trunk, "lr": 1e-4}, {"params": head, "lr": 1e-3}])
    lossf = nn.CrossEntropyLoss()
    xt = torch.from_numpy(Xtr_all[take]).float()
    yt = torch.from_numpy(ytr_all[take]).long()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 16):
            b = perm[s:s + 16]
            opt.zero_grad()
            lossf(model(xt[b]), yt[b]).backward()
            opt.step()
    return predict_proba(model, Xte)


def _make_inflated(state, n_ch):
    from common import inflate_conv1
    m = make_model(1)
    m.conv1 = nn.Conv2d(n_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.load_state_dict(inflate_conv1(state, n_ch), strict=True)
    return m


class SmallCNN(nn.Module):
    def __init__(self, n_ch, n_cls=3):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(n_ch, 32), blk(32, 64), blk(64, 128), blk(128, 256),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.c = nn.Linear(256, n_cls)

    def forward(self, x):
        return self.c(self.f(x))


def main():
    set_threads()
    d = build()
    y, iid = d["y"], d["iid"]
    itr, ite = split_idx(iid)
    print(f"[data] train={len(itr)} test={len(ite)} class test={np.bincount(y[ite], minlength=3).tolist()}")

    base_state = torch.load(
        (os.environ.get("CIG_WEIGHTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model_Weights", "weights", "best_model.pt")),
        map_location="cpu", weights_only=False)

    probe_rows, ft_rows, sc_rows = [], [], []

    for mode, chans in MODES.items():
        t0 = time.time()
        X = stack_mode(d, mode)
        n_ch = X.shape[1]
        model = _make_inflated(base_state, n_ch)
        fe = FeatureExtractor(model)
        F = []
        for s in range(0, len(X), 32):
            F.append(fe(torch.from_numpy(X[s:s + 32])))
        F = np.concatenate(F)
        fe.close()
        print(f"[feat] {mode:9s} {F.shape} ({time.time()-t0:.0f}s)", flush=True)

        # (1) Full linear probe
        cvb, tb, toa = probe_eval(F, y, itr, ite, iid)
        print(f"  probe   CVbAcc={cvb:.3f} testOA={toa:.3f} testbAcc={tb:.3f}", flush=True)
        probe_rows.append(dict(mode=mode, n_ch=n_ch, n_train=len(itr),
                               cv_bAcc=round(cvb, 4), test_OA=round(toa, 4), test_bAcc=round(tb, 4)))

        # Few-shot probe curve
        for n in N_LIST:
            vals = []
            for seed in range(5):
                rng = np.random.default_rng(seed)
                take = balanced_take(y, itr, n, rng)
                sc = StandardScaler().fit(F[take])
                clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
                clf.fit(sc.transform(F[take]), y[take])
                p = clf.predict(sc.transform(F[ite]))
                b = np.mean([(p[y[ite] == k] == k).mean() for k in np.unique(y[ite])])
                vals.append(b)
            probe_rows.append(dict(mode=mode, n_ch=n_ch, n_train=n, cv_bAcc="",
                                   test_OA="", test_bAcc=f"{np.mean(vals):.4f}"))
            print(f"  probe N={n:4d} bAcc={np.mean(vals):.3f}+-{np.std(vals):.3f}", flush=True)

        # (2) Few-shot fine-tuning
        for n in N_FT:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                take = balanced_take(y, itr, n, rng)
                prob = fewshot(base_state, n_ch, X, y, take, X[ite], seed)
                oa, bacc, _ = basic_metrics(prob.argmax(1), y[ite])
                ft_rows.append(dict(mode=mode, n_ch=n_ch, n_shot=n, seed=seed,
                                    n_train=len(take), OA=round(oa, 4), bAcc=round(bacc, 4)))
                print(f"  ft N={n:3d} seed={seed} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

    # (3) From-scratch training (information ceiling; 3 representative modes x 2 seeds to bound CPU time)
    SCRATCH_MODES = ["skel", "amp", "all"]
    for mode in SCRATCH_MODES:
        X = stack_mode(d, mode)
        for seed in SEEDS[:2]:
            torch.manual_seed(seed)
            net = SmallCNN(X.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
            lossf = nn.CrossEntropyLoss()
            xt = torch.from_numpy(X[itr]).float()
            yt = torch.from_numpy(y[itr]).long()
            for ep in range(30):
                net.train()
                perm = torch.randperm(len(xt))
                for s in range(0, len(xt), 32):
                    b = perm[s:s + 32]
                    opt.zero_grad()
                    lossf(net(xt[b]), yt[b]).backward()
                    opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                p = net(torch.from_numpy(X[ite]).float()).argmax(1).numpy()
            oa, bacc, _ = basic_metrics(p, y[ite])
            sc_rows.append(dict(mode=mode, seed=seed, OA=round(oa, 4), bAcc=round(bacc, 4)))
            print(f"[scratch] {mode:9s} seed={seed} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

    for fname, rows in [("e4_probe.csv", probe_rows), ("e4_finetune.csv", ft_rows),
                        ("e4_scratch.csv", sc_rows)]:
        with open(os.path.join(TAB_DIR, fname), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("[done]")


if __name__ == "__main__":
    main()
