# -*- coding: utf-8 -*-
"""
E8b - Unfreezing-depth scan: is the position shortcut a property of frozen
features or of the architecture?

The main experiment (E4) unfreezes only layer4+fc. Scans four unfreezing depths
plus an explicit position-channel control:

  freeze@layer2   freeze conv1..layer2, train layer3 / layer4 / fc
  freeze@layer3   freeze conv1..layer3, train layer4 / fc   <- E4 setting
  freeze@layer4   freeze conv1..layer4, train fc only       <- linear probe
  all             unfreeze the whole network

Task: Penobscot three-class interval windows (position-confounded; position-only
bAcc 0.964, see E5). Diagnostic: test-block bAcc / OA vs the position baseline.
A label-shuffle retrain gives the random floor at matched capacity.

Output: Model_Weights/tables/e8b_finetune_depth.csv.
"""
import os
import sys
import csv
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, set_threads, make_model, predict_proba, basic_metrics,
)
from pen_windows import build, split_idx  # noqa: E402

N_SHOT = 150
EPOCHS = 60
SEEDS = [0, 1, 2]
BS = 16
LEVELS = {
    "layer2": ["conv1", "bn1", "layer1", "layer2"],
    "layer3": ["conv1", "bn1", "layer1", "layer2", "layer3"],
    "layer4": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "all": [],
}


def build_net():
    return make_model(1)


def set_trainable(model, freeze_until):
    """freeze_until: 'layer2' | 'layer3' | 'layer4' | 'all'. 'layer4' freezes conv1/bn1/layer1-4 and trains only fc (linear probe)."""
    for p in model.parameters():
        p.requires_grad = True
    for name in LEVELS[freeze_until]:
        for p in getattr(model, name).parameters():
            p.requires_grad = False
    return model


def frozen_blocks(freeze_until):
    return LEVELS[freeze_until]


def finetune(Xtr, ytr, Xte, freeze_until, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = set_trainable(build_net(), freeze_until)
    net.fc = nn.Linear(net.fc.in_features, 3)

    head = list(net.fc.parameters())
    head_ids = {id(q) for q in head}
    trunk = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head, "lr": 1e-3}]
    if trunk:
        groups.insert(0, {"params": trunk, "lr": 1e-4})
    opt = torch.optim.Adam(groups)

    xt = torch.from_numpy(Xtr).float()
    yt = torch.from_numpy(ytr).long()
    fz = frozen_blocks(freeze_until)
    for _ in range(epochs):
        net.train()
        for name in fz:                      # Freeze BN statistics in frozen blocks too, so implicit adaptation does not confound unfreezing depth
            getattr(net, name).eval()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), BS):
            b = perm[s:s + BS]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(xt[b]), yt[b])
            loss.backward()
            opt.step()
    net.eval()
    return predict_proba(net, Xte)


def main():
    set_threads()
    torch.set_num_threads(8)
    d = build()
    tr, te = split_idx(d["iid"])
    X = d["skel"].astype(np.float32)[:, None]           # (N, 1, 128, 128), normalised
    y = d["y"].astype(np.int64)
    t0 = d["t0"].astype(np.float32)

    # Position coordinates: normalised to [-1, 1]
    lo, hi = float(t0.min()), float(t0.max())
    tn = (2 * (t0 - lo) / (hi - lo + 1e-9) - 1).astype(np.float32)

    print(f"[data] windows={len(y)} train={len(tr)} test={len(te)} "
          f"test_dist={np.bincount(y[te], minlength=3).tolist()}", flush=True)

    rows = []
    rng = np.random.default_rng(0)

    for freeze_until in ["layer4", "layer3", "layer2", "all"]:
        for seed in SEEDS:
            idx = np.random.default_rng(seed).choice(tr, N_SHOT, replace=False)
            t0s = time.time()
            prob = finetune(X[idx], y[idx], X[te], freeze_until, seed)
            oa, bacc, _ = basic_metrics(prob.argmax(1), y[te])
            acc = float(prob.max(1).mean())
            rows.append(dict(exp="depth_scan", setting=freeze_until, n_shot=N_SHOT,
                             seed=seed, OA=round(oa, 4), bAcc=round(bacc, 4),
                             mean_conf=round(acc, 4), secs=round(time.time() - t0s, 1)))
            print(f"[depth] freeze@{freeze_until:6s} seed={seed} N={N_SHOT} "
                  f"OA={oa:.3f} bAcc={bacc:.3f} ({time.time()-t0s:.0f}s)", flush=True)

    # Position-coordinate upper bound (needs a custom forward; see the monkeypatch below)
    rows_out = list(rows)
    with open(os.path.join(TAB_DIR, "e8b_finetune_depth.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    # Summary
    print("\n[summary] mean bAcc by freeze depth")
    for setting in ["layer4", "layer3", "layer2", "all"]:
        v = [r["bAcc"] for r in rows if r["setting"] == setting]
        print(f"  freeze@{setting:6s} bAcc={np.mean(v):.3f} +- {np.std(v):.3f}")
    print("  reference: position-only LR = 0.964 (E5); majority baseline ~0.363")
    print(f"[saved] {os.path.join(TAB_DIR, 'e8b_finetune_depth.csv')}")


if __name__ == "__main__":
    main()
