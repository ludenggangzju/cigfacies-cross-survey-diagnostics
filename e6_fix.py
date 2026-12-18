# -*- coding: utf-8 -*-
"""Re-run the E6 skel_amp few-shot fine-tuning (fixing an fc-reuse bug) and merge the result into e6_continuity_ft.csv."""
import os
import sys
import json
import csv
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (TAB_DIR, set_threads, make_model, predict_proba,
                    basic_metrics, inflate_conv1, PEN_TRAIN_I, PEN_TEST_I)
from e6_continuity import build, stack, N_FT, SEEDS


def main():
    set_threads()
    d = build()
    y, iid = d["y"], d["iid"]
    itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
    ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
    base_state = torch.load((os.environ.get("CIG_WEIGHTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model_Weights", "weights", "best_model.pt")),
                            map_location="cpu", weights_only=False)
    X = stack(d, "skel_amp")          # (N, 2, 128, 128)
    rows = []
    for n in N_FT:
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            take = []
            for k in (0, 1):
                pk = itr[y[itr] == k]
                take += list(rng.choice(pk, min(n // 2, len(pk)), replace=False))
            net = make_model(1)
            net.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
            net.load_state_dict(inflate_conv1(base_state, 2), strict=True)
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
            rows.append(dict(mode="skel_amp", n_ch=2, n_shot=n, seed=seed,
                             OA=round(oa, 4), bAcc=round(bacc, 4)))
            print(f"[ft N={n:3d} seed={seed}] skel_amp  OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

    old = json.load(open("e6_ft_partial.json", encoding="utf-8"))
    allrows = old + rows
    with open(os.path.join(TAB_DIR, "e6_continuity_ft.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "n_ch", "n_shot", "seed", "OA", "bAcc"])
        w.writeheader(); w.writerows(allrows)
    print("[saved] e6_continuity_ft.csv,", len(allrows), "rows")


if __name__ == "__main__":
    main()
