# -*- coding: utf-8 -*-
"""
E6b - From-scratch upper bound on the depth-balanced continuity task.

E6 found frozen cigFacies features at chance level on this task. Trains the same
small CNN (SmallCNN from E4) from scratch on skeleton vs amplitude inputs. The
label is defined by adjacent-trace continuity in the amplitude domain, so this
comparison quantifies how much continuity information skeletonization retains.

Output: Model_Weights/tables/e6_scratch.csv.
"""
import os
import sys
import csv
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TAB_DIR, set_threads, basic_metrics, PEN_TRAIN_I, PEN_TEST_I  # noqa: E402
from e6_continuity import build, stack  # noqa: E402
from e4_representation import SmallCNN  # noqa: E402


def main():
    set_threads()
    d = build()
    y, iid = d["y"], d["iid"]
    itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
    ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
    print(f"[data] train={len(itr)} test={len(ite)}", flush=True)

    rows = []
    for mode in ["skel", "amp", "skel_amp"]:
        X = stack(d, mode)
        for seed in [0, 1]:
            torch.manual_seed(seed)
            net = SmallCNN(X.shape[1], n_cls=2)
            opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
            lossf = torch.nn.CrossEntropyLoss()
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
            rows.append(dict(mode=mode, seed=seed, OA=round(oa, 4), bAcc=round(bacc, 4)))
            print(f"[scratch] {mode:9s} seed={seed} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

    with open(os.path.join(TAB_DIR, "e6_scratch.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "seed", "OA", "bAcc"])
        w.writeheader(); w.writerows(rows)
    print("[done]")


if __name__ == "__main__":
    main()
