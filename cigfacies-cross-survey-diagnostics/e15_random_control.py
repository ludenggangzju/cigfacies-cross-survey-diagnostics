# -*- coding: utf-8 -*-
"""
E15 - Matched random-initialisation control (same target windows, multiple seeds).

Feeds the same windows to the reproduced cigFacies weights and to five
independently initialised networks of the same architecture (seeds 0-4).
Windows: standard protocol P (100 traces x 230 samples), 300 random crops per
survey; exactly the same windows for all three target surveys and the source
validation set.

Output: Model_Weights/tables/e15_random_control.csv.
"""
import os
import sys
import csv
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, CLASSES, set_threads, make_model, build_model,
    predict_proba, normalize_sample, skel_for_model, entropy_norm,
    load_source_valid, load_f3, load_penobscot,
)

CROP_TR, CROP_T = 100, 230
N_CROPS = 300
SEEDS = [0, 1, 2, 3, 4]
RNG = np.random.default_rng(2026)


def crops_of(vol, n=N_CROPS, rng=RNG):
    idx = rng.choice(vol.shape[0], min(n, vol.shape[0]), replace=False)
    out = []
    for i in idx:
        sec = np.asarray(vol[int(i)], dtype=np.float64)
        x0 = rng.integers(0, sec.shape[0] - CROP_TR + 1)
        t0 = rng.integers(0, sec.shape[1] - CROP_T + 1)
        sk, _ = skel_for_model(sec[x0:x0 + CROP_TR, t0:t0 + CROP_T])
        out.append(normalize_sample(sk))
    return np.stack(out)


def random_model(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_model("resnet50").eval()


def describe(P):
    pred = P.argmax(1)
    cnt = np.bincount(pred, minlength=5)
    return dict(top1=CLASSES[int(cnt.argmax())],
                share=float(cnt.max() / len(pred)),
                n_classes=int((cnt / len(pred) > 0.01).sum()),
                conf=float(P.max(1).mean()),
                conf_gt99=float((P.max(1) > 0.99).mean()),
                entropy=float(entropy_norm(P)))


def main():
    set_threads()
    print("[load] volumes", flush=True)
    f3, _ = load_f3()
    pen, _ = load_penobscot()
    par = np.load(os.path.join(os.path.dirname(CACHE_DIR), "field", "Parihaka",
                               "parihaka_seismic.npy"), mmap_mode="r")
    Xs, _ = load_source_valid()

    sets = {"cigFacies source validation": Xs.astype(np.float32)}
    for nm, vol in [("F3", f3), ("Penobscot", pen), ("Parihaka", par)]:
        t = time.time()
        sets[nm] = crops_of(vol)
        print(f"[crops] {nm} {sets[nm].shape} ({time.time()-t:.0f}s)", flush=True)

    rows = []
    trained = make_model(1)
    rmodels = [random_model(s) for s in SEEDS]

    for nm, X in sets.items():
        P = predict_proba(trained, X)
        d = describe(P)
        d.update(domain=nm, model="trained (cigFacies weights)", n=len(X))
        rows.append(d)
        print(f"[trained] {nm:32s} {d['top1']} {d['share']:.3f} "
              f"conf={d['conf']:.3f} H={d['entropy']:.3f}", flush=True)
        confs, shares, tops = [], [], []
        for s, m in zip(SEEDS, rmodels):
            Pr = predict_proba(m, X)
            dr = describe(Pr)
            confs.append(dr["conf"]); shares.append(dr["share"]); tops.append(dr["top1"])
            rows.append(dict(domain=nm, model=f"random-init s{s}", n=len(X), **dr))
            print(f"[random s{s}] {nm:32s} {dr['top1']} {dr['share']:.3f} "
                  f"conf={dr['conf']:.3f} H={dr['entropy']:.3f}", flush=True)
        rows.append(dict(domain=nm, model="random-init mean (5 seeds)", n=len(X),
                         top1="/".join(sorted(set(tops))),
                         share=round(float(np.mean(shares)), 4),
                         n_classes="",
                         conf=round(float(np.mean(confs)), 4),
                         conf_gt99="", entropy=""))

    with open(os.path.join(TAB_DIR, "e15_random_control.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "model", "n", "top1", "share",
                                          "n_classes", "conf", "conf_gt99", "entropy"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})
    print("[saved] e15_random_control.csv")


if __name__ == "__main__":
    main()
