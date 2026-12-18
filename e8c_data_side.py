# -*- coding: utf-8 -*-
"""
E8c - Training-data ablation: what drives in-domain accuracy and cross-survey behaviour?

  natural        original class mix (parallel over-represented 1.33:1)
  balanced       equal counts per class
  small          equal counts, 40% of the data
  drop_parallel  retrain without the parallel class (five-class head retained)

Evaluates (a) source held-out validation OA / bAcc and (b) zero-shot class
distribution on 200 crops of 100x230 per survey (skeleton cache reused).
Uses ResNet-18 rather than the main ResNet-50 to bound CPU cost; the comparison
is between configurations, not against the 97.88% absolute accuracy.

Output: Model_Weights/tables/e8c_data_side.csv.
"""
import os
import sys
import csv
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, CLASSES, DATA_ROOT, CLASS_DIRS, set_threads,
    load_f3, load_penobscot, skeletonize_section, normalize_sample,
    predict_proba, basic_metrics,
)

EPOCHS = 20
BS = 32
LR = 0.01
VAL_RATIO = 0.2
SEED = 42
WIN_X, WIN_T = 100, 230
N_CROP = 200

CONFIGS = {
    "natural":        {"parallel": 800, "clinoform": 500, "fill": 500, "hummocky": 500, "chaotic": 500},
    "balanced":       {"parallel": 500, "clinoform": 500, "fill": 500, "hummocky": 500, "chaotic": 500},
    "small":          {"parallel": 200, "clinoform": 200, "fill": 200, "hummocky": 200, "chaotic": 200},
    "drop_parallel":  {"parallel": 0,   "clinoform": 500, "fill": 500, "hummocky": 500, "chaotic": 500},
}


def load_sample(path):
    s = np.fromfile(path, dtype=np.int32)
    if s.size != 128 * 128:
        raise ValueError(path)
    s = s.reshape(128, 128).T.astype(np.float32)
    sd = s.std()
    if sd > 0:
        s = (s - s.mean()) / sd
    return s[None]


def build_items(per_class, seed=SEED):
    rng = random.Random(seed)
    train, val = [], []
    for ci, cls in enumerate(CLASSES):
        d = os.path.join(DATA_ROOT, CLASS_DIRS[cls])
        files = sorted([f for f in os.listdir(d) if f.endswith(".dat")],
                       key=lambda n: int(os.path.splitext(n)[0]))
        rng.shuffle(files)
        files = files[:per_class[cls]] if per_class[cls] > 0 else []
        n_val = int(len(files) * VAL_RATIO)
        val += [(os.path.join(d, f), ci) for f in files[:n_val]]
        train += [(os.path.join(d, f), ci) for f in files[n_val:]]
    rng.shuffle(train)
    return train, val


def make_net():
    m = torchvision.models.resnet18(weights=None, num_classes=5)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return m


def augment(x):
    if random.random() < 0.5:
        x = torch.flip(x, dims=[2])
    if random.random() < 0.5:
        x = torch.roll(x, shifts=random.randint(-8, 8), dims=2)
    return x


def train_one(per_class, seed=SEED):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tr, va = build_items(per_class, seed)
    Xtr = np.stack([load_sample(p) for p, _ in tr])
    ytr = np.array([y for _, y in tr], dtype=np.int64)
    Xva = np.stack([load_sample(p) for p, _ in va])
    yva = np.array([y for _, y in va], dtype=np.int64)

    net = make_net()
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.CrossEntropyLoss()
    xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for s in range(0, len(xt), BS):
            b = perm[s:s + BS]
            xb = augment(xt[b])
            opt.zero_grad()
            loss = lossf(net(xb), yt[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        sched.step()
        if (ep + 1) % 5 == 0:
            net.eval()
            pr = predict_proba(net, Xva)
            oa, bacc, _ = basic_metrics(pr.argmax(1), yva)
            print(f"    ep{ep+1:2d}/{EPOCHS} loss={tot/len(xt):.3f} valOA={oa:.3f} "
                  f"valbAcc={bacc:.3f} ({time.time()-t0:.0f}s)", flush=True)

    net.eval()
    pr = predict_proba(net, Xva)
    oa, bacc, _ = basic_metrics(pr.argmax(1), yva)
    return net, oa, bacc, len(tr), len(va)


def get_target_skels():
    """Cache of target-survey crop skeletons (same protocol as E8a, official operator)."""
    cache = os.path.join(CACHE_DIR, "e8_target_skels.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    rng = np.random.default_rng(11)
    f3, _ = load_f3()
    pen, _ = load_penobscot()
    out = {}
    for name, seis in [("F3", f3), ("Penobscot", pen)]:
        idx = rng.choice(seis.shape[0], N_CROP, replace=True)
        arr = []
        for i in idx:
            sec = np.asarray(seis[i], dtype=np.float64)   # vol[i] is already (trace, time)
            nr, nc = sec.shape
            x0 = int(rng.integers(0, max(1, nr - WIN_X + 1)))
            t0 = int(rng.integers(0, max(1, nc - WIN_T + 1)))
            sk_trace_time, _ = skeletonize_section(sec[x0:x0 + WIN_X, t0:t0 + WIN_T])
            sk = sk_trace_time.T                       # -> (time, trace) model input convention
            arr.append(normalize_sample(sk.astype(np.float64)))
        out[name] = np.stack(arr).astype(np.float32)
        print(f"  [cache] {name} {len(arr)} skels", flush=True)
    np.savez_compressed(cache, **out)
    return out


def main():
    set_threads()
    torch.set_num_threads(8)
    targets = get_target_skels()

    rows = []
    for name, per_class in CONFIGS.items():
        print(f"[{name}] " + " ".join(f"{k[:3]}={v}" for k, v in per_class.items()), flush=True)
        net, oa, bacc, ntr, nva = train_one(per_class)
        row = dict(config=name, n_train=ntr, n_val=nva,
                   src_OA=round(oa, 4), src_bAcc=round(bacc, 4))
        for dom, X in targets.items():
            P = predict_proba(net, X)
            dist = np.bincount(P.argmax(1), minlength=5) / len(P)
            row[f"{dom}_top"] = CLASSES[int(dist.argmax())]
            row[f"{dom}_topfrac"] = round(float(dist.max()), 3)
            row[f"{dom}_parallel"] = round(float(dist[0]), 3)
            row[f"{dom}_chaotic"] = round(float(dist[4]), 3)
            row[f"{dom}_ncls"] = int((dist > 0.02).sum())
            print(f"    {dom:10s} top={row[f'{dom}_top']:9s} {dist.max():.2f} "
                  f"parallel={dist[0]:.2f} chaotic={dist[4]:.2f} used={row[f'{dom}_ncls']}", flush=True)
        rows.append(row)

        with open(os.path.join(TAB_DIR, "e8c_data_side.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("\n[summary]")
    for r in rows:
        print(f"  {r['config']:14s} n={r['n_train']:5d} srcOA={r['src_OA']:.3f} "
              f"srcbAcc={r['src_bAcc']:.3f} | Pen parallel={r['Penobscot_parallel']:.2f} "
              f"chaotic={r['Penobscot_chaotic']:.2f} | F3 chaotic={r['F3_chaotic']:.2f}")
    print(f"[saved] {os.path.join(TAB_DIR, 'e8c_data_side.csv')}")


if __name__ == "__main__":
    main()
