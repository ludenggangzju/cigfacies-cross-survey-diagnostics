# -*- coding: utf-8 -*-
"""
E10 - Closed-loop experiment: can field skeletons added to training break the
single-class collapse?

Field windows have no cigFacies facies labels, so geometry-prototype labels are
used: compute the same 6-D geometry features as E9d on 200 .dat skeletons per
source class, then assign each field window the nearest class centroid in
z-score space. This teaches the model a geometry->class mapping and tests
whether the output becomes multi-class and follows geometry.

Configurations (ResNet-18, 20 epochs, same protocol as E8c):
  base     cigFacies natural (parallel 800, 500 per other class)
  mix      base + 400 field crops per survey (prototype labels)
  holdout  base + F3/Penobscot crops only; Parihaka stays zero-shot

Outputs: Model_Weights/tables/e10_closedloop.csv; Input_Data/derived_cache/e10_*.npz.
"""
import os
import sys
import csv
import time
import random
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, CLASSES, DATA_ROOT, CLASS_DIRS, CB, set_threads,
    load_f3, load_penobscot, skeletonize_section, normalize_sample,
    predict_proba, basic_metrics,
)
from e2_skeleton_stats import stats_of  # noqa: E402  (6-D geometry features, same source as E9d)
from e8c_data_side import augment, make_net, load_sample  # noqa: E402

EPOCHS = 20
BS = 32
LR = 0.01
VAL_RATIO = 0.2
SEED = 42
WIN_X, WIN_T = 100, 230        # Crop protocol (trace, time), as in E8c
N_TRAIN_PER_SURVEY = 400
N_EVAL_PER_SURVEY = 200        # Disjoint from the training windows
N_PROTO_PER_CLASS = 200
SEED_PROTO = 7
SKEL_SEED = 5                  # Section sampling
CAND_PER_SURVEY = 640          # Number of candidate windows (400 train + 200 eval + spare)

GEOM = ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac", "coherence"]
PAR_PHASES = {1: "MudstoneA", 2: "MTD", 3: "MudstoneB", 4: "SlopeValley", 5: "Canyon"}


# --------------------------------------------------------------- Source-domain data
def build_source_items(per_class, seed=SEED):
    rng = random.Random(seed)
    train, val = [], []
    for ci, cls in enumerate(CLASSES):
        d = os.path.join(DATA_ROOT, CLASS_DIRS[cls])
        files = sorted([f for f in os.listdir(d) if f.endswith(".dat")],
                       key=lambda n: int(os.path.splitext(n)[0]))
        rng.shuffle(files)
        files = files[:per_class[cls]]
        n_val = int(len(files) * VAL_RATIO)
        val += [(os.path.join(d, f), ci) for f in files[:n_val]]
        train += [(os.path.join(d, f), ci) for f in files[n_val:]]
    rng.shuffle(train)
    return train, val


# --------------------------------------------------------- Field crops and skeletons
def _sections_iter():
    """Yields (survey, iline, section_in_(trace,time)) - 90 sections each for F3/Penobscot and 90 for Parihaka."""
    f3, _ = load_f3()
    pen, _ = load_penobscot()
    par = np.load(os.path.join(CB, "Parihaka", "parihaka_seismic.npy"), mmap_mode="r")
    rng = np.random.default_rng(SKEL_SEED)
    for name, seis in [("F3", f3), ("Penobscot", pen), ("Parihaka", par)]:
        n = seis.shape[0]
        idx = np.sort(rng.choice(n, 90, replace=False))
        for i in idx:
            sec = np.asarray(seis[int(i)], dtype=np.float64)   # vol[i] is already (trace, time)
            yield name, int(i), sec             # sec: (trace, time)


def build_field_crops():
    """Sample CAND_PER_SURVEY windows per survey -> 128x128 skeletons + geometry features, cached as npz. Window records (survey, iline, x0, t0): x0 along trace, t0 along time (matching the crop)."""
    cache = os.path.join(CACHE_DIR, "e10_field_crops.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        out = {}
        for n in ["F3", "Penobscot", "Parihaka"]:
            out[n] = dict(train=d[f"{n}_train"], eval=d[f"{n}_eval"],
                          feats_train=d[f"{n}_ftr"], feats_eval=d[f"{n}_fev"],
                          keys_train=d[f"{n}_ktr"].tolist(),
                          keys_eval=d[f"{n}_kev"].tolist())
        print("  [cache] field crops loaded", flush=True)
        return out

    rng = np.random.default_rng(11)
    t00 = time.time()
    keys = {n: [] for n in ["F3", "Penobscot", "Parihaka"]}
    skels = {n: [] for n in ["F3", "Penobscot", "Parihaka"]}
    for name, iline, sec in _sections_iter():
        H, W = sec.shape                        # (trace, time)
        if H < WIN_X or W < WIN_T:
            continue
        for _ in range(CAND_PER_SURVEY // 90 + 1):
            x0 = int(rng.integers(0, H - WIN_X + 1))
            t0 = int(rng.integers(0, W - WIN_T + 1))
            key = (name, iline, x0, t0)
            if key in keys[name]:
                continue
            sk_t, _ = skeletonize_section(sec[x0:x0 + WIN_X, t0:t0 + WIN_T])
            w = sk_t.T.astype(np.uint8)         # -> (time, trace) 128x128
            if w.sum() < 30:
                continue
            keys[name].append(key)
            skels[name].append(w)
            if len(skels[name]) >= CAND_PER_SURVEY:
                break
        done = all(len(v) >= CAND_PER_SURVEY for v in skels.values())
        if iline % 15 == 0 or done:
            print(f"  [skel] {name} iline={iline} n={len(skels[name])} "
                  f"({time.time()-t00:.0f}s)", flush=True)
        if done:
            break

    out = {}
    for n in skels:
        arr = np.stack(skels[n]).astype(np.uint8)
        assert len(arr) >= N_TRAIN_PER_SURVEY + N_EVAL_PER_SURVEY, f"{n}: {len(arr)}"
        feats = np.array([[stats_of(w)[kk] for kk in GEOM] for w in arr])
        tr_idx = np.arange(N_TRAIN_PER_SURVEY)
        ev_idx = np.arange(N_TRAIN_PER_SURVEY, N_TRAIN_PER_SURVEY + N_EVAL_PER_SURVEY)
        out[n] = dict(train=arr[tr_idx], eval=arr[ev_idx],
                      feats_train=feats[tr_idx], feats_eval=feats[ev_idx],
                      keys_train=[keys[n][i] for i in tr_idx],
                      keys_eval=[keys[n][i] for i in ev_idx])
        print(f"  [crops] {n}: train={len(tr_idx)} eval={len(ev_idx)}", flush=True)

    np.savez_compressed(cache,
                        **{f"{n}_train": out[n]["train"] for n in out},
                        **{f"{n}_eval": out[n]["eval"] for n in out},
                        **{f"{n}_ftr": out[n]["feats_train"] for n in out},
                        **{f"{n}_fev": out[n]["feats_eval"] for n in out},
                        **{f"{n}_ktr": np.array(out[n]["keys_train"], dtype=object) for n in out},
                        **{f"{n}_kev": np.array(out[n]["keys_eval"], dtype=object) for n in out})
    print(f"  [cache] saved ({time.time()-t00:.0f}s)", flush=True)
    return out


# ------------------------------------------------------------- Prototype labelling
def build_prototypes(seed=SEED_PROTO):
    """200 .dat samples per source class -> centroids of 6-D geometry features + pooled std -> centroids in z-space."""
    cache = os.path.join(CACHE_DIR, "e10_protos.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["cent"], d["mu"], d["sd"]
    rng = random.Random(seed)
    cent = np.zeros((5, len(GEOM)))
    pool = []
    for ci, cls in enumerate(CLASSES):
        d = os.path.join(DATA_ROOT, CLASS_DIRS[cls])
        files = sorted([f for f in os.listdir(d) if f.endswith(".dat")],
                       key=lambda n: int(os.path.splitext(n)[0]))
        rng.shuffle(files)
        files = files[:N_PROTO_PER_CLASS]
        fs = []
        for f in files:
            s = np.fromfile(os.path.join(d, f), dtype=np.int32).reshape(128, 128).T
            fs.append([stats_of((s > 0).astype(np.uint8))[k] for k in GEOM])
        cent[ci] = np.mean(fs, axis=0)
        pool += fs
        print(f"  [proto] {cls:9s} n={len(fs)}  " +
              " ".join(f"{GEOM[j]}={cent[ci,j]:.3f}" for j in [0, 4]), flush=True)
    pool = np.array(pool)
    mu, sd = pool.mean(0), pool.std(0) + 1e-9
    centz = (cent - mu) / sd
    np.savez(cache, cent=centz, mu=mu, sd=sd)
    return centz, mu, sd


def proto_label(feat, centz, mu, sd):
    z = (np.asarray(feat, dtype=float) - mu) / sd
    return int(np.argmin(((centz - z) ** 2).sum(1)))


# ----------------------------------------------------------------- Training
def train_config(name, source_train, field, Xv, yv):
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    Xs = np.stack([load_sample(p) for p, _ in source_train])
    ys = np.array([y for _, y in source_train], dtype=np.int64)

    if field:
        Xf = np.stack([x for x, _ in field])
        yf = np.array([y for _, y in field], dtype=np.int64)
        Xtr = np.concatenate([Xs, Xf]); ytr = np.concatenate([ys, yf])
        perm = np.random.default_rng(SEED).permutation(len(Xtr))
        Xtr, ytr = Xtr[perm], ytr[perm]
    else:
        Xtr, ytr = Xs, ys

    net = make_net()
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.CrossEntropyLoss()
    xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        pm = torch.randperm(len(xt))
        tot = 0.0
        for s in range(0, len(xt), BS):
            b = pm[s:s + BS]
            xb = augment(xt[b])
            opt.zero_grad()
            loss = lossf(net(xb), yt[b])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        sched.step()
        if (ep + 1) % 5 == 0:
            net.eval()
            pr = predict_proba(net, Xv)
            oa, bacc, _ = basic_metrics(pr.argmax(1), yv)
            print(f"  [{name}] ep{ep+1:2d}/{EPOCHS} loss={tot/len(xt):.3f} "
                  f"srcValOA={oa:.3f} srcValbAcc={bacc:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    return net


# ----------------------------------------------------------------- Evaluation
def eval_net(net, crops, name, centz, mu, sd, par_lab=None):
    X = np.stack([normalize_sample(w)[None] for w in crops["eval"]])
    P = predict_proba(net, X)
    pred = P.argmax(1)
    dist = np.bincount(pred, minlength=5) / len(pred)
    proto = np.array([proto_label(g, centz, mu, sd) for g in crops["feats_eval"]])
    agree = float((pred == proto).mean())
    ent = float(-(P * np.log(P + 1e-12)).sum(1).mean())
    row = dict(domain=name, n=len(pred),
               top=CLASSES[int(dist.argmax())], topfrac=round(float(dist.max()), 3),
               ncls=int((dist > 0.02).sum()),
               parallel=round(float(dist[0]), 3), chaotic=round(float(dist[4]), 3),
               fill=round(float(dist[2]), 3),
               pred_entropy=round(ent, 3), proto_agree=round(agree, 3))
    if par_lab is not None and name == "Parihaka":
        m = par_lab == 5
        if m.sum() >= 10:
            dc = np.bincount(pred[m], minlength=5) / m.sum()
            row["canyon_fill"] = round(float(dc[2]), 3)
            row["canyon_n"] = int(m.sum())
    return row, P, proto


def save_state(net, cname):
    """torch 1.13 PyTorchFileWriter cannot save directly to a non-ASCII path; write via a buffer."""
    import io
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    with open(os.path.join(CACHE_DIR, f"e10_{cname}.pt"), "wb") as f:
        f.write(buf.getvalue())


def main():
    set_threads()
    torch.set_num_threads(8)
    print("[1/4] Field skeleton crop cache", flush=True)
    crops = build_field_crops()

    print("[2/4] Geometric prototypes", flush=True)
    centz, mu, sd = build_prototypes()
    for n in crops:
        ytr = np.array([proto_label(g, centz, mu, sd) for g in crops[n]["feats_train"]])
        crops[n]["ytrain_proto"] = ytr
        cnt = np.bincount(ytr, minlength=5)
        print(f"  {n:10s} train proto dist: " +
              " ".join(f"{c[:3]}={v}" for c, v in zip(CLASSES, cnt)), flush=True)

    # Dominant facies of Parihaka eval windows (canyon semantics check)
    par_lab = None
    try:
        lab = np.load(os.path.join(CB, "Parihaka", "parihaka_labels.npy"), mmap_mode="r")
        pl = []
        for (nm, ii, x0, t0) in crops["Parihaka"]["keys_eval"]:
            lc = np.asarray(lab[ii, x0:x0 + WIN_X, t0:t0 + WIN_T])   # (trace, time)
            v = lc[lc > 0]
            if v.size < 0.5 * lc.size:
                pl.append(-1)
            else:
                fr = np.bincount(v, minlength=6)
                fr[0] = 0
                pl.append(int(fr.argmax()))
        par_lab = np.where(np.array(pl) >= 1, pl, -1)
        print(f"  [Parihaka eval] valid dominant-facies windows {int((par_lab > 0).sum())}/{len(pl)}", flush=True)
        cnt = np.bincount(np.clip(par_lab, 0, 5), minlength=6)
        print("   dist:", {PAR_PHASES.get(k, "none"): int(v)
                           for k, v in enumerate(cnt) if v}, flush=True)
    except Exception as e:
        print(f"  [warn] Parihaka labels unavailable: {e}", flush=True)

    print("[3/4] Training three configurations", flush=True)
    src_natural = {"parallel": 800, "clinoform": 500, "fill": 500,
                   "hummocky": 500, "chaotic": 500}
    src_train, src_val = build_source_items(src_natural, SEED)
    Xv = np.stack([load_sample(p) for p, _ in src_val])
    yv = np.array([y for _, y in src_val], dtype=np.int64)

    def field_items(names):
        return [(normalize_sample(w)[None], int(y))
                for n in names
                for w, y in zip(crops[n]["train"], crops[n]["ytrain_proto"])]

    configs = {
        "base": [],
        "mix": field_items(["F3", "Penobscot", "Parihaka"]),
        "holdout": field_items(["F3", "Penobscot"]),
    }
    rows = []
    for cname, fld in configs.items():
        print(f"[train] {cname}  n_source={len(src_train)} n_field={len(fld)}", flush=True)
        net = train_config(cname, src_train, fld, Xv, yv)
        save_state(net, cname)

        net.eval()
        pr = predict_proba(net, Xv)
        oa, bacc, _ = basic_metrics(pr.argmax(1), yv)
        print(f"[eval] {cname}  srcOA={oa:.3f} srcbAcc={bacc:.3f}", flush=True)
        saved_P = []
        for dom in ["F3", "Penobscot", "Parihaka"]:
            row, P, _ = eval_net(net, crops[dom], dom, centz, mu, sd, par_lab)
            saved_P.append((dom, P))
            row["config"] = cname
            row["src_OA"] = round(oa, 4); row["src_bAcc"] = round(bacc, 4)
            try:
                from sklearn.linear_model import LinearRegression
                from sklearn.model_selection import KFold, cross_val_score
                r2 = cross_val_score(LinearRegression(), crops[dom]["feats_eval"], P[:, 0],
                                     cv=KFold(5, shuffle=True, random_state=0),
                                     scoring="r2").mean()
                row["geomR2_pp"] = round(float(r2), 3)
            except Exception as e:
                print(f"    [warn] sklearn: {e}", flush=True)
            rows.append(row)
            print("   " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        np.savez(os.path.join(CACHE_DIR, f"e10_eval_{cname}.npz"),
                 **{f"P_{d}": P for d, P in saved_P})
        fns = ["config", "domain", "src_OA", "src_bAcc", "top", "topfrac", "ncls",
               "parallel", "chaotic", "fill", "pred_entropy", "proto_agree",
               "canyon_fill", "canyon_n", "geomR2_pp"]
        with open(os.path.join(TAB_DIR, "e10_closedloop.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fns, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)

    print("\n[summary]", flush=True)
    for r in rows:
        print(f"  {r['config']:8s} {r['domain']:10s} top={r['top']:9s} {r['topfrac']:.2f} "
              f"ncls={r['ncls']} H={r['pred_entropy']:.2f} agree={r['proto_agree']:.2f} "
              f"fill={r['fill']:.2f} geomR2={r.get('geomR2_pp','-')}", flush=True)


if __name__ == "__main__":
    main()
