# -*- coding: utf-8 -*-
"""
E13 - Sampling-density sensitivity: how much of the geometry fingerprint is a
sampling fingerprint?

The Parihaka mirror is 4x downsampled along inline, and trace spacing differs
across the three surveys. Tests whether skeleton geometry statistics (density,
connected components, fragmentation, orientation resultant, horizontal
fraction, coherence) depend on these sampling conditions.

(A) Trace decimation: 150 paired sections per survey, decimate k = 1/2/4 along
    the trace axis, then run the full official pipeline.
(B) Zero-shot output vs k under the standard 100x230 crop protocol.
(C) Parihaka inline null control: recompute statistics with inline steps 1/2/4.

Outputs: Model_Weights/tables/e13_sampling_stats.csv,
         e13_sampling_zeroshot.csv, e13_inline_null.csv;
         Input_Data/derived_cache/e13_sampling.npz;
         Model_Weights/figures/fig_sampling_density.*.
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, FIG_DIR, CLASSES, set_threads, make_model,
    predict_proba, skel_for_model, normalize_sample, load_f3, load_penobscot, entropy_norm,
)
from e2_skeleton_stats import stats_of  # noqa: E402

PAR_DIR = os.path.join(CB, "Parihaka")
N_SEC = 150
KS = (1, 2, 4)
RNG = np.random.default_rng(101)
METRICS = ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac", "coherence"]


def load_parihaka():
    return (np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r"),
            np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r"))


def sections_of(name):
    """Returns (vol, index array). The first axis of a section is trace (crossline), the second is time/depth."""
    if name == "F3":
        vol, _ = load_f3()
    elif name == "Penobscot":
        vol, _ = load_penobscot()
    else:
        vol, _ = load_parihaka()
    idx = np.sort(RNG.choice(vol.shape[0], N_SEC, replace=False))
    return vol, idx


def main():
    set_threads()
    model = make_model(1)
    stats_rows, zs_rows, null_rows = [], [], []
    store = {}

    for dom in ("F3", "Penobscot", "Parihaka"):
        vol, idx = sections_of(dom)
        per_k = {}
        for k in KS:
            rec = {m: [] for m in METRICS}
            for n, i in enumerate(idx):
                sec = np.asarray(vol[i])[::k, :]          # Decimate the trace axis only
                sk, _ = skel_for_model(sec)
                rec_ = stats_of(sk)
                for m in METRICS:
                    rec[m].append(rec_[m])
                if (n + 1) % 50 == 0:
                    print(f"  {dom} k={k} {n+1}/{len(idx)}", flush=True)
            per_k[k] = {m: np.array(v, float) for m, v in rec.items()}
            for m in METRICS:
                v = per_k[k][m]
                stats_rows.append(dict(domain=dom, k=k, metric=m,
                                       mean=round(float(np.nanmean(v)), 4),
                                       std=round(float(np.nanstd(v)), 4),
                                       p50=round(float(np.nanpercentile(v, 50)), 4)))
        for m in METRICS:
            store[f"{dom}__{m}__k1"] = per_k[1][m]
            store[f"{dom}__{m}__k4"] = per_k[4][m]
            store[f"{dom}__{m}__d"] = per_k[4][m] - per_k[1][m]

    # ---- (B) Effect of lateral decimation on zero-shot output under the standard 100x230 crop protocol
    crops = {}
    for dom in ("F3", "Penobscot", "Parihaka"):
        vol, idx = sections_of(dom)
        rngc = np.random.default_rng(202)
        wins = []
        for i in idx:
            sec = np.asarray(vol[i])
            for _ in range(2):
                x0 = int(rngc.integers(0, sec.shape[0] - 100 + 1))
                t0 = int(rngc.integers(0, sec.shape[1] - 230 + 1))
                wins.append(sec[x0:x0 + 100, t0:t0 + 230])
        crops[dom] = wins
        for k in KS:
            P = predict_proba(model, np.stack([normalize_sample(skel_for_model(w[::k, :])[0])
                                               for w in wins]).astype(np.float32))
            top = P.argmax(1)
            cnt = np.bincount(top, minlength=5)
            zs_rows.append(dict(domain=dom, k=k, n=len(wins),
                                top1=CLASSES[int(cnt.argmax())],
                                top1_share=round(float(cnt.max() / len(top)), 4),
                                classes_gt1pct=int((cnt / len(top) > 0.01).sum()),
                                mean_conf=round(float(P.max(1).mean()), 4),
                                entropy=round(float(entropy_norm(P)), 4),
                                parallel_share=round(float((top == 0).mean()), 4),
                                clinoform_share=round(float((top == 1).mean()), 4),
                                fill_share=round(float((top == 2).mean()), 4),
                                hummocky_share=round(float((top == 3).mean()), 4),
                                chaotic_share=round(float((top == 4).mean()), 4)))
            print(f"  zs {dom} k={k} -> {zs_rows[-1]}", flush=True)

    # (C) Parihaka inline null control
    vol, idx = sections_of("Parihaka")
    for step in (1, 2, 4):
        sub = idx[::step][:50]
        rec = {m: [] for m in METRICS}
        for i in sub:
            sk, _ = skel_for_model(np.asarray(vol[i]))
            r = stats_of(sk)
            for m in METRICS:
                rec[m].append(r[m])
        for m in METRICS:
            null_rows.append(dict(step=step, n=len(sub), metric=m,
                                  mean=round(float(np.nanmean(rec[m])), 4),
                                  std=round(float(np.nanstd(rec[m])), 4)))

    with open(os.path.join(TAB_DIR, "e13_sampling_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "k", "metric", "mean", "std", "p50"])
        w.writeheader(); w.writerows(stats_rows)
    with open(os.path.join(TAB_DIR, "e13_sampling_zeroshot.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zs_rows[0].keys()))
        w.writeheader(); w.writerows(zs_rows)
    with open(os.path.join(TAB_DIR, "e13_inline_null.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "n", "metric", "mean", "std"])
        w.writeheader(); w.writerows(null_rows)
    np.savez_compressed(os.path.join(CACHE_DIR, "e13_sampling.npz"), **store)
    print("[saved] e13 tables")

    for r in stats_rows:
        print(r)
    for r in zs_rows:
        print(r)
    for r in null_rows:
        print(r)


if __name__ == "__main__":
    main()
