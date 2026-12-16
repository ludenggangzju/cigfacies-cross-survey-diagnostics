# -*- coding: utf-8 -*-
"""
E9 - Third survey (Parihaka): zero-shot, geometry and facies-conditioned prediction.

Same protocols as the first two surveys:
  (1) zero-shot collapse: 300 random crops of 100 traces x 230 time -> class
      distribution, confidence, entropy (as in E1b);
  (2) skeleton geometry: 150 whole sections -> density, cc, fragmentation,
      orientation R, horizontal fraction, coherence (as in E2);
  (3) facies-conditioned prediction: prediction distribution within crops whose
      label purity >= 0.65, per Parihaka facies belt. Parihaka labels are true
      depositional facies: MTD is semantically close to chaotic, and submarine
      canyon fill to fill, so a parallel prediction on MTD windows would
      indicate skeleton-style rather than facies-semantics matching.

Data: Input_Data/field/Parihaka/parihaka_{seismic,labels}.npy,
      shape (inline=196, crossline=590, sample=1006); the public mirror is 4x
      downsampled along inline from 782 sections; axes (inline, crossline,
      sample) -> section (crossline, sample) = (trace, time).

Outputs: Model_Weights/tables/e9_parihaka.csv, e9_parihaka_stats.csv,
         e9_parihaka_phase.csv; Input_Data/derived_cache/e9_parihaka.npz.
"""
import os
import sys
import csv
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    predict_proba, normalize_sample, skel_for_model, entropy_norm,
)
from e2_skeleton_stats import stats_of  # noqa: E402

PAR_DIR = os.path.join(CB, "Parihaka")
CROP_TR, CROP_T = 100, 230
N_ZERO = 300          # Number of zero-shot crops (same as the first two surveys)
N_GEOM = 150          # Number of sections for geometry statistics (same as E2)
N_CAND = 900          # Candidate crops for the facies-conditioned analysis (further filtered by purity)
PURITY = 0.65
MAX_PER_PHASE = 80
RNG = np.random.default_rng(23)

PHASES = {0: "Basement/Other", 1: "SlopeMudstoneA", 2: "MTD",
          3: "SlopeMudstoneB", 4: "SlopeValley", 5: "SubmarineCanyon"}


def load_parihaka():
    seis = np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
    return seis, lab


def random_crop(rng, n_tr=CROP_TR, n_t=CROP_T):
    x0 = rng.integers(0, 590 - n_tr + 1)
    t0 = rng.integers(0, 1006 - n_t + 1)
    return x0, t0


def phase_of(lab_crop):
    """Returns (dominant facies, purity); label 0 is invalid and excluded from the purity denominator."""
    v = lab_crop.ravel()
    v = v[v > 0]
    if v.size < 0.5 * lab_crop.size:
        return -1, 0.0
    u, c = np.unique(v, return_counts=True)
    k = int(np.argmax(c))
    return int(u[k]), float(c[k] / v.size)


def run_zero(seis, lab, model):
    """Zero-shot: random crops, unbiased."""
    probs, dens = [], []
    for n in range(N_ZERO):
        i = int(RNG.integers(0, seis.shape[0]))
        x0, t0 = random_crop(RNG)
        sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
        sk, _ = skel_for_model(sec)
        probs.append(predict_proba(model, normalize_sample(sk)[None])[0])
        dens.append(float(sk.mean()))
        if (n + 1) % 50 == 0:
            print(f"  zero {n+1}/{N_ZERO}", flush=True)
    return np.stack(probs), np.array(dens)


def run_phase(seis, lab, model):
    """Facies-conditioned: filter candidates by purity, then infer on the eligible windows."""
    rows = []
    tried = 0
    while len(rows) < N_CAND and tried < N_CAND * 12:
        tried += 1
        i = int(RNG.integers(0, seis.shape[0]))
        x0, t0 = random_crop(RNG)
        lc = np.asarray(lab[i, x0:x0 + CROP_TR, t0:t0 + CROP_T])
        ph, pur = phase_of(lc)
        if ph <= 0 or pur < PURITY:
            continue
        rows.append((i, x0, t0, ph, pur))
    print(f"  phase candidates: {len(rows)} (tried {tried})", flush=True)

    # Per-class cap, to keep the mudstone classes from dominating
    by_ph = {}
    for r in rows:
        by_ph.setdefault(r[3], []).append(r)
    keep = []
    for ph, lst in sorted(by_ph.items()):
        keep += lst[:MAX_PER_PHASE]
    print("  per-phase kept: " + ", ".join(f"{PHASES[p]}={len(v)}" for p, v in sorted(by_ph.items())), flush=True)

    out = []
    for n, (i, x0, t0, ph, pur) in enumerate(keep):
        sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
        sk, _ = skel_for_model(sec)
        p = predict_proba(model, normalize_sample(sk)[None])[0]
        out.append(dict(phase=ph, purity=pur, pred=int(p.argmax()),
                        probs=p.tolist(), dens=float(sk.mean())))
        if (n + 1) % 40 == 0:
            print(f"  phase {n+1}/{len(keep)}", flush=True)
    return out


def run_geom(seis):
    rows = []
    idx = np.sort(RNG.choice(seis.shape[0], N_GEOM, replace=False))
    for n, i in enumerate(idx):
        sec = np.asarray(seis[i], dtype=np.float64)          # (crossline, sample)
        sk, _ = skel_for_model(sec)
        rows.append(stats_of(sk))
        if (n + 1) % 25 == 0:
            print(f"  geom {n+1}/{N_GEOM}", flush=True)
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def main():
    set_threads()
    seis, lab = load_parihaka()
    print(f"Parihaka {seis.shape}, labels {lab.shape}", flush=True)
    model = make_model(1)

    # ---- (1) Zero-shot
    P, dens = run_zero(seis, lab, model)
    top = P.argmax(1)
    u, c = np.unique(top, return_counts=True)
    order = np.argsort(-c)
    top_cls = CLASSES[int(u[order[0]])]
    top_frac = float(c[order[0]] / len(P))
    ncls = int((c / c.sum() > 0.01).sum())
    conf = float(P.max(1).mean())
    ent = float(entropy_norm(P))
    print(f"[zero] {top_frac*100:.1f}% {top_cls} | ncls={ncls} conf={conf:.3f} ent={ent:.3f}", flush=True)
    dist = {CLASSES[k]: float(c[j] / c.sum()) for j, k in enumerate(u)}

    # ---- (2) Geometry
    G = run_geom(seis)
    print("[geom] " + " ".join(f"{k}={G[k].mean():.4f}" for k in
          ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac", "coherence"]), flush=True)

    # ---- (3) Facies-conditioned
    ph_rows = run_phase(seis, lab, model)

    # ---- Save to disk
    with open(os.path.join(TAB_DIR, "e9_parihaka.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "protocol", "n", "top", "topfrac", "ncls", "conf", "entropy", "skel_density"])
        w.writerow(["Parihaka", "crop_100x230", len(P), top_cls, f"{top_frac:.4f}",
                    ncls, f"{conf:.4f}", f"{ent:.4f}", f"{dens.mean():.4f}"])
        for k, v in dist.items():
            w.writerow(["Parihaka", f"dist_{k}", "", "", f"{v:.4f}", "", "", "", ""])

    keys = ["density", "cc_mean", "endpoint_r", "orient_mu", "orient_R", "horiz_frac", "coherence"]
    with open(os.path.join(TAB_DIR, "e9_parihaka_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "metric", "mean", "std", "p05", "p50", "p95"])
        for k in keys:
            v = G[k][np.isfinite(G[k])]
            w.writerow(["Parihaka", k, f"{v.mean():.4f}", f"{v.std():.4f}",
                        f"{np.percentile(v,5):.4f}", f"{np.percentile(v,50):.4f}",
                        f"{np.percentile(v,95):.4f}"])

    with open(os.path.join(TAB_DIR, "e9_parihaka_phase.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "phase_name", "n", "mean_purity"] + [f"pred_{c}" for c in CLASSES] + ["chaotic_frac", "ncls"])
        for ph in sorted({r["phase"] for r in ph_rows}):
            rr = [r for r in ph_rows if r["phase"] == ph]
            A = np.array([r["probs"] for r in rr])
            pred = A.argmax(1)
            uu, cc = np.unique(pred, return_counts=True)
            d = {int(k): float(v / len(rr)) for k, v in zip(uu, cc)}
            row = [ph, PHASES[ph], len(rr), f"{np.mean([r['purity'] for r in rr]):.3f}"]
            row += [f"{d.get(i, 0.0):.4f}" for i in range(N_CLS)]
            row += [f"{d.get(4, 0.0):.4f}", int((cc / cc.sum() > 0.01).sum())]
            w.writerow(row)

    np.savez(os.path.join(CACHE_DIR, "e9_parihaka.npz"),
             prob=P, dens=dens, **{f"geom__{k}": v for k, v in G.items()})

    print("\n[phase-conditioned]")
    for ph in sorted({r["phase"] for r in ph_rows}):
        rr = [r for r in ph_rows if r["phase"] == ph]
        pred = np.array([r["pred"] for r in rr])
        uu, cc = np.unique(pred, return_counts=True)
        s = ", ".join(f"{CLASSES[int(k)]}={v/len(rr)*100:.0f}%" for k, v in zip(uu, cc))
        print(f"  {PHASES[ph]:17s} n={len(rr):3d}  {s}")
    print(f"[saved] {TAB_DIR}/e9_*.csv")


if __name__ == "__main__":
    main()
