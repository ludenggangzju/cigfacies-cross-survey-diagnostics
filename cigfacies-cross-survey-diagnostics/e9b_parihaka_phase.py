# -*- coding: utf-8 -*-
"""
E9b - Parihaka facies-conditioned prediction with targeted sampling.

Random crops in E9 hit mostly the two mudstone classes and a few large canyon
windows; MTD (4.0% of the volume) and Slope Valley (1.0%) are too small to be
hit reliably. Slides a window along each inline and keeps those whose target
facies area fraction is high enough, so every facies belt has enough pure
windows. Tests whether MTD windows are predicted parallel rather than chaotic,
and whether canyon fill is predicted fill.

Outputs: Model_Weights/tables/e9b_parihaka_phase.csv;
         Input_Data/derived_cache/e9b_phase.npz.
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    predict_proba, normalize_sample, skel_for_model,
)

PAR_DIR = os.path.join(CB, "Parihaka")
CROP_TR, CROP_T = 100, 230
STRIDE_I, STRIDE_X, STRIDE_T = 4, 30, 40
MIN_FRAC = 0.60          # Area fraction of the target facies (over valid labels)
MAX_PER_PHASE = 60
RNG = np.random.default_rng(31)

PHASES = {1: "SlopeMudstoneA", 2: "MTD", 3: "SlopeMudstoneB",
          4: "SlopeValley", 5: "SubmarineCanyon"}


def candidates(lab, ph):
    """Targeted search: returns windows whose target-facies fraction >= MIN_FRAC."""
    out = []
    ni, nx, nt = lab.shape
    for i in range(0, ni, STRIDE_I):
        L = np.asarray(lab[i])
        for x0 in range(0, nx - CROP_TR + 1, STRIDE_X):
            for t0 in range(0, nt - CROP_T + 1, STRIDE_T):
                lc = L[x0:x0 + CROP_TR, t0:t0 + CROP_T]
                v = lc[lc > 0]
                if v.size < 0.5 * lc.size:
                    continue
                frac = float((v == ph).mean())
                if frac >= MIN_FRAC:
                    out.append((i, x0, t0, frac))
    return out


def main():
    set_threads()
    seis = np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
    model = make_model(1)

    result = {}
    for ph, name in PHASES.items():
        cand = candidates(lab, ph)
        if not cand:
            print(f"[{name}] no windows with frac>={MIN_FRAC}", flush=True)
            result[ph] = []
            continue
        # Sample uniformly after sorting by purity, to avoid clustering on one inline
        cand.sort(key=lambda r: -r[3])
        sel = cand[:MAX_PER_PHASE] if len(cand) <= MAX_PER_PHASE else \
            [cand[j] for j in RNG.choice(len(cand), MAX_PER_PHASE, replace=False)]
        print(f"[{name}] candidates {len(cand)}, selected {len(sel)}", flush=True)

        rows = []
        for n, (i, x0, t0, frac) in enumerate(sel):
            sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
            sk, _ = skel_for_model(sec)
            p = predict_proba(model, normalize_sample(sk)[None])[0]
            rows.append(dict(i=i, x0=x0, t0=t0, frac=frac, probs=p,
                             dens=float(sk.mean())))
            if (n + 1) % 20 == 0:
                print(f"  {name} {n+1}/{len(sel)}", flush=True)
        result[ph] = rows

    with open(os.path.join(TAB_DIR, "e9b_parihaka_phase.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "phase_name", "n", "mean_frac_phase", "skel_density"]
                   + [f"pred_{c}" for c in CLASSES] + ["chaotic_frac", "fill_frac", "ncls"])
        for ph, rows in result.items():
            if not rows:
                continue
            A = np.array([r["probs"] for r in rows])
            pred = A.argmax(1)
            u, c = np.unique(pred, return_counts=True)
            d = {int(k): float(v / len(rows)) for k, v in zip(u, c)}
            row = [ph, PHASES[ph], len(rows),
                   f"{np.mean([r['frac'] for r in rows]):.3f}",
                   f"{np.mean([r['dens'] for r in rows]):.3f}"]
            row += [f"{d.get(i, 0.0):.4f}" for i in range(N_CLS)]
            row += [f"{d.get(4, 0.0):.4f}", f"{d.get(2, 0.0):.4f}", int((c / c.sum() > 0.01).sum())]
            w.writerow(row)

    np.savez(os.path.join(CACHE_DIR, "e9b_phase.npz"),
             **{f"ph{k}_{m}": np.array([r[m] for r in v]) for k, v in result.items() if v
                for m in ("frac", "dens")},
             **{f"ph{k}_probs": np.array([r["probs"] for r in v]) for k, v in result.items() if v})

    print("\n[result] facies belt -> prediction distribution")
    for ph, rows in result.items():
        if not rows:
            print(f"  {PHASES[ph]:17s} n=0")
            continue
        pred = np.array([r["probs"].argmax() for r in rows])
        u, c = np.unique(pred, return_counts=True)
        s = ", ".join(f"{CLASSES[int(k)]}={v/len(rows)*100:.0f}%" for k, v in zip(u, c))
        print(f"  {PHASES[ph]:17s} n={len(rows):3d}  {s}")


if __name__ == "__main__":
    main()
