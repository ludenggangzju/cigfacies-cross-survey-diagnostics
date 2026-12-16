# -*- coding: utf-8 -*-
"""
E3 - Target-independent perturbation sensitivity.

Applies controlled perturbations to labelled source samples, one geometry
attribute at a time, and projects the measured target-domain statistics onto the
same accuracy curves:

  rotate   rotate by phi deg            -> reflector dip
  gaps     remove a fraction rho        -> lower continuity / higher fragmentation
  scale    vertical scaling by s        -> apparent reflector spacing
  thick    dilate / erode lines         -> line width (effective amplitude / band)

Each level recomputes geometry statistics and records OA / bAcc / per-class
recall / fraction misclassified as chaotic / mean confidence.

Outputs: Model_Weights/tables/e3_perturbation.csv;
         Input_Data/derived_cache/e3_curves.npz.
"""
import os
import sys
import csv
import argparse
import numpy as np
from scipy import ndimage as ndi
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    load_source_valid, predict_proba, basic_metrics, normalize_sample,
)
from e2_skeleton_stats import stats_of  # noqa: E402


# ------------------------------------------------------------------ Perturbation operators
def _center_rot(img, phi):
    return ndi.rotate(img.astype(np.float32), phi, reshape=False, order=0, mode="constant", cval=0) > 0.5


def rot_corner_mask(img, phi):
    """Keep only the region that stays valid after rotation (same information loss) but do not rotate the content -> control."""
    m = ndi.rotate(np.ones_like(img, dtype=np.float32), phi, reshape=False, order=0, mode="constant", cval=0) > 0.5
    return np.where(m, img, 0.0)


def add_gaps(img, rho, rng):
    """Punch random holes of radius 2 into the skeleton until about rho of skeleton pixels are removed."""
    sk = np.asarray(img > 0)
    npx0 = int(sk.sum())
    if npx0 == 0 or rho <= 0:
        return sk.astype(np.float32)
    target = npx0 * rho
    yy, xx = np.mgrid[-2:3, -2:3]
    disk = (yy ** 2 + xx ** 2) <= 4
    h, w = sk.shape
    pts = np.argwhere(sk)
    rng.shuffle(pts)
    removed = 0
    for y, x in pts:
        if removed >= target:
            break
        y0, y1 = max(0, y - 2), min(h, y + 3)
        x0, x1 = max(0, x - 2), min(w, x + 3)
        d = disk[(y0 - (y - 2)):(5 - ((y + 3) - y1)), (x0 - (x - 2)):(5 - ((x + 3) - x1))]
        removed += int((sk[y0:y1, x0:x1] & d).sum())
        sk[y0:y1, x0:x1] &= ~d
    return sk


def vert_scale(img, s):
    z = ndi.zoom(img.astype(np.float32), (s, 1.0), order=0)
    out = np.zeros_like(img, dtype=np.float32)
    if z.shape[0] >= img.shape[0]:
        o = (z.shape[0] - img.shape[0]) // 2
        out = z[o:o + img.shape[0]]
    else:
        o = (img.shape[0] - z.shape[0]) // 2
        out[o:o + z.shape[0]] = z
    return out > 0.5


def thicken(img, t):
    sk = np.asarray(img > 0)
    if t > 0:
        return ndi.binary_dilation(sk, iterations=t).astype(np.float32)
    if t < 0:
        return ndi.binary_erosion(sk, iterations=-t).astype(np.float32)
    return sk.astype(np.float32)


# ------------------------------------------------------------------ Main flow
def evaluate_levels(model, X, y, levels, op, name, tag, rng):
    rows = []
    for lv in levels:
        if name == "gaps":
            Xp = np.stack([op(x, lv, rng) for x in X])
        else:
            Xp = np.stack([op(x, lv) for x in X])
        Xn = np.stack([normalize_sample(x) for x in Xp]).astype(np.float32)
        prob = predict_proba(model, Xn)
        pred = prob.argmax(1)
        oa, bacc, rec = basic_metrics(pred, y)
        st = [stats_of(x > 0) for x in Xp[:: max(1, len(Xp) // 150)]]
        rows.append(dict(
            family=name, level=lv, tag=tag,
            OA=oa, bAcc=bacc,
            rec_parallel=rec.get(0, np.nan), rec_clinoform=rec.get(1, np.nan),
            rec_fill=rec.get(2, np.nan), rec_hummocky=rec.get(3, np.nan),
            rec_chaotic=rec.get(4, np.nan),
            pred_chaotic=float((pred == 4).mean()), pred_fill=float((pred == 2).mean()),
            mean_conf=float(prob.max(1).mean()),
            density=float(np.mean([s["density"] for s in st])),
            endpoint_r=float(np.mean([s["endpoint_r"] for s in st])),
            orient_R=float(np.mean([s["orient_R"] for s in st])),
            cc_mean=float(np.mean([s["cc_mean"] for s in st])),
        ))
        print(f"  {name:6s} {tag:>6s} level={lv:<5} OA={oa:.3f} bAcc={bacc:.3f} "
              f"chaotic={rows[-1]['pred_chaotic']:.2f} endpt={rows[-1]['endpoint_r']:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=160)
    args = ap.parse_args()
    set_threads()
    rng = np.random.default_rng(2024)

    X, y = load_source_valid(limit_per_class=args.n_per_class)
    print(f"[data] {len(X)} source-validation samples ({args.n_per_class}/class)")

    model = make_model(1)
    prob0 = predict_proba(model, X)
    oa0, bacc0, rec0 = basic_metrics(prob0.argmax(1), y)
    print(f"[ref] clean OA={oa0:.4f} bAcc={bacc0:.4f}")

    rows = []

    # Clean baseline (also record statistics as the curve origin)
    st = [stats_of(x > 0) for x in X[::max(1, len(X) // 150)]]
    rows.append(dict(family="clean", level=0, tag="clean", OA=oa0, bAcc=bacc0,
                     rec_parallel=rec0.get(0), rec_clinoform=rec0.get(1), rec_fill=rec0.get(2),
                     rec_hummocky=rec0.get(3), rec_chaotic=rec0.get(4),
                     pred_chaotic=float((prob0.argmax(1) == 4).mean()),
                     pred_fill=float((prob0.argmax(1) == 2).mean()),
                     mean_conf=float(prob0.max(1).mean()),
                     density=float(np.mean([s["density"] for s in st])),
                     endpoint_r=float(np.mean([s["endpoint_r"] for s in st])),
                     orient_R=float(np.mean([s["orient_R"] for s in st])),
                     cc_mean=float(np.mean([s["cc_mean"] for s in st]))))

    # 1) Rotation
    rows += evaluate_levels(model, X, y, [5, 10, 15, 20, 30, 45, 60, 75, 90],
                            _center_rot, "rotate", "rot", rng)
    # Rotation control: corner masking only, no rotation
    rows += evaluate_levels(model, X, y, [15, 30, 45], rot_corner_mask, "rotate", "mask", rng)

    # 2) Gaps / fragmentation
    rows += evaluate_levels(model, X, y, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                            add_gaps, "gaps", "gap", rng)

    # 3) Vertical scaling
    rows += evaluate_levels(model, X, y, [0.5, 0.7, 0.85, 1.15, 1.4, 2.0],
                            vert_scale, "scale", "scl", rng)

    # 4) Line width
    rows += evaluate_levels(model, X, y, [-1, 1, 2], thicken, "thick", "thk", rng)

    with open(os.path.join(TAB_DIR, "e3_perturbation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(CACHE_DIR, "e3_curves.npz"),
             rows=np.array(rows, dtype=object), allow_pickle=True)
    print(f"\n[saved] {os.path.join(TAB_DIR,'e3_perturbation.csv')}")


if __name__ == "__main__":
    main()
