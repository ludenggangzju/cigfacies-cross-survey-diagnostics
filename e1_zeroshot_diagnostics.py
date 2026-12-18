# -*- coding: utf-8 -*-
"""
E1 - Label-free cross-survey zero-shot diagnostics (mapping-free).

Tests whether the cigFacies baseline collapses on F3 / Penobscot and to what
degree. Target-domain label semantics do not intersect the five reflection
configurations, so no label mapping is used; only label-independent quantities:
predicted class distribution, per-section single-class rate, mean max-softmax
confidence and the fraction > 0.99, normalised entropy, and Moran's I along
inline. The same statistics on the source validation set, plus ECE and the
confusion matrix, serve as the reference. A randomly initialised network of the
same architecture controls for the trivial explanation.

Outputs: Model_Weights/tables/e1_summary.csv;
         Input_Data/derived_cache/e1_*.npz.
"""
import os
import sys
import csv
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CB, TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    predict_proba, load_source_valid, entropy_norm, ece, moran_perm_p, basic_metrics,
)

F3_PRED = os.path.join(CB, "zero_shot_fullinline", "pred_map.npy")
F3_PROB = os.path.join(CACHE_DIR, "e1_f3_prob.npy")       # e1a (after correcting the orientation convention)
PEN_PROB = os.path.join(CACHE_DIR, "e1_pen_prob.npy")


def collapse_rate(pred):
    """Fraction of single-class sections: every window in a section predicts the same class."""
    return float(np.mean([len(np.unique(p)) == 1 for p in pred]))


def summarize(name, prob, out, has_label=False, y=None, spatial=True):
    pred = prob.argmax(1)
    dist = np.bincount(pred, minlength=N_CLS) / len(pred)
    mi, mp = moran_perm_p(pred) if spatial else (float("nan"), float("nan"))
    row = {
        "domain": name,
        "n": len(pred),
        "top_class": CLASSES[int(dist.argmax())],
        "top_frac": round(float(dist.max()), 4),
        "n_classes_used": int((dist > 0.01).sum()),
        "mean_conf": round(float(prob.max(1).mean()), 4),
        "frac_conf_gt99": round(float((prob.max(1) > 0.99).mean()), 4),
        "norm_entropy": round(entropy_norm(prob), 4),
        "moran_I": round(mi, 4) if spatial else "n/a",
        "moran_p": round(mp, 4) if spatial else "n/a",
    }
    if has_label:
        oa, bacc, rec = basic_metrics(pred, y)
        row.update(OA=round(oa, 4), bAcc=round(bacc, 4),
                   ECE=round(ece(prob, y), 4),
                   per_class=";".join(f"{CLASSES[k]}:{v:.3f}" for k, v in rec.items()))
    print(f"[{name}] " + "  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    np.savez(os.path.join(CACHE_DIR, f"e1_{out}.npz"), pred=pred, prob=prob,
             dist=dist, **({"y": y} if has_label else {}))
    return row


def main():
    set_threads()
    rows = []

    # ---------------- Source domain (reference)
    print("[load] source validation split ...", flush=True)
    Xs, ys = load_source_valid()
    model = make_model(1)
    ps = predict_proba(model, Xs)
    rows.append(summarize("cigFacies (in-domain)", ps, "source", True, ys, spatial=False))

    # ---------------- Target survey F3 (whole-line level)
    print("[load] F3 zero-shot outputs ...", flush=True)
    P = np.load(F3_PROB).astype(np.float64)
    rows.append(summarize("F3 (zero-shot)", P, "f3"))

    # ---------------- Target survey Penobscot
    print("[load] Penobscot zero-shot outputs ...", flush=True)
    pen = np.load(PEN_PROB).astype(np.float64)
    rows.append(summarize("Penobscot (zero-shot)", pen, "pen"))

    # ---------------- Control: random initialisation
    print("[control] randomly initialised ResNet-50 ...", flush=True)
    torch.manual_seed(0)
    from train_baseline import build_model
    import torch.nn as nn
    rnd = build_model("resnet50")
    rnd.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    pr = predict_proba(rnd, Xs)
    rows.append(summarize("random-init control (in-domain input)", pr, "random", spatial=False))

    with open(os.path.join(TAB_DIR, "e1_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[saved] {os.path.join(TAB_DIR, 'e1_summary.csv')}")


if __name__ == "__main__":
    main()
