# -*- coding: utf-8 -*-
"""
E1b - Zero-shot under the standard crop protocol and passband scale sensitivity.

(1) Protocol P: crop geometry identical to the official Strategy_1 notebook,
    100 traces x 230 time samples, 300 random crops per survey -> prediction
    distribution. Its effective passband (dt=0.002/scale) is closest to the
    source domain, making it the fairest transfer setting.
(2) Scale sensitivity: official dt = 0.002/(shape[1]/128) couples the passband
    to section length. Sweep k in {0.5, 1, 2, 4} on F3 and track how prediction
    distribution and skeleton density drift.

Outputs: Model_Weights/tables/e1b_protocol.csv, e1b_dtsweep.csv;
         Input_Data/derived_cache/e1b_*.npy.
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    TAB_DIR, CACHE_DIR, CLASSES, N_CLS, set_threads, make_model,
    predict_proba, normalize_sample, skel_for_model, load_f3, load_penobscot,
    entropy_norm,
)
import skeletonize as skm  # noqa: E402  (official pipeline, for the dt sweep)

CROP_TR, CROP_T = 100, 230      # Crop size from the official Strategy_1 notebook
N_CROPS = 300
RNG = np.random.default_rng(11)


def random_crop(sec, n_tr=CROP_TR, n_t=CROP_T, rng=RNG):
    H, W = sec.shape
    x0 = rng.integers(0, H - n_tr + 1)
    t0 = rng.integers(0, W - n_t + 1)
    return sec[x0:x0 + n_tr, t0:t0 + n_t]


def run_crops(sections, model, n, rng, dt_scale=1.0):
    probs, dens = [], []
    for sec in sections:
        w = random_crop(np.asarray(sec, dtype=np.float64), rng=rng)
        if dt_scale == 1.0:
            sk, _ = skel_for_model(w)
        else:
            sk, _ = _skel_dt(w, dt_scale)
        probs.append(predict_proba(model, normalize_sample(sk)[None])[0])
        dens.append(float(sk.mean()))
    return np.stack(probs), np.array(dens)


def _skel_dt(section, k):
    """Official pipeline, with dt multiplied by a scale factor k."""
    x = section
    from skeletonize import data_process_official  # noqa
    import utils_dataprocess as ud
    x = ud.mean_std_norm(x)
    scale = x.shape[1] / 128
    x = ud.bandpass_filter(x, skm.FREQ_LOW, skm.FREQ_HIGH, dt=(0.002 / scale) * k)
    x = ud.dataupsample_2d(x=x, axis=0, num_up=128, method="cubic")
    x = ud.dataupsample_2d(x=x, axis=1, num_up=128, method="cubic")
    x = ud.amplitude_equalization(x)
    x = ud.sos(x, nither=5)
    x = ud.spectrum_equalization(x, skm.FREQ_LOW, skm.FREQ_HIGH, 0.002)
    x = ud.sos(x, nither=5)
    x = ud.amplitude_equalization(x)
    x = ud.mean_std_norm(x)
    sk = (ud.find_2D_peaks(x, find_through=False) > 0)
    return sk.T.copy(), x.T.copy()


def dist_line(p):
    u, c = np.unique(p.argmax(1), return_counts=True)
    return ", ".join(f"{CLASSES[int(k)]}={v / len(p) * 100:.1f}%" for k, v in zip(u, c))


def main():
    set_threads()
    model = make_model(1)
    f3, _ = load_f3()
    pen, _ = load_penobscot()
    rows, cache = [], {}

    for name, arr in [("F3", f3), ("Penobscot", pen)]:
        idx = RNG.choice(arr.shape[0], min(N_CROPS, arr.shape[0]), replace=False)
        secs = [np.asarray(arr[i]) for i in idx]      # vol[i] is already (trace, time)
        P, dens = run_crops(secs, model, N_CROPS, RNG)
        cache[f"{name}_prob"] = P
        cache[f"{name}_dens"] = dens
        pred = P.argmax(1)
        rows.append(dict(domain=name, n=len(P), top=CLASSES[int(np.bincount(pred, minlength=N_CLS).argmax())],
                         n_classes=int((np.bincount(pred, minlength=N_CLS) > 0.01 * len(P)).sum()),
                         mean_conf=round(float(P.max(1).mean()), 4),
                         norm_entropy=round(entropy_norm(P), 4),
                         mean_density=round(float(dens.mean()), 4)))
        print(f"[{name}] {dist_line(P)}  conf={P.max(1).mean():.3f} dens={dens.mean():.4f}", flush=True)

    # dt sensitivity (F3)
    dt_rows = []
    for k in [0.5, 1.0, 2.0, 4.0]:
        idx = RNG.choice(f3.shape[0], 120, replace=False)
        secs = [np.asarray(f3[i]) for i in idx]
        P, dens = run_crops(secs, model, 120, RNG, dt_scale=k)
        cache[f"f3_dt{k}_prob"] = P
        dt_rows.append(dict(k=k, top=CLASSES[int(np.bincount(P.argmax(1), minlength=N_CLS).argmax())],
                            n_classes=int((np.bincount(P.argmax(1), minlength=N_CLS) > 0.01 * len(P)).sum()),
                            mean_conf=round(float(P.max(1).mean()), 4),
                            norm_entropy=round(entropy_norm(P), 4),
                            mean_density=round(float(dens.mean()), 4)))
        print(f"[dt k={k}] {dist_line(P)}  dens={dens.mean():.4f}", flush=True)

    np.savez_compressed(os.path.join(CACHE_DIR, "e1b_crops.npz"), **cache)
    with open(os.path.join(TAB_DIR, "e1b_protocol.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(TAB_DIR, "e1b_dtsweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dt_rows[0].keys())); w.writeheader(); w.writerows(dt_rows)
    print("[saved] e1b_protocol.csv, e1b_dtsweep.csv")


if __name__ == "__main__":
    main()
