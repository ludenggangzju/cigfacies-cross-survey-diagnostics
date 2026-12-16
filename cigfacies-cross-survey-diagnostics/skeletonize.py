# -*- coding: utf-8 -*-
"""
Cross-benchmark skeletonization preprocessing pipeline.

Converts target-survey seismic sections (F3 / Parihaka) into skeleton samples
following the cigFacies procedure: band-pass filter -> amplitude equalisation ->
set per-trace peaks to 1 (all else 0) -> cut 128x128 samples -> save .dat (int32).

Core functions (bandpass_filter / amplitude_equalization / find_2D_peaks) are
imported from the official utils_dataprocess.py to match cigFacies training-data
preprocessing.

Usage:
  python skeletonize.py --inspect                  # report shapes / label distribution
  python skeletonize.py --dataset f3 --inline 100  # generate skeletons for one inline
"""
import os
import sys
import argparse
import numpy as np

# Load the official preprocessing module (shipped in Third_Party_Modules; override with CIG_OFFICIAL_DIR)
OFFICIAL_DIR = os.environ.get("CIG_OFFICIAL_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "Third_Party_Modules", "cigFaciesNet")
sys.path.insert(0, OFFICIAL_DIR)
from utils_dataprocess import (  # noqa: E402
    bandpass_filter, amplitude_equalization, dataupsample_2d, find_2D_peaks,
    spectrum_equalization, sos, mean_std_norm,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
F3_DIR = os.environ.get("CIG_BENCH_DIR") and os.path.join(
    os.environ["CIG_BENCH_DIR"], "F3") or os.path.join(_HERE, "Input_Data", "field", "F3")
OUT_DIR = os.environ.get("CIG_CACHE_DIR") or os.path.join(_HERE, "Input_Data", "derived_cache")

# Same pipeline as the official cigFacies Strategy_1 data_process
FREQ_LOW, FREQ_HIGH = 5, 30  # Hz


def data_process_official(x):
    """Line-by-line reproduction of data_process from the official Strategy_1_field_data_curation.ipynb (cell 8). Input: 2-D section (any shape); output: 128x128 processed section."""
    x = mean_std_norm(x)
    scale = x.shape[1] / 128
    x = bandpass_filter(x, FREQ_LOW, FREQ_HIGH, dt=0.002 / scale)
    x = dataupsample_2d(x=x, axis=0, num_up=128, method="cubic")
    x = dataupsample_2d(x=x, axis=1, num_up=128, method="cubic")
    x = amplitude_equalization(x)
    x = sos(x, nither=5)
    x = spectrum_equalization(x, FREQ_LOW, FREQ_HIGH, 0.002)
    x = sos(x, nither=5)
    x = amplitude_equalization(x)
    x = mean_std_norm(x)
    return x


def skeletonize_section(section):
    """Any 2-D section -> 128x128 binary skeleton {0,1} plus the processed section; reproduces the official data_process -> find_2D_peaks flow."""
    gx = np.asarray(section, dtype=np.float64)
    proc = data_process_official(gx)
    skel = find_2D_peaks(proc, find_through=False)
    return (skel > 0).astype(np.int32), proc


def load_f3():
    """Returns (seismic, labels); npy shapes follow the downloaded files."""
    seis = np.load(os.path.join(F3_DIR, "train_seismic.npy"))
    lab = np.load(os.path.join(F3_DIR, "train_labels.npy"))
    return seis, lab


def inspect(dataset):
    if dataset == "f3":
        seis, lab = load_f3()
        print(f"[F3] seismic shape={seis.shape} dtype={seis.dtype} "
              f"min={seis.min():.1f} max={seis.max():.1f}")
        print(f"[F3] labels  shape={lab.shape} dtype={lab.dtype}")
        u, c = np.unique(lab, return_counts=True)
        print(f"[F3] label distribution: {dict(zip(u.tolist(), (c / c.sum() * 100).round(2).tolist()))}")


def save_dat(path, arr01):
    """Same format as official cigFacies .dat: int32, 128x128, stored untransposed (the official reader applies reshape(128,128).T, so storing (128,128) here keeps the transpose semantics aligned)."""
    arr01.astype(np.int32).tofile(path)


def extract_patches(skel, n_x=128, n_t=128, stride_x=1, max_patches=None):
    """Slide a 128x128 window over the skeleton section; returns [(x0,t0,arr), ...]."""
    h, w = skel.shape
    patches = []
    for x0 in range(0, h - n_x + 1, stride_x):
        for t0 in range(0, w - n_t + 1, stride_x):
            patches.append((x0, t0, skel[x0:x0 + n_x, t0:t0 + n_t].T))
            if max_patches and len(patches) >= max_patches:
                return patches
    return patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--dataset", default="f3", choices=["f3"])
    ap.add_argument("--inline", type=int, default=None, help="Process a single inline section")
    ap.add_argument("--stride", type=int, default=1, help="Sliding-window stride along the trace direction")
    ap.add_argument("--max-patches", type=int, default=200)
    args = ap.parse_args()

    if args.inspect:
        inspect(args.dataset)
        return

    seis, lab = load_f3()
    print(f"[F3] seismic {seis.shape}")
    # Axis convention: follow the actual F3 shape; take one 2-D section here
    # Axis semantics are resolved by --inspect; currently assumed (inline, crossline, time) or (t, x, y)
    if args.inline is None:
        args.inline = seis.shape[0] // 2
    section = seis[args.inline]  # (crossline, time)
    print(f"[run] inline={args.inline} section={section.shape}")

    skel, proc = skeletonize_section(section)
    print(f"[run] skeleton nonzero frac: {skel.mean():.4f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    save_dat(os.path.join(OUT_DIR, f"f3_in{args.inline}_skeleton.dat"), skel)
    patches = extract_patches(skel, stride_x=args.stride, max_patches=args.max_patches)
    for i, (x0, t0, p) in enumerate(patches):
        save_dat(os.path.join(OUT_DIR, f"f3_in{args.inline}_x{x0}_t{t0}.dat"), p)
    print(f"[done] saved full skeleton + {len(patches)} patches to {OUT_DIR}")


if __name__ == "__main__":
    main()
