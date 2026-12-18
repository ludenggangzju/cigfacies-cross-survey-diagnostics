#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cross-survey generalisation of a skeleton-based seismic-facies benchmark
========================================================================
Analysis and figure code for the manuscript.  Every number and every panel in
the paper is produced by one of the stages below, from the caches written by
earlier stages.

Data layout expected on disk
----------------------------
    <source-root>/parallel_class/*.dat          binary 128x128 int32 skeletons
    <source-root>/clinoform_class/*.dat         (one .dat per labelled section)
    <source-root>/fill_class/*.dat
    <source-root>/hummocky_class/*.dat
    <source-root>/chaotic_class/*.dat
    <bench-root>/F3/train_seismic.npy, train_labels.npy
    <bench-root>/Penobscot/seismic.npy, seismic_labels.npy,
                           split_train_val_test_penobscot.json
    <bench-root>/Parihaka/...                   (as released with the survey)
    <weights>                                   source-domain ResNet-50

Environment overrides (defaults resolve against the repository layout)
---------------------------------------------------------------------
    CIG_DATA_ROOT     source-domain .dat root      Input_Data/benchmark_skeleton
    CIG_BENCH_DIR     target-survey root           Input_Data/field
    CIG_WEIGHTS       source-domain weights        Model_Weights/weights/best_model.pt
    CIG_OUT           output root (figures/tables)             Model_Weights
    CIG_OFFICIAL_DIR  cigFaciesNet release that ships utils_dataprocess.py
                      (default Third_Party_Modules/cigFaciesNet);
                      the skeletonization pipeline is that release's, verbatim.

Usage
-----
    python cigfacies_analysis.py --list
    python cigfacies_analysis.py e1 e2 e9          # selected stages
    python cigfacies_analysis.py figures           # all figures
    python cigfacies_analysis.py all               # stages, then figures

Notes
-----
* Stage order matters where one stage reads another's cache (e1 -> e1a, e2 ->
  e3/e9/e10, e6 -> e6fix/e6b, e9 -> e9b/e9c/e9d, e8c -> e10).  ``all`` runs them
  in dependency order.
* All randomness is seeded inside each stage; re-running a stage overwrites only
  that stage's outputs.
* CPU-only: the whole pipeline was run on 16 threads without a GPU.
"""
import os
import sys
import io
import csv
import json
import glob
import time
import random
import argparse

import numpy as np
from scipy import ndimage as ndi
from scipy import stats as sps

import torch
import torch.nn as nn
import torchvision
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.decomposition import PCA
from skimage.morphology import skeletonize as morph_skeletonize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ===================================================================== paths
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.dirname(PAPER)
ROOT = os.path.dirname(REPO)


def _path(env, *default):
    return os.path.abspath(os.environ.get(env) or os.path.join(*default))


DATA_ROOT = _path("CIG_DATA_ROOT", HERE, "Input_Data", "benchmark_skeleton")
BENCH_DIR = _path("CIG_BENCH_DIR", HERE, "Input_Data", "field")
WEIGHTS = _path("CIG_WEIGHTS", HERE, "Model_Weights", "weights", "best_model.pt")
OUT_DIR = _path("CIG_OUT", HERE, "Model_Weights")

FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
CACHE_DIR = _path("CIG_CACHE_DIR", HERE, "Input_Data", "derived_cache")
for _d in (FIG_DIR, TAB_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

F3_DIR = os.path.join(BENCH_DIR, "F3")
PEN_DIR = os.path.join(BENCH_DIR, "Penobscot")
PAR_DIR = os.path.join(BENCH_DIR, "Parihaka")

N_CLS = 5

# ------------------------------------------------------------------ pipeline
# The skeletonization used to build the source-domain samples is the one shipped
# with the cigFaciesNet release; it is imported rather than re-implemented so
# that target-domain sections go through exactly the same nine steps.
OFFICIAL_DIR = os.environ.get("CIG_OFFICIAL_DIR") or os.path.join(
    HERE, "Third_Party_Modules", "cigFaciesNet")
if os.path.isdir(OFFICIAL_DIR) and OFFICIAL_DIR not in sys.path:
    sys.path.insert(0, OFFICIAL_DIR)

try:
    import utils_dataprocess as ud
except Exception as _exc:                                   # pragma: no cover
    ud = None
    _UD_ERROR = _exc

FREQ_LOW, FREQ_HIGH = 5, 30                                  # Hz, after band-pass


def _require_ud():
    if ud is None:                                          # pragma: no cover
        raise RuntimeError(
            "utils_dataprocess.py not found. Set CIG_OFFICIAL_DIR to the "
            "cigFaciesNet release directory (it ships utils_dataprocess.py). "
            f"Import error was: {_UD_ERROR}")


# =========================================================== dataset & model
CLASSES = ["parallel", "clinoform", "fill", "hummocky", "chaotic"]
CLASS_DIRS = {
    "parallel": "parallel_class",
    "clinoform": "clinoform_class",
    "fill": "fill_class",
    "hummocky": "hummocky_class",
    "chaotic": "chaotic_class",
}


def normalize_sample(s01):
    """Per-sample mean-std standardisation, identical to training."""
    s = np.asarray(s01, dtype=np.float32)
    sd = s.std()
    if sd > 0:
        s = (s - s.mean()) / sd
    return s


def load_sample(path):
    """Read one .dat file: int32, 128x128, transposed, standardised."""
    s = np.fromfile(path, dtype=np.int32)
    if s.size != 128 * 128:
        raise ValueError(f"{path}: size={s.size}")
    return normalize_sample(s.reshape(128, 128).T)[None]


def load_dat(path):
    s = np.fromfile(path, dtype=np.int32)
    if s.size != 128 * 128:
        raise ValueError(f"{path}: size={s.size}")
    return normalize_sample(s.reshape(128, 128).T)


def build_model(arch="resnet50"):
    """ResNet-50 with a single-channel stem, as trained on the source domain."""
    if arch == "resnet50":
        m = torchvision.models.resnet50(weights=None, num_classes=5)
    else:
        m = torchvision.models.resnet18(weights=None, num_classes=5)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return m


def inflate_conv1(state, n_ch):
    """Inflate a single-channel first layer to n_ch channels (mean-preserving)."""
    if n_ch == 1:
        return state
    sd = dict(state)
    w = sd["conv1.weight"]
    sd["conv1.weight"] = w.repeat(1, n_ch, 1, 1) / n_ch
    return sd


def make_model(n_ch=1, device="cpu"):
    m = build_model("resnet50")
    if not os.path.exists(WEIGHTS):
        raise FileNotFoundError(
            f"source-domain weights not found: {WEIGHTS} (set CIG_WEIGHTS)")
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    if n_ch != 1:
        m.conv1 = nn.Conv2d(n_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        sd = inflate_conv1(sd, n_ch)
    m.load_state_dict(sd, strict=True)
    return m.to(device)


class FeatureExtractor:
    """Penultimate (2048-d) features of the frozen network."""

    def __init__(self, model):
        self.model = model
        self.feat = None
        model.eval()
        self._h = model.avgpool.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.feat = torch.flatten(out, 1)

    def __call__(self, x):
        with torch.no_grad():
            self.model(x)
        return self.feat.detach().cpu().numpy()

    def close(self):
        self._h.remove()


@torch.no_grad()
def predict_proba(model, X, bs=32):
    model.eval()
    if X.ndim == 3:
        X = X[:, None]
    out = []
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(X[s:s + bs]).float()
        out.append(torch.softmax(model(xb), 1).numpy())
    return np.concatenate(out)


def set_threads(n=16):
    torch.set_num_threads(min(n, os.cpu_count() or 8))


# ================================================================= metrics
def basic_metrics(pred, y):
    oa = float((pred == y).mean())
    rec = {int(k): float((pred[y == k] == k).mean()) for k in np.unique(y)}
    return oa, float(np.mean(list(rec.values()))), rec


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=0):
    """Percentile bootstrap for OA and balanced accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    oas, bs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        oas.append((yt == yp).mean())
        recs = [(yp[yt == k] == k).mean() for k in np.unique(yt) if (yt == k).sum() > 0]
        bs.append(np.mean(recs))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(oas) + q(bs)


def entropy_norm(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1)
    return float(-(p * np.log(p)).sum(1).mean() / np.log(p.shape[1]))


def ece(prob, y, n_bins=10):
    conf = prob.max(1)
    pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def moran_i(values, coords_1d=None, k=6):
    """One-dimensional Moran's I along the inline index."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if coords_1d is None:
        coords_1d = np.arange(n)
    z = v - v.mean()
    d = np.abs(coords_1d[:, None] - coords_1d[None, :])
    W = np.exp(-(d ** 2) / (2.0 * k ** 2))
    np.fill_diagonal(W, 0.0)
    S0 = W.sum()
    if S0 == 0 or (z ** 2).sum() == 0:
        return 0.0
    return float(n / S0 * (W * np.outer(z, z)).sum() / (z ** 2).sum())


def moran_perm_p(values, n_perm=999, seed=0):
    v = np.asarray(values)
    obs = moran_i(v)
    rng = np.random.default_rng(seed)
    null = np.array([moran_i(rng.permutation(v)) for _ in range(n_perm)])
    return float(obs), float((1 + (null >= obs).sum()) / (n_perm + 1))


# ==================================================== official skeletonization
def data_process_official(x):
    """The nine-step data_process of the cigFacies release (Strategy_1)."""
    _require_ud()
    x = ud.mean_std_norm(x)
    scale = x.shape[1] / 128
    x = ud.bandpass_filter(x, FREQ_LOW, FREQ_HIGH, dt=0.002 / scale)
    x = ud.dataupsample_2d(x=x, axis=0, num_up=128, method="cubic")
    x = ud.dataupsample_2d(x=x, axis=1, num_up=128, method="cubic")
    x = ud.amplitude_equalization(x)
    x = ud.sos(x, nither=5)
    x = ud.spectrum_equalization(x, FREQ_LOW, FREQ_HIGH, 0.002)
    x = ud.sos(x, nither=5)
    x = ud.amplitude_equalization(x)
    return ud.mean_std_norm(x)


def skeletonize_section(section):
    """Section -> (128x128 binary skeleton, processed section)."""
    _require_ud()
    proc = data_process_official(np.asarray(section, dtype=np.float64))
    skel = ud.find_2D_peaks(proc, find_through=False)
    return (skel > 0).astype(np.int32), proc


def skel_for_model(section):
    """Field section -> model input.

    The official pipeline works in (trace, time); the training samples were
    stored as (trace, time) and read back with a transpose, so the model sees
    (time, trace).  The field skeleton therefore has to be transposed once,
    otherwise the section is effectively rotated by 90 degrees.
    """
    sk, proc = skeletonize_section(section)
    return sk.T.copy(), proc.T.copy()


def save_dat(path, arr01):
    arr01.astype(np.int32).tofile(path)


def extract_patches(skel, n_x=128, n_t=128, stride_x=1, max_patches=None):
    h, w = skel.shape
    patches = []
    for x0 in range(0, h - n_x + 1, stride_x):
        for t0 in range(0, w - n_t + 1, stride_x):
            patches.append((x0, t0, skel[x0:x0 + n_x, t0:t0 + n_t].T))
            if max_patches and len(patches) >= max_patches:
                return patches
    return patches


# ============================================================ data accessors
def source_valid_items(seed=42, valid_ratio=0.2):
    """Validation split of the source domain, identical to training."""
    rng = random.Random(seed)
    items = []
    for ci, cls in enumerate(CLASSES):
        d = os.path.join(DATA_ROOT, CLASS_DIRS[cls])
        files = sorted([f for f in os.listdir(d) if f.endswith(".dat")],
                       key=lambda n: int(os.path.splitext(n)[0]))
        rng.shuffle(files)
        n_valid = int(len(files) * valid_ratio)
        items += [(os.path.join(d, f), ci) for f in files[:n_valid]]
    return items


def load_source_valid(limit_per_class=0):
    items = source_valid_items()
    if limit_per_class:
        out, cnt = [], {c: 0 for c in range(N_CLS)}
        for p, y in items:
            if cnt[y] < limit_per_class:
                out.append((p, y))
                cnt[y] += 1
        items = out
    X = np.stack([load_dat(p) for p, _ in items]).astype(np.float32)
    y = np.array([y for _, y in items], dtype=np.int64)
    return X, y


def load_f3():
    seis = np.load(os.path.join(F3_DIR, "train_seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(F3_DIR, "train_labels.npy"), mmap_mode="r")
    return seis, lab


def load_penobscot():
    seis = np.load(os.path.join(PEN_DIR, "seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(PEN_DIR, "seismic_labels.npy"), mmap_mode="r")
    return seis, lab


# official split: train inline 0-400, test_1 inline 411-460
_PEN_SPLIT_FILE = os.path.join(PEN_DIR, "split_train_val_test_penobscot.json")
try:
    with open(_PEN_SPLIT_FILE, encoding="utf-8") as _f:
        PEN_SPLIT = json.load(_f)
except Exception:
    PEN_SPLIT = {"train_inline_min": 0, "train_inline_max": 400,
                 "test_1_inline_min": 411, "test_1_inline_max": 460}
PEN_TRAIN_I = (PEN_SPLIT["train_inline_min"], PEN_SPLIT["train_inline_max"])
PEN_TEST_I = (PEN_SPLIT["test_1_inline_min"], PEN_SPLIT["test_1_inline_max"])


# ---------------------------------------------------------------- shared helpers (from e2_skeleton_stats.py)
def neighbor_count(sk):
    k = np.ones((3, 3), dtype=np.int32)
    k[1, 1] = 0
    return ndi.convolve(sk.astype(np.int32), k, mode="constant")

def orientation_stats(sk):
    """Structure-tensor orientation statistics. Returns (weighted mean angle, resultant R, horizontal fraction, mean coherence)."""
    f = ndi.gaussian_filter(sk.astype(np.float64), 1.2)
    gy, gx = np.gradient(f)
    Jxx = ndi.gaussian_filter(gx * gx, 3.0)
    Jyy = ndi.gaussian_filter(gy * gy, 3.0)
    Jxy = ndi.gaussian_filter(gx * gy, 3.0)
    tr = Jxx + Jyy
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-12)
    # Gradient direction
    theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    theta_t = theta_g + np.pi / 2.0            # Tangent = reflection strike
    ang = np.mod(theta_t, np.pi)               # [0, pi)
    w = coh * sk                              # Skeleton pixels only, weighted by coherence
    s = w.sum()
    if s <= 0:
        return np.nan, 0.0, 0.0, 0.0
    # Circular statistics (period pi -> doubled angle)
    a2 = 2 * ang
    C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
    R = float(np.hypot(C, S))
    mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
    horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
    return mu, R, horiz, float((w * coh).sum() / s)

def stats_of(sk):
    sk = sk.astype(np.uint8)
    npx = int(sk.sum())
    lab, ncc = ndi.label(sk, structure=np.ones((3, 3)))
    nc = neighbor_count(sk)
    endpoints = int(((nc == 1) & (sk > 0)).sum())
    mu, R, horiz, coh = orientation_stats(sk)
    return dict(density=sk.mean(), cc_mean=npx / max(ncc, 1), endpoint_r=endpoints / max(npx, 1),
                orient_mu=mu, orient_R=R, horiz_frac=horiz, coherence=coh)


# ---------------------------------------------------------------- shared helpers (from e4_representation.py)
class SmallCNN(nn.Module):
    def __init__(self, n_ch, n_cls=3):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(n_ch, 32), blk(32, 64), blk(64, 128), blk(128, 256),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.c = nn.Linear(256, n_cls)

    def forward(self, x):
        return self.c(self.f(x))


# ---------------------------------------------------------------- shared helpers (from e8c_data_side.py)
def load_sample(path):
    s = np.fromfile(path, dtype=np.int32)
    if s.size != 128 * 128:
        raise ValueError(path)
    s = s.reshape(128, 128).T.astype(np.float32)
    sd = s.std()
    if sd > 0:
        s = (s - s.mean()) / sd
    return s[None]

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


# ---------------------------------------------------------------- shared helpers (from e6_continuity.py)
E6_WIN_X, E6_WIN_T = 100, 230

E6_BAND = 40

E6_FRAC = 0.33

E6_MAX_PER_INLINE = 3

E6_PER_CLASS = 700

E6_SEED = 17

E6_N_FT = [25, 100, 400]

E6_SEEDS = [0, 1, 2]

def continuity(win):
    """Adjacent-trace cross-correlation (vertical shifts +/-6 samples), averaged in
    absolute value -> continuity measure: max |corr| over shifts per pair, then mean over pairs."""
    w = win.astype(np.float64)
    w = (w - w.mean(0, keepdims=True)) / (w.std(0, keepdims=True) + 1e-9)
    T = w.shape[1]
    a = w[:, :-1]                       # Left trace of the pair (x, x+1), shape (99, T)
    b = w[:, 1:]                        # Right trace
    best = np.zeros(a.shape[0])
    for sh in range(-6, 7):
        if sh >= 0:
            c = np.abs((a[:, sh:] * b[:, sh:]).mean(1))
        else:
            c = np.abs((a[:, :sh] * b[:, :sh]).mean(1))
        best = np.maximum(best, c)
    return float(best.mean())

def e6_build():
    cache = os.path.join(CACHE_DIR, "e6_cache.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    seis, _ = load_penobscot()
    rng = np.random.default_rng(E6_SEED)
    inl = np.sort(rng.choice(seis.shape[0], 120, replace=False))
    cands = []                      # (inline, x0, t0, metric)
    for n, i in enumerate(inl):
        sec = np.asarray(seis[i], dtype=np.float64)
        for t0 in range(0, sec.shape[1] - E6_WIN_T + 1, E6_BAND):
            for x0 in range(0, sec.shape[0] - E6_WIN_X + 1, 90):
                m = continuity(sec[x0:x0 + E6_WIN_X, t0:t0 + E6_WIN_T])
                cands.append((i, x0, t0, m))
        if (n + 1) % 20 == 0:
            print(f"  metric {n+1}/{len(inl)}", flush=True)
    bands = np.array([c[2] // E6_BAND for c in cands])
    met = np.array([c[3] for c in cands])
    per, take = {}, []
    ub = np.unique(bands)
    for b in ub:                    # Highest/lowest E6_FRAC within each depth band
        idx = np.where(bands == b)[0]
        k = int(len(idx) * E6_FRAC)
        hi = idx[np.argsort(met[idx])[-k:]]
        lo = idx[np.argsort(met[idx])[:k]]
        for lst, lab in [(hi, 1), (lo, 0)]:
            cnt = {}
            for j in lst:
                i = cands[j][0]
                if cnt.get(i, 0) >= E6_MAX_PER_INLINE // 2 + 1:
                    continue
                if per.get(lab, 0) >= E6_PER_CLASS:
                    continue
                cnt[i] = cnt.get(i, 0) + 1
                per[lab] = per.get(lab, 0) + 1
                take.append((cands[j][0], cands[j][1], cands[j][2], lab))
    take.sort()
    y = np.array([t[3] for t in take])
    print(f"[select] {len(take)} windows, class dist={np.bincount(y).tolist()}", flush=True)
    S, A = [], []
    for n, (i, x0, t0, lab) in enumerate(take):
        win = np.asarray(seis[i], dtype=np.float64)[x0:x0 + E6_WIN_X, t0:t0 + E6_WIN_T]
        sk, proc = skel_for_model(win)
        S.append(normalize_sample(sk).astype(np.float16))
        A.append(normalize_sample(proc).astype(np.float16))
        if (n + 1) % 200 == 0:
            print(f"  skel {n+1}/{len(take)}", flush=True)
    out = dict(skel=np.e6_stack(S), amp=np.e6_stack(A),
               y=np.array([t[3] for t in take], np.int64),
               iid=np.array([t[0] for t in take]), t0=np.array([t[2] for t in take]),
               x0=np.array([t[1] for t in take]))
    np.savez_compressed(cache, **out)
    return out

def e6_stack(d, mode):
    if mode == "skel":
        return d["skel"].astype(np.float32)[:, None]
    if mode == "amp":
        return d["amp"].astype(np.float32)[:, None]
    return np.e6_stack([d["skel"].astype(np.float32), d["amp"].astype(np.float32)], axis=1)


# ---------------------------------------------------------------- shared helpers (from pen_windows.py)
PEN_WIN_X, PEN_WIN_T = 100, 230

PEN_PURITY = 0.55

PEN_KEEP = [5, 6, 7]

PEN_CLS2IDX = {c: i for i, c in enumerate(PEN_KEEP)}

PEN_CACHE = os.path.join(CACHE_DIR, "pen_windows.npz")

def candidates(lab):
    out = []
    for i in range(lab.shape[0]):
        lb = np.asarray(lab[i])
        for t0 in range(0, lb.shape[1] - PEN_WIN_T + 1, 40):
            for x0 in range(0, lb.shape[0] - PEN_WIN_X + 1, 60):
                sub = lb[x0:x0 + PEN_WIN_X, t0:t0 + PEN_WIN_T]
                u, c = np.unique(sub, return_counts=True)
                dom, pur = int(u[np.argmax(c)]), c.max() / sub.size
                if dom in PEN_CLS2IDX and pur >= PEN_PURITY:
                    out.append((i, x0, t0, PEN_CLS2IDX[dom], pur))
    return out

def dip_channel(proc):
    f = ndi.gaussian_filter(proc.astype(np.float64), 1.0)
    gy, gx = np.gradient(f)
    Jxx = ndi.gaussian_filter(gx * gx, 2.0)
    Jyy = ndi.gaussian_filter(gy * gy, 2.0)
    Jxy = ndi.gaussian_filter(gx * gy, 2.0)
    theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    theta_t = theta_g + np.pi / 2
    return np.cos(2 * theta_t).astype(np.float32)

def pen_build(force=False):
    if os.path.exists(PEN_CACHE) and not force:
        d = np.load(PEN_CACHE)
        return {k: d[k] for k in d.files}
    seis, lab = load_penobscot()
    cands = candidates(lab)
    rng = np.random.default_rng(123)
    sel = []
    for k in range(len(PEN_KEEP)):
        pool = sorted([c for c in cands if c[3] == k])
        rng.shuffle(pool)
        per, take = {}, 0
        for c in pool:
            if take >= 600:
                break
            if per.get(c[0], 0) >= 3:
                continue
            per[c[0]] = per.get(c[0], 0) + 1
            sel.append(c)
            take += 1
    sel.sort()
    print(f"[windows] {len(sel)} selected, dist="
          f"{np.bincount([c[3] for c in sel], minlength=3).tolist()}", flush=True)

    S, A, D, Y, I, X0, T0 = [], [], [], [], [], [], []
    for n, (i, x0, t0, k, _) in enumerate(sel):
        win = np.asarray(seis[i], dtype=np.float64)[x0:x0 + PEN_WIN_X, t0:t0 + PEN_WIN_T]
        sk, proc = skel_for_model(win)          # (time=128, trace=128) model input convention
        S.append(normalize_sample(sk).astype(np.float16))
        A.append(normalize_sample(proc).astype(np.float16))
        D.append(dip_channel(proc))
        Y.append(k)
        I.append(i)
        X0.append(x0)
        T0.append(t0)
        if (n + 1) % 300 == 0:
            print(f"  {n+1}/{len(sel)}", flush=True)
    out = dict(skel=np.stack(S), amp=np.stack(A), dip=np.stack(D),
               y=np.array(Y, np.int64), iid=np.array(I),
               x0=np.array(X0), t0=np.array(T0))
    np.savez_compressed(PEN_CACHE, **out)
    return out

def pen_split_idx(iid):
    tr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
    te = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
    return tr, te


# =====================================================================
# E1A  zero-shot diagnostics on field sections
# =====================================================================
def stage_e1a():
    """Zero-shot diagnostics on field sections (see ``e1a_zeroshot_field.py`` in this package)."""
    # -*- coding: utf-8 -*-

    def run_domain(name, sections, tag):
        model = make_model(1)
        probs = []
        t0 = time.time()
        for n, sec in enumerate(sections):
            sk, _ = skel_for_model(sec)
            probs.append(predict_proba(model, normalize_sample(sk)[None])[0])
            if (n + 1) % 50 == 0 or n == len(sections) - 1:
                print(f"  {name} {n+1}/{len(sections)} ({time.time()-t0:.0f}s) "
                      f"-> {CLASSES[int(probs[-1].argmax())]}", flush=True)
        P = np.stack(probs)
        np.save(os.path.join(CACHE_DIR, f"e1_{tag}_prob.npy"), P)
        u, c = np.unique(P.argmax(1), return_counts=True)
        print(f"[{name}] dist: " + ", ".join(f"{CLASSES[int(k)]}={v/len(P)*100:.1f}%" for k, v in zip(u, c)))
        return P

    def main():
        set_threads()
        f3, _ = load_f3()
        run_domain("F3", [np.asarray(f3[i]) for i in range(f3.shape[0])], "f3")
        pen, _ = load_penobscot()
        run_domain("Penobscot", [np.asarray(pen[i]) for i in range(pen.shape[0])], "pen")

# =====================================================================
# E1B  crop-protocol and passband (dt) sensitivity
# =====================================================================
def stage_e1b():
    """Crop-protocol and passband (dt) sensitivity (see ``e1b_protocol.py`` in this package)."""
    _require_ud()

    # -*- coding: utf-8 -*-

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
        x = ud.mean_std_norm(x)
        scale = x.shape[1] / 128
        x = ud.bandpass_filter(x, FREQ_LOW, FREQ_HIGH, dt=(0.002 / scale) * k)
        x = ud.dataupsample_2d(x=x, axis=0, num_up=128, method="cubic")
        x = ud.dataupsample_2d(x=x, axis=1, num_up=128, method="cubic")
        x = ud.amplitude_equalization(x)
        x = ud.sos(x, nither=5)
        x = ud.spectrum_equalization(x, FREQ_LOW, FREQ_HIGH, 0.002)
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

# =====================================================================
# E1  in-domain vs zero-shot diagnostics
# =====================================================================
def stage_e1():
    """In-domain vs zero-shot diagnostics (see ``e1_zeroshot_diagnostics.py`` in this package)."""
    # -*- coding: utf-8 -*-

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

# =====================================================================
# E2  skeleton geometry statistics per domain
# =====================================================================
def stage_e2():
    """Skeleton geometry statistics per domain (see ``e2_skeleton_stats.py`` in this package)."""
    # -*- coding: utf-8 -*-

    N_SAMPLE = 150
    RNG = np.random.default_rng(7)

    def neighbor_count(sk):
        k = np.ones((3, 3), dtype=np.int32)
        k[1, 1] = 0
        return ndi.convolve(sk.astype(np.int32), k, mode="constant")

    def orientation_stats(sk):
        """Structure-tensor orientation statistics. Returns (weighted mean angle, resultant R, horizontal fraction, mean coherence)."""
        f = ndi.gaussian_filter(sk.astype(np.float64), 1.2)
        gy, gx = np.gradient(f)
        Jxx = ndi.gaussian_filter(gx * gx, 3.0)
        Jyy = ndi.gaussian_filter(gy * gy, 3.0)
        Jxy = ndi.gaussian_filter(gx * gy, 3.0)
        tr = Jxx + Jyy
        coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-12)
        # Gradient direction
        theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
        theta_t = theta_g + np.pi / 2.0            # Tangent = reflection strike
        ang = np.mod(theta_t, np.pi)               # [0, pi)
        w = coh * sk                              # Skeleton pixels only, weighted by coherence
        s = w.sum()
        if s <= 0:
            return np.nan, 0.0, 0.0, 0.0
        # Circular statistics (period pi -> doubled angle)
        a2 = 2 * ang
        C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
        R = float(np.hypot(C, S))
        mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
        horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
        return mu, R, horiz, float((w * coh).sum() / s)

    def stats_of(sk):
        sk = sk.astype(np.uint8)
        npx = int(sk.sum())
        lab, ncc = ndi.label(sk, structure=np.ones((3, 3)))
        nc = neighbor_count(sk)
        endpoints = int(((nc == 1) & (sk > 0)).sum())
        mu, R, horiz, coh = orientation_stats(sk)
        return dict(density=sk.mean(), cc_mean=npx / max(ncc, 1), endpoint_r=endpoints / max(npx, 1),
                    orient_mu=mu, orient_R=R, horiz_frac=horiz, coherence=coh)

    def run_domain(name, sections):
        rows = []
        for n, sec in enumerate(sections):
            sk, _ = skel_for_model(sec)
            rows.append(stats_of(sk))
            if (n + 1) % 25 == 0:
                print(f"  {name} {n+1}/{len(sections)}", flush=True)
        keys = rows[0].keys()
        return name, {k: np.array([r[k] for r in rows], dtype=float) for k in keys}

    def main():
        set_threads()
        out = {}

        # ---- Source domain: cigFacies training samples (already skeletons, read directly)
        items = source_valid_items()
        sel = RNG.choice(len(items), min(N_SAMPLE, len(items)), replace=False)
        rows = [stats_of(load_dat(items[i][0]) > 0) for i in sel]
        out["cigFacies"] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        print(f"[cigFacies] {len(rows)} samples done", flush=True)

        # ---- F3 (vol[i] is (crossline=701, time=255) = (trace, time); no transpose)
        f3, _ = load_f3()
        idx = RNG.choice(f3.shape[0], N_SAMPLE, replace=False)
        name, d = run_domain("F3", [np.asarray(f3[i]) for i in idx])
        out[name] = d

        # ---- Penobscot
        pen, _ = load_penobscot()
        idx = np.sort(RNG.choice(pen.shape[0], N_SAMPLE, replace=False))
        name, d = run_domain("Penobscot", [np.asarray(pen[i]) for i in idx])
        out[name] = d

        np.savez(os.path.join(CACHE_DIR, "e2_stats.npz"), **{f"{k}__{m}": v for k, dd in out.items() for m, v in dd.items()})

        keys = ["density", "cc_mean", "endpoint_r", "orient_mu", "orient_R", "horiz_frac", "coherence"]
        with open(os.path.join(TAB_DIR, "e2_skeleton_stats.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["domain", "metric", "mean", "std", "p05", "p50", "p95"])
            for dom, d in out.items():
                for k in keys:
                    v = d[k][np.isfinite(d[k])]
                    w.writerow([dom, k, f"{v.mean():.4f}", f"{v.std():.4f}",
                                f"{np.percentile(v,5):.4f}", f"{np.percentile(v,50):.4f}",
                                f"{np.percentile(v,95):.4f}"])
        print("\n[result]")
        for dom, d in out.items():
            print(f"  {dom:11s} dens={d['density'].mean():.3f} cc={d['cc_mean'].mean():6.1f} "
                  f"endpt={d['endpoint_r'].mean():.3f} R={d['orient_R'].mean():.3f} "
                  f"horiz={d['horiz_frac'].mean():.3f} coh={d['coherence'].mean():.3f}")
        print(f"[saved] {os.path.join(TAB_DIR,'e2_skeleton_stats.csv')}")

# =====================================================================
# E3  controlled perturbations of source samples
# =====================================================================
def stage_e3():
    """Controlled perturbations of source samples (see ``e3_perturbation.py`` in this package)."""
    # -*- coding: utf-8 -*-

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
        args = ap.parse_args([])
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

# =====================================================================
# E4  input-representation ablation (probe/fine-tune)
# =====================================================================
def stage_e4():
    """Input-representation ablation (probe/fine-tune) (see ``e4_representation.py`` in this package)."""
    # -*- coding: utf-8 -*-

    MODES = {
        "skel": ["skel"],
        "amp": ["amp"],
        "skel_amp": ["skel", "amp"],
        "skel_dip": ["skel", "dip"],
        "all": ["skel", "amp", "dip"],
    }
    N_LIST = [5, 10, 25, 50, 100, 200, 400]
    N_FT = [10, 50, 200]
    SEEDS = [0, 1, 2]

    def stack_mode(d, mode):
        chans = [d[c].astype(np.float32) for c in MODES[mode]]
        X = np.stack(chans, axis=1)          # (N, C, 128, 128)
        return X

    def balanced_take(y, pool, n, rng):
        take = []
        cls = np.unique(y[pool])
        per = {int(k): n // len(cls) + (1 if i < n % len(cls) else 0)
               for i, k in enumerate(cls)}
        for k in cls:
            pk = pool[y[pool] == k]
            take += list(rng.choice(pk, min(per[int(k)], len(pk)), replace=False))
        return np.array(take)

    def probe_eval(F, y, itr, ite, groups, seed=0):
        """Returns (CV bAcc on train, test bAcc, test OA)."""
        sc = StandardScaler().fit(F[itr])
        Ftr, Fte = sc.transform(F[itr]), sc.transform(F[ite])
        gkf = GroupKFold(n_splits=5)
        accs = []
        for a, b in gkf.split(Ftr, y[itr], groups[itr]):
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
            clf.fit(Ftr[a], y[itr][a])
            p = clf.predict(Ftr[b])
            yb = y[itr][b]
            accs.append(np.mean([(p[yb == k] == k).mean() for k in np.unique(yb)]))
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(Ftr, y[itr])
        pt = clf.predict(Fte)
        oa, bacc, _ = basic_metrics(pt, y[ite])
        return float(np.mean(accs)), bacc, oa

    def fewshot(base_state, n_ch, Xtr_all, ytr_all, take, Xte, seed, epochs=40):
        torch.manual_seed(seed)
        model = _make_inflated(base_state, n_ch)
        model.fc = nn.Linear(model.fc.in_features, 3)
        for blk in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
            for p in blk.parameters():
                p.requires_grad = False
        head = list(model.fc.parameters())
        trunk = [p for p in model.parameters() if p.requires_grad and id(p) not in {id(q) for q in head}]
        opt = torch.optim.Adam([{"params": trunk, "lr": 1e-4}, {"params": head, "lr": 1e-3}])
        lossf = nn.CrossEntropyLoss()
        xt = torch.from_numpy(Xtr_all[take]).float()
        yt = torch.from_numpy(ytr_all[take]).long()
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(xt))
            for s in range(0, len(xt), 16):
                b = perm[s:s + 16]
                opt.zero_grad()
                lossf(model(xt[b]), yt[b]).backward()
                opt.step()
        return predict_proba(model, Xte)

    def _make_inflated(state, n_ch):
        m = make_model(1)
        m.conv1 = nn.Conv2d(n_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.load_state_dict(inflate_conv1(state, n_ch), strict=True)
        return m

    class SmallCNN(nn.Module):
        def __init__(self, n_ch, n_cls=3):
            super().__init__()
            def blk(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                     nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                     nn.MaxPool2d(2))
            self.f = nn.Sequential(blk(n_ch, 32), blk(32, 64), blk(64, 128), blk(128, 256),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.c = nn.Linear(256, n_cls)

        def forward(self, x):
            return self.c(self.f(x))

    def main():
        set_threads()
        d = pen_build()
        y, iid = d["y"], d["iid"]
        itr, ite = pen_split_idx(iid)
        print(f"[data] train={len(itr)} test={len(ite)} class test={np.bincount(y[ite], minlength=3).tolist()}")

        base_state = torch.load(
            (os.environ.get("CIG_WEIGHTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model_Weights", "weights", "best_model.pt")),
            map_location="cpu", weights_only=False)

        probe_rows, ft_rows, sc_rows = [], [], []

        for mode, chans in MODES.items():
            t0 = time.time()
            X = stack_mode(d, mode)
            n_ch = X.shape[1]
            model = _make_inflated(base_state, n_ch)
            fe = FeatureExtractor(model)
            F = []
            for s in range(0, len(X), 32):
                F.append(fe(torch.from_numpy(X[s:s + 32])))
            F = np.concatenate(F)
            fe.close()
            print(f"[feat] {mode:9s} {F.shape} ({time.time()-t0:.0f}s)", flush=True)

            # (1) Full linear probe
            cvb, tb, toa = probe_eval(F, y, itr, ite, iid)
            print(f"  probe   CVbAcc={cvb:.3f} testOA={toa:.3f} testbAcc={tb:.3f}", flush=True)
            probe_rows.append(dict(mode=mode, n_ch=n_ch, n_train=len(itr),
                                   cv_bAcc=round(cvb, 4), test_OA=round(toa, 4), test_bAcc=round(tb, 4)))

            # Few-shot probe curve
            for n in N_LIST:
                vals = []
                for seed in range(5):
                    rng = np.random.default_rng(seed)
                    take = balanced_take(y, itr, n, rng)
                    sc = StandardScaler().fit(F[take])
                    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
                    clf.fit(sc.transform(F[take]), y[take])
                    p = clf.predict(sc.transform(F[ite]))
                    b = np.mean([(p[y[ite] == k] == k).mean() for k in np.unique(y[ite])])
                    vals.append(b)
                probe_rows.append(dict(mode=mode, n_ch=n_ch, n_train=n, cv_bAcc="",
                                       test_OA="", test_bAcc=f"{np.mean(vals):.4f}"))
                print(f"  probe N={n:4d} bAcc={np.mean(vals):.3f}+-{np.std(vals):.3f}", flush=True)

            # (2) Few-shot fine-tuning
            for n in N_FT:
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    take = balanced_take(y, itr, n, rng)
                    prob = fewshot(base_state, n_ch, X, y, take, X[ite], seed)
                    oa, bacc, _ = basic_metrics(prob.argmax(1), y[ite])
                    ft_rows.append(dict(mode=mode, n_ch=n_ch, n_shot=n, seed=seed,
                                        n_train=len(take), OA=round(oa, 4), bAcc=round(bacc, 4)))
                    print(f"  ft N={n:3d} seed={seed} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

        # (3) From-scratch training (information ceiling; 3 representative modes x 2 seeds to bound CPU time)
        SCRATCH_MODES = ["skel", "amp", "all"]
        for mode in SCRATCH_MODES:
            X = stack_mode(d, mode)
            for seed in SEEDS[:2]:
                torch.manual_seed(seed)
                net = SmallCNN(X.shape[1])
                opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
                lossf = nn.CrossEntropyLoss()
                xt = torch.from_numpy(X[itr]).float()
                yt = torch.from_numpy(y[itr]).long()
                for ep in range(30):
                    net.train()
                    perm = torch.randperm(len(xt))
                    for s in range(0, len(xt), 32):
                        b = perm[s:s + 32]
                        opt.zero_grad()
                        lossf(net(xt[b]), yt[b]).backward()
                        opt.step()
                    sched.step()
                net.eval()
                with torch.no_grad():
                    p = net(torch.from_numpy(X[ite]).float()).argmax(1).numpy()
                oa, bacc, _ = basic_metrics(p, y[ite])
                sc_rows.append(dict(mode=mode, seed=seed, OA=round(oa, 4), bAcc=round(bacc, 4)))
                print(f"[scratch] {mode:9s} seed={seed} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

        for fname, rows in [("e4_probe.csv", probe_rows), ("e4_finetune.csv", ft_rows),
                            ("e4_scratch.csv", sc_rows)]:
            with open(os.path.join(TAB_DIR, fname), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print("[done]")

# =====================================================================
# E5  position-only baselines
# =====================================================================
def stage_e5():
    """Position-only baselines (see ``e5_position_prior.py`` in this package)."""
    # -*- coding: utf-8 -*-

    def bacc(pred, y):
        return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))

    def main():
        d = pen_build()
        y, iid, x0, t0 = d["y"], d["iid"], d["x0"].astype(float), d["t0"].astype(float)
        itr, ite = pen_split_idx(iid)
        yt = y[ite]
        rows = []

        def add(name, pred):
            oa, b = (pred == yt).mean(), bacc(pred, yt)
            rows.append(dict(feature=name, OA=round(float(oa), 4), bAcc=round(b, 4)))
            print(f"[{name:16s}] OA={oa:.4f} bAcc={b:.4f}")

        maj = np.bincount(yt).argmax()
        add("majority", np.full(len(ite), maj))

        feats = {
            "depth t0 only": t0[itr][:, None],
            "xline x0 only": x0[itr][:, None],
            "inline id only": iid[itr][:, None].astype(float),
            "t0 + x0": np.c_[t0[itr], x0[itr]],
        }
        for name, F in feats.items():
            sc = StandardScaler().fit(F)
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
            clf.fit(sc.transform(F), y[itr])
            Fte = {"depth t0 only": t0[ite][:, None], "xline x0 only": x0[ite][:, None],
                   "inline id only": iid[ite][:, None].astype(float),
                   "t0 + x0": np.c_[t0[ite], x0[ite]]}[name]
            add(name, clf.predict(sc.transform(Fte)))

        # Label-permutation control (pipeline leakage check): fit random labels with position features
        rng = np.random.default_rng(0)
        ysh = rng.permutation(y[itr])
        sc = StandardScaler().fit(feats["t0 + x0"])
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(feats["t0 + x0"]), ysh)
        p = clf.predict(sc.transform(np.c_[t0[ite], x0[ite]]))
        add("shuffled-label control", p)

        with open(os.path.join(TAB_DIR, "e5_position_prior.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["feature", "OA", "bAcc"])
            w.writeheader()
            w.writerows(rows)
        print("[saved] e5_position_prior.csv")

# =====================================================================
# E6  depth-balanced continuity task
# =====================================================================
def stage_e6():
    """Depth-balanced continuity task (see ``e6_continuity.py`` in this package)."""
    # -*- coding: utf-8 -*-

    WIN_X, WIN_T = 100, 230
    BAND = 40                 # Depth-band width (matches the t0 step)
    FRAC = 0.33
    MAX_PER_INLINE = 3
    PER_CLASS = 700
    SEED = 17
    N_FT = [25, 100, 400]
    SEEDS = [0, 1, 2]

    def continuity(win):
        """Adjacent-trace cross-correlation (vertical shifts +/-6 samples), averaged in
    absolute value -> continuity measure: max |corr| over shifts per pair, then mean over pairs."""
        w = win.astype(np.float64)
        w = (w - w.mean(0, keepdims=True)) / (w.std(0, keepdims=True) + 1e-9)
        T = w.shape[1]
        a = w[:, :-1]                       # Left trace of the pair (x, x+1), shape (99, T)
        b = w[:, 1:]                        # Right trace
        best = np.zeros(a.shape[0])
        for sh in range(-6, 7):
            if sh >= 0:
                c = np.abs((a[:, sh:] * b[:, sh:]).mean(1))
            else:
                c = np.abs((a[:, :sh] * b[:, :sh]).mean(1))
            best = np.maximum(best, c)
        return float(best.mean())

    def e6_build():
        cache = os.path.join(CACHE_DIR, "e6_cache.npz")
        if os.path.exists(cache):
            d = np.load(cache)
            return {k: d[k] for k in d.files}
        seis, _ = load_penobscot()
        rng = np.random.default_rng(SEED)
        inl = np.sort(rng.choice(seis.shape[0], 120, replace=False))
        cands = []                      # (inline, x0, t0, metric)
        for n, i in enumerate(inl):
            sec = np.asarray(seis[i], dtype=np.float64)
            for t0 in range(0, sec.shape[1] - WIN_T + 1, BAND):
                for x0 in range(0, sec.shape[0] - WIN_X + 1, 90):
                    m = continuity(sec[x0:x0 + WIN_X, t0:t0 + WIN_T])
                    cands.append((i, x0, t0, m))
            if (n + 1) % 20 == 0:
                print(f"  metric {n+1}/{len(inl)}", flush=True)
        bands = np.array([c[2] // BAND for c in cands])
        met = np.array([c[3] for c in cands])
        per, take = {}, []
        ub = np.unique(bands)
        for b in ub:                    # Highest/lowest FRAC within each depth band
            idx = np.where(bands == b)[0]
            k = int(len(idx) * FRAC)
            hi = idx[np.argsort(met[idx])[-k:]]
            lo = idx[np.argsort(met[idx])[:k]]
            for lst, lab in [(hi, 1), (lo, 0)]:
                cnt = {}
                for j in lst:
                    i = cands[j][0]
                    if cnt.get(i, 0) >= MAX_PER_INLINE // 2 + 1:
                        continue
                    if per.get(lab, 0) >= PER_CLASS:
                        continue
                    cnt[i] = cnt.get(i, 0) + 1
                    per[lab] = per.get(lab, 0) + 1
                    take.append((cands[j][0], cands[j][1], cands[j][2], lab))
        take.sort()
        y = np.array([t[3] for t in take])
        print(f"[select] {len(take)} windows, class dist={np.bincount(y).tolist()}", flush=True)
        S, A = [], []
        for n, (i, x0, t0, lab) in enumerate(take):
            win = np.asarray(seis[i], dtype=np.float64)[x0:x0 + WIN_X, t0:t0 + WIN_T]
            sk, proc = skel_for_model(win)
            S.append(normalize_sample(sk).astype(np.float16))
            A.append(normalize_sample(proc).astype(np.float16))
            if (n + 1) % 200 == 0:
                print(f"  skel {n+1}/{len(take)}", flush=True)
        out = dict(skel=np.stack(S), amp=np.stack(A),
                   y=np.array([t[3] for t in take], np.int64),
                   iid=np.array([t[0] for t in take]), t0=np.array([t[2] for t in take]),
                   x0=np.array([t[1] for t in take]))
        np.savez_compressed(cache, **out)
        return out

    def e6_stack(d, mode):
        if mode == "skel":
            return d["skel"].astype(np.float32)[:, None]
        if mode == "amp":
            return d["amp"].astype(np.float32)[:, None]
        return np.stack([d["skel"].astype(np.float32), d["amp"].astype(np.float32)], axis=1)

    def main():
        set_threads()
        d = e6_build()
        y, iid = d["y"], d["iid"]
        itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
        ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
        print(f"[data] train={len(itr)} test={len(ite)} y_test={np.bincount(y[ite]).tolist()}")

        # Position-leakage check: t0/x0-only should be near 0.5
        from sklearn.linear_model import LogisticRegression as LR
        for name, F in [("t0", d["t0"][:, None].astype(float)), ("x0", d["x0"][:, None].astype(float))]:
            sc = StandardScaler().fit(F[itr])
            clf = LR(C=1.0, max_iter=1000).fit(sc.transform(F[itr]), y[itr])
            p = clf.predict(sc.transform(F[ite]))
            print(f"[leak-check] {name}-only test bAcc="
                  f"{np.mean([(p[y[ite]==k]==k).mean() for k in (0,1)]):.3f}")

        probe_rows, ft_rows = [], []
        base_state = torch.load((os.environ.get("CIG_WEIGHTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model_Weights", "weights", "best_model.pt")),
                                map_location="cpu", weights_only=False)

        for mode in ["skel", "amp", "skel_amp"]:
            X = e6_stack(d, mode)
            n_ch = X.shape[1]
            m = make_model(1)
            if n_ch > 1:
                m.conv1 = nn.Conv2d(n_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
                m.load_state_dict(inflate_conv1(base_state, n_ch), strict=True)
            else:
                m.load_state_dict(base_state, strict=True)
            fe = FeatureExtractor(m)
            F = np.concatenate([fe(torch.from_numpy(X[s:s + 32])) for s in range(0, len(X), 32)])
            fe.close()

            sc = StandardScaler().fit(F[itr])
            clf = LR(C=1.0, max_iter=3000, class_weight="balanced").fit(sc.transform(F[itr]), y[itr])
            p = clf.predict(sc.transform(F[ite]))
            oa, bacc, _ = basic_metrics(p, y[ite])
            print(f"[probe full] {mode:9s} testOA={oa:.3f} testbAcc={bacc:.3f}", flush=True)
            probe_rows.append(dict(mode=mode, n_ch=n_ch, n="full", OA=round(oa, 4), bAcc=round(bacc, 4)))

            rng = np.random.default_rng(0)
            for n in N_FT:
                vals = []
                for seed in range(5):
                    take = []
                    for k in (0, 1):
                        pk = itr[y[itr] == k]
                        take += list(rng.choice(pk, min(n // 2, len(pk)), replace=False))
                    c2 = LR(C=1.0, max_iter=2000, class_weight="balanced")
                    c2.fit(sc.transform(F[take]), y[take])
                    p2 = c2.predict(sc.transform(F[ite]))
                    vals.append(np.mean([(p2[y[ite] == k] == k).mean() for k in (0, 1)]))
                probe_rows.append(dict(mode=mode, n_ch=n_ch, n=n, OA="",
                                       bAcc=f"{np.mean(vals):.4f}"))
                print(f"[probe N={n:4d}] {mode:9s} bAcc={np.mean(vals):.3f}+-{np.std(vals):.3f}", flush=True)

            # Few-shot fine-tuning
            for n in N_FT:
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    rng = np.random.default_rng(seed)
                    take = []
                    for k in (0, 1):
                        pk = itr[y[itr] == k]
                        take += list(rng.choice(pk, min(n // 2, len(pk)), replace=False))
                    net = make_model(1) if n_ch == 1 else m
                    net.load_state_dict(base_state if n_ch == 1 else
                                        __import__("common").inflate_conv1(base_state, n_ch), strict=True)
                    net.fc = nn.Linear(net.fc.in_features, 2)
                    for blk in [net.conv1, net.bn1, net.layer1, net.layer2, net.layer3]:
                        for pp in blk.parameters():
                            pp.requires_grad = False
                    head = list(net.fc.parameters())
                    trunk = [pp for pp in net.parameters()
                             if pp.requires_grad and id(pp) not in {id(q) for q in head}]
                    opt = torch.optim.Adam([{"params": trunk, "lr": 1e-4},
                                            {"params": head, "lr": 1e-3}])
                    lossf = nn.CrossEntropyLoss()
                    xt = torch.from_numpy(X[take]).float()
                    yt = torch.from_numpy(y[take]).long()
                    net.train()
                    for _ in range(40):
                        perm = torch.randperm(len(xt))
                        for s in range(0, len(xt), 16):
                            b = perm[s:s + 16]
                            opt.zero_grad()
                            lossf(net(xt[b]), yt[b]).backward()
                            opt.step()
                    prob = predict_proba(net, X[ite])
                    oa, bacc, _ = basic_metrics(prob.argmax(1), y[ite])
                    ft_rows.append(dict(mode=mode, n_ch=n_ch, n_shot=n, seed=seed,
                                        OA=round(oa, 4), bAcc=round(bacc, 4)))
                    print(f"[ft N={n:3d} seed={seed}] {mode:9s} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

        for fname, rows in [("e6_continuity_probe.csv", probe_rows), ("e6_continuity_ft.csv", ft_rows)]:
            with open(os.path.join(TAB_DIR, fname), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print("[done]")

# =====================================================================
# E6FIX  continuity task, fine-tune repair
# =====================================================================
def stage_e6fix():
    """Continuity task, fine-tune repair (see ``e6_fix.py`` in this package)."""
    # -*- coding: utf-8 -*-

    def main():
        set_threads()
        d = e6_build()
        y, iid = d["y"], d["iid"]
        itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
        ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
        base_state = torch.load((os.environ.get("CIG_WEIGHTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model_Weights", "weights", "best_model.pt")),
                                map_location="cpu", weights_only=False)
        X = e6_stack(d, "skel_amp")          # (N, 2, 128, 128)
        rows = []
        for n in E6_N_FT:
            for seed in E6_SEEDS:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                take = []
                for k in (0, 1):
                    pk = itr[y[itr] == k]
                    take += list(rng.choice(pk, min(n // 2, len(pk)), replace=False))
                net = make_model(1)
                net.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
                net.load_state_dict(inflate_conv1(base_state, 2), strict=True)
                net.fc = nn.Linear(net.fc.in_features, 2)
                for blk in [net.conv1, net.bn1, net.layer1, net.layer2, net.layer3]:
                    for pp in blk.parameters():
                        pp.requires_grad = False
                head = list(net.fc.parameters())
                trunk = [pp for pp in net.parameters()
                         if pp.requires_grad and id(pp) not in {id(q) for q in head}]
                opt = torch.optim.Adam([{"params": trunk, "lr": 1e-4},
                                        {"params": head, "lr": 1e-3}])
                lossf = nn.CrossEntropyLoss()
                xt = torch.from_numpy(X[take]).float()
                yt = torch.from_numpy(y[take]).long()
                net.train()
                for _ in range(40):
                    perm = torch.randperm(len(xt))
                    for s in range(0, len(xt), 16):
                        b = perm[s:s + 16]
                        opt.zero_grad()
                        lossf(net(xt[b]), yt[b]).backward()
                        opt.step()
                prob = predict_proba(net, X[ite])
                oa, bacc, _ = basic_metrics(prob.argmax(1), y[ite])
                rows.append(dict(mode="skel_amp", n_ch=2, n_shot=n, seed=seed,
                                 OA=round(oa, 4), bAcc=round(bacc, 4)))
                print(f"[ft N={n:3d} seed={seed}] skel_amp  OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

        old = json.load(open("e6_ft_partial.json", encoding="utf-8"))
        allrows = old + rows
        with open(os.path.join(TAB_DIR, "e6_continuity_ft.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["mode", "n_ch", "n_shot", "seed", "OA", "bAcc"])
            w.writeheader(); w.writerows(allrows)
        print("[saved] e6_continuity_ft.csv,", len(allrows), "rows")

# =====================================================================
# E6B  continuity task, from-scratch CNN
# =====================================================================
def stage_e6b():
    """Continuity task, from-scratch cnn (see ``e6b_scratch.py`` in this package)."""
    # -*- coding: utf-8 -*-

    def main():
        set_threads()
        d = e6_build()
        y, iid = d["y"], d["iid"]
        itr = np.where((iid >= PEN_TRAIN_I[0]) & (iid <= PEN_TRAIN_I[1]))[0]
        ite = np.where((iid >= PEN_TEST_I[0]) & (iid <= PEN_TEST_I[1]))[0]
        print(f"[data] train={len(itr)} test={len(ite)}", flush=True)

        rows = []
        for mode in ["skel", "amp", "skel_amp"]:
            X = e6_stack(d, mode)
            for seed in [0, 1]:
                torch.manual_seed(seed)
                net = SmallCNN(X.shape[1], n_cls=2)
                opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
                lossf = torch.nn.CrossEntropyLoss()
                xt = torch.from_numpy(X[itr]).float()
                yt = torch.from_numpy(y[itr]).long()
                for ep in range(30):
                    net.train()
                    perm = torch.randperm(len(xt))
                    for s in range(0, len(xt), 32):
                        b = perm[s:s + 32]
                        opt.zero_grad()
                        lossf(net(xt[b]), yt[b]).backward()
                        opt.step()
                    sched.step()
                net.eval()
                with torch.no_grad():
                    p = net(torch.from_numpy(X[ite]).float()).argmax(1).numpy()
                oa, bacc, _ = basic_metrics(p, y[ite])
                rows.append(dict(mode=mode, seed=seed, OA=round(oa, 4), bAcc=round(bacc, 4)))
                print(f"[scratch] {mode:9s} seed={seed} OA={oa:.3f} bAcc={bacc:.3f}", flush=True)

        with open(os.path.join(TAB_DIR, "e6_scratch.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["mode", "seed", "OA", "bAcc"])
            w.writeheader(); w.writerows(rows)
        print("[done]")

# =====================================================================
# E7B  orientation-convention self-check
# =====================================================================
def stage_e7b():
    """Orientation-convention self-check (see ``e7b_orientation.py`` in this package)."""
    # -*- coding: utf-8 -*-

    N_SAMPLE = 60
    N_SRC = 150

    def orientation_stats(sk):
        """Orientation statistics identical to E2: circular mean in the 2theta domain, resultant R, horizontal pixel fraction."""
        skf = sk.astype(np.float32)
        if skf.sum() < 30:
            return np.nan, np.nan, np.nan
        f = ndi.gaussian_filter(skf, 1.0)
        gy, gx = np.gradient(f)
        Jxx = ndi.gaussian_filter(gx * gx, 2.0)
        Jyy = ndi.gaussian_filter(gy * gy, 2.0)
        Jxy = ndi.gaussian_filter(gx * gy, 2.0)
        theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2   # Tangent
        ang = np.mod(theta, np.pi)
        coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-12)
        w = (skf > 0) * coh
        s = w.sum()
        if s <= 0:
            return np.nan, np.nan, np.nan
        a2 = 2 * ang
        C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
        R = float(np.hypot(C, S))
        mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
        horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
        return mu, R, horiz

    def ang_diff(a, b):
        d = abs((a - b) % 180)
        return min(d, 180 - d)

    def circ_mean_deg(ms):
        """Circular mean of an axial angle in [0,180): 0 and 180 are equivalent, so average in the 2theta domain. A plain arithmetic mean of angles near 0/180 would give a spurious ~90."""
        a = np.radians(2.0 * np.asarray(ms, dtype=float))
        return float(np.degrees(0.5 * np.arctan2(np.sin(a).mean(),
                                                 np.cos(a).mean())) % 180)

    # Criterion: sedimentary reflections are mostly near-horizontal, so a correctly oriented skeleton has many horizontal/sub-horizontal pixels.
    # An extra transpose maps 0 deg to 90 deg and drives that fraction to exactly zero; horiz_frac < 5% therefore raises an alarm.
    HORIZ_MIN = 0.05

    def verdict_of(horiz):
        return "ALERT: axis reversed" if horiz < HORIZ_MIN else "ok"

    def main():
        rows = []

        # (1) Source reference: .dat files are already skeletons; read directly, no re-skeletonization
        items = source_valid_items()
        rng = np.random.default_rng(0)
        sel = rng.choice(len(items), min(N_SRC, len(items)), replace=False)
        ms, Rs, hs = [], [], []
        for i in sel:
            mu, R, h = orientation_stats(load_dat(items[i][0]) > 0)
            if not np.isnan(mu):
                ms.append(mu); Rs.append(R); hs.append(h)
        mu0 = circ_mean_deg(ms)
        print("[source] mu0=%.1f deg  R=%.3f  horiz=%.3f  (n=%d)"
              % (mu0, np.mean(Rs), np.mean(hs), len(ms)))
        h0 = float(np.mean(hs))
        rows.append(dict(domain="cigFacies", layout="reference (time,trace)", n=len(ms),
                         mu_deg=round(mu0, 1), R=round(float(np.mean(Rs)), 3),
                         horiz_frac=round(h0, 3), delta_deg=0.0,
                         verdict="reference (" + verdict_of(h0) + ")"))

        # (2) Two target surveys: correct layout vs one extra transpose (equivalent to a 90 deg rotation)
        for dom, loader in [("F3", load_f3), ("Penobscot", load_penobscot)]:
            vol, _ = loader()
            n = int(vol.shape[0])
            idx = np.linspace(40, n - 40, N_SAMPLE).astype(int)
            secs = []
            for i in idx:
                s = np.asarray(vol[i], dtype=np.float64)   # vol[i] is already (trace, time)
                t0 = (s.shape[1] - 230) // 2                # Official crop protocol: 100 traces x 230 samples
                secs.append(s[:100, t0:t0 + 230])

            # Correct layout
            ms, Rs, hs = [], [], []
            for s in secs:
                sk, _ = skel_for_model(s)         # Pipeline output + .T = model input convention
                mu, R, h = orientation_stats(sk)
                if not np.isnan(mu):
                    ms.append(mu); Rs.append(R); hs.append(h)
            h1 = float(np.mean(hs))
            d = ang_diff(circ_mean_deg(ms), mu0)
            print("[%-10s correct ] mu=%.1f R=%.3f horiz=%.3f -> %s"
                  % (dom, circ_mean_deg(ms), np.mean(Rs), h1, verdict_of(h1)))
            rows.append(dict(domain=dom, layout="correct (time,trace)", n=len(ms),
                             mu_deg=round(circ_mean_deg(ms), 1),
                             R=round(float(np.mean(Rs)), 3),
                             horiz_frac=round(h1, 3),
                             delta_deg=round(d, 1), verdict=verdict_of(h1)))

            # Missing transpose
            ms2, Rs2, hs2 = [], [], []
            for s in secs:
                sk, _ = skel_for_model(s)
                mu, R, h = orientation_stats(sk.T)
                if not np.isnan(mu):
                    ms2.append(mu); Rs2.append(R); hs2.append(h)
            h2 = float(np.mean(hs2))
            d2 = ang_diff(circ_mean_deg(ms2), mu0)
            print("[%-10s extra .T] mu=%.1f R=%.3f horiz=%.3f -> %s"
                  % (dom, circ_mean_deg(ms2), np.mean(Rs2), h2, verdict_of(h2)))
            rows.append(dict(domain=dom, layout="extra .T (rotated 90)", n=len(ms2),
                             mu_deg=round(circ_mean_deg(ms2), 1),
                             R=round(float(np.mean(Rs2)), 3),
                             horiz_frac=round(h2, 3),
                             delta_deg=round(d2, 1), verdict=verdict_of(h2)))

        with open(os.path.join(TAB_DIR, "e7b_orientation.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["domain", "layout", "n", "mu_deg", "R",
                                              "horiz_frac", "delta_deg", "verdict"])
            w.writeheader(); w.writerows(rows)
        print("[saved] e7b_orientation.csv")

# =====================================================================
# E8A  skeletonization-operator ablation
# =====================================================================
def stage_e8a():
    """Skeletonization-operator ablation (see ``e8a_operator.py``)."""
    _require_ud()

    # -*- coding: utf-8 -*-

    # Required by the official find_2D_peaks

    WIN_X, WIN_T = 100, 230      # Official crop protocol (trace x time)
    N_CROP = 200
    RNG = np.random.default_rng(11)

    # ---------------------------------------------------------------- Operator variants
    def op_official(proc):
        return (ud.find_2D_peaks(proc, find_through=False) > 0)

    def op_alpha03(proc):
        """Exponential smoothing along time (alpha=0.3), then pick peaks trace by trace."""
        t = proc.T                                   # (time, trace)
        sm = np.stack([np.asarray(ud.exponential_filter(t[:, i], 0.3), dtype=np.float64)
                       for i in range(t.shape[1])], axis=1)
        return (ud.find_2D_peaks(sm.T, find_through=False) > 0)

    def op_local2d(proc):
        mx = ndi.maximum_filter(proc, size=3, mode="nearest")
        thr = np.percentile(proc, 60)
        return (proc >= mx) & (proc > thr)

    def op_peaklink(proc, radius=2, tol=3):
        """Official peaks + lateral connectivity filter: drop a peak if no neighbour lies within +/-radius traces and +/-tol samples."""
        pk = op_official(proc).astype(np.uint8)      # (trace, time)
        if pk.sum() == 0:
            return pk.astype(bool)
        keep = np.zeros_like(pk)
        nt_, ntr = pk.shape
        ys, xs = np.where(pk)
        for y, x in zip(ys, xs):
            x0, x1 = max(0, x - radius), min(ntr, x + radius + 1)
            y0, y1 = max(0, y - tol), min(nt_, y + tol + 1)
            if pk[y0:y1, x0:x1].sum() > 1:           # Has a neighbour other than itself
                keep[y, x] = 1
        return keep.astype(bool)

    def make_morph(pct):
        def f(proc):
            b = proc > np.percentile(proc, pct)
            return morph_skeletonize(b)
        return f

    OPS = {
        "V0 official":   op_official,
        "V1 alpha0.3":   op_alpha03,
        "V2 local2d_3":  op_local2d,
        "V3 peaklink":   op_peaklink,
        "V4 morph_p70":  make_morph(70),
        "V5 morph_p85":  make_morph(85),
    }

    # ---------------------------------------------------------------- Geometry statistics (same definitions as E2)
    def neighbor_count(sk):
        k = np.ones((3, 3), dtype=np.int32)
        k[1, 1] = 0
        return ndi.convolve(sk.astype(np.int32), k, mode="constant")

    def orientation_stats(sk):
        f = ndi.gaussian_filter(sk.astype(np.float64), 1.2)
        gy, gx = np.gradient(f)
        Jxx = ndi.gaussian_filter(gx * gx, 3.0)
        Jyy = ndi.gaussian_filter(gy * gy, 3.0)
        Jxy = ndi.gaussian_filter(gx * gy, 3.0)
        tr = Jxx + Jyy
        coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-12)
        theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
        ang = np.mod(theta_g + np.pi / 2.0, np.pi)
        w = coh * sk
        s = w.sum()
        if s <= 0:
            return np.nan, 0.0, 0.0
        a2 = 2 * ang
        C, S = (w * np.cos(a2)).sum() / s, (w * np.sin(a2)).sum() / s
        R = float(np.hypot(C, S))
        mu = float(np.degrees(0.5 * np.arctan2(S, C)) % 180)
        horiz = float(w[(ang < np.radians(10)) | (ang > np.pi - np.radians(10))].sum() / s)
        return mu, R, horiz

    def stats_of(sk):
        sk = sk.astype(np.uint8)
        npx = int(sk.sum())
        lab, ncc = ndi.label(sk, structure=np.ones((3, 3)))
        nc = neighbor_count(sk)
        endpoints = int(((nc == 1) & (sk > 0)).sum())
        mu, R, horiz = orientation_stats(sk)
        return dict(density=float(sk.mean()), cc_mean=npx / max(ncc, 1),
                    endpoint_r=endpoints / max(npx, 1), orient_mu=mu, orient_R=R,
                    horiz_frac=horiz, n_classes=int(ncc), npx=npx)

    # ---------------------------------------------------------------- Sampling
    def sample_crops(seis, n):
        """Draw n random (inline, x0, t0) crops; returns [(trace,time) views, ...].

    Both volumes are stored as (inline, crossline, sample), so seis[i] is already
    (trace, time); the official pipeline uses the same convention. No transpose."""
        idx = RNG.choice(seis.shape[0], n, replace=True)
        out = []
        for i in idx:
            sec = np.asarray(seis[i], dtype=np.float64)
            nr, nc = sec.shape
            x0 = int(RNG.integers(0, max(1, nr - WIN_X + 1)))
            t0 = int(RNG.integers(0, max(1, nc - WIN_T + 1)))
            out.append(sec[x0:x0 + WIN_X, t0:t0 + WIN_T])
        return out

    def main():
        set_threads()
        torch.set_num_threads(16)
        model = make_model(1)
        model.eval()

        # ---- Source reference distribution (official .dat files are already skeletons; no pipeline)
        items = source_valid_items()
        sel = RNG.choice(len(items), 150, replace=False)
        ref = [stats_of(load_dat(items[i][0]) > 0) for i in sel]
        ref = {k: np.array([r[k] for r in ref], dtype=float) for k in ref[0]}
        ref_mu = {k: float(np.nanmean(v)) for k, v in ref.items()}
        ref_sd = {k: float(np.nanstd(v)) for k, v in ref.items()}
        print("[ref: cigFacies] " + " ".join(
            f"{k}={ref_mu[k]:.3f}" for k in ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac"]))

        f3, _ = load_f3()
        pen, _ = load_penobscot()
        domains = {
            "F3": sample_crops(f3, N_CROP),
            "Penobscot": sample_crops(pen, N_CROP),
        }

        geo_rows, zs_rows, zshot_rows = [], [], []

        for op_name, op in OPS.items():
            for dom, crops in domains.items():
                sts, preds = [], []
                for crop in crops:
                    proc = data_process_official(crop)
                    sk_tt = op(proc).T               # -> (time, trace) model input convention
                    if sk_tt.shape != (128, 128):
                        raise RuntimeError(f"unexpected skel shape {sk_tt.shape}")
                    sts.append(stats_of(sk_tt))
                    x = normalize_sample(sk_tt.astype(np.float64))[None]
                    preds.append(predict_proba(model, x.astype(np.float32))[0])
                g = {k: float(np.nanmean([s[k] for s in sts])) for k in sts[0]}
                geo_rows.append(dict(op=op_name, domain=dom, **{k: round(v, 4) for k, v in g.items()}))
                z = {k: (g[k] - ref_mu[k]) / (ref_sd[k] + 1e-9) for k in ["density", "cc_mean", "endpoint_r", "orient_R"]}
                zs_rows.append(dict(op=op_name, domain=dom, **{k: round(v, 2) for k, v in z.items()}))
                P = np.stack(preds)
                dist = np.bincount(P.argmax(1), minlength=5) / len(P)
                zshot_rows.append(dict(op=op_name, domain=dom,
                                       **{c: round(float(dist[k]), 4) for k, c in enumerate(CLASSES)},
                                       mean_conf=round(float(P.max(1).mean()), 4),
                                       n_used=int((dist > 0.02).sum())))
                print(f"[{op_name:14s}] {dom:10s} dens={g['density']:.3f} endpt={g['endpoint_r']:.3f} "
                      f"R={g['orient_R']:.3f} horiz={g['horiz_frac']:.3f} | "
                      f"pred top={CLASSES[int(dist.argmax())]} {dist.max():.2f} "
                      f"chaotic={dist[4]:.2f} meanconf={P.max(1).mean():.3f}", flush=True)

        with open(os.path.join(TAB_DIR, "e8a_operator.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(geo_rows[0].keys()))
            w.writeheader()
            w.writerows(geo_rows)
        with open(os.path.join(TAB_DIR, "e8a_operator_zscores.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(zs_rows[0].keys()))
            w.writeheader()
            w.writerows(zs_rows)
        with open(os.path.join(TAB_DIR, "e8a_operator_zeroshot.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(zshot_rows[0].keys()))
            w.writeheader()
            w.writerows(zshot_rows)

        # Summary: is the cross-survey ordering of endpoints consistent across the 6 operators?
        print("\n[check] endpoint_r ordering (F3 > Penobscot ?)")
        for op_name in OPS:
            a = next(r for r in geo_rows if r["op"] == op_name and r["domain"] == "F3")
            b = next(r for r in geo_rows if r["op"] == op_name and r["domain"] == "Penobscot")
            print(f"  {op_name:14s} F3={a['endpoint_r']:.3f} Pen={b['endpoint_r']:.3f} "
                  f"ratio={a['endpoint_r'] / max(b['endpoint_r'], 1e-6):.2f}x "
                  f"-> {'F3 more fragmented' if a['endpoint_r'] > b['endpoint_r'] else 'Reversed!'}")
        print(f"[saved] {os.path.join(TAB_DIR, 'e8a_operator.csv')}")

# =====================================================================
# E8B  unfreezing-depth scan
# =====================================================================
def stage_e8b():
    """Unfreezing-depth scan (see ``e8b_finetune_depth.py`` in this package)."""
    # -*- coding: utf-8 -*-

    N_SHOT = 150
    EPOCHS = 60
    SEEDS = [0, 1, 2]
    BS = 16
    LEVELS = {
        "layer2": ["conv1", "bn1", "layer1", "layer2"],
        "layer3": ["conv1", "bn1", "layer1", "layer2", "layer3"],
        "layer4": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
        "all": [],
    }

    def build_net():
        return make_model(1)

    def set_trainable(model, freeze_until):
        """freeze_until: 'layer2' | 'layer3' | 'layer4' | 'all'. 'layer4' freezes conv1/bn1/layer1-4 and trains only fc (linear probe)."""
        for p in model.parameters():
            p.requires_grad = True
        for name in LEVELS[freeze_until]:
            for p in getattr(model, name).parameters():
                p.requires_grad = False
        return model

    def frozen_blocks(freeze_until):
        return LEVELS[freeze_until]

    def finetune(Xtr, ytr, Xte, freeze_until, seed, epochs=EPOCHS):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = set_trainable(build_net(), freeze_until)
        net.fc = nn.Linear(net.fc.in_features, 3)

        head = list(net.fc.parameters())
        head_ids = {id(q) for q in head}
        trunk = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
        groups = [{"params": head, "lr": 1e-3}]
        if trunk:
            groups.insert(0, {"params": trunk, "lr": 1e-4})
        opt = torch.optim.Adam(groups)

        xt = torch.from_numpy(Xtr).float()
        yt = torch.from_numpy(ytr).long()
        fz = frozen_blocks(freeze_until)
        for _ in range(epochs):
            net.train()
            for name in fz:                      # Freeze BN statistics in frozen blocks too, so implicit adaptation does not confound unfreezing depth
                getattr(net, name).eval()
            perm = torch.randperm(len(xt))
            for s in range(0, len(xt), BS):
                b = perm[s:s + BS]
                opt.zero_grad()
                loss = nn.functional.cross_entropy(net(xt[b]), yt[b])
                loss.backward()
                opt.step()
        net.eval()
        return predict_proba(net, Xte)

    def main():
        set_threads()
        torch.set_num_threads(8)
        d = pen_build()
        tr, te = pen_split_idx(d["iid"])
        X = d["skel"].astype(np.float32)[:, None]           # (N, 1, 128, 128), normalised
        y = d["y"].astype(np.int64)
        t0 = d["t0"].astype(np.float32)

        # Position coordinates: normalised to [-1, 1]
        lo, hi = float(t0.min()), float(t0.max())
        tn = (2 * (t0 - lo) / (hi - lo + 1e-9) - 1).astype(np.float32)

        print(f"[data] windows={len(y)} train={len(tr)} test={len(te)} "
              f"test_dist={np.bincount(y[te], minlength=3).tolist()}", flush=True)

        rows = []
        rng = np.random.default_rng(0)

        for freeze_until in ["layer4", "layer3", "layer2", "all"]:
            for seed in SEEDS:
                idx = np.random.default_rng(seed).choice(tr, N_SHOT, replace=False)
                t0s = time.time()
                prob = finetune(X[idx], y[idx], X[te], freeze_until, seed)
                oa, bacc, _ = basic_metrics(prob.argmax(1), y[te])
                acc = float(prob.max(1).mean())
                rows.append(dict(exp="depth_scan", setting=freeze_until, n_shot=N_SHOT,
                                 seed=seed, OA=round(oa, 4), bAcc=round(bacc, 4),
                                 mean_conf=round(acc, 4), secs=round(time.time() - t0s, 1)))
                print(f"[depth] freeze@{freeze_until:6s} seed={seed} N={N_SHOT} "
                      f"OA={oa:.3f} bAcc={bacc:.3f} ({time.time()-t0s:.0f}s)", flush=True)

        # Position-coordinate upper bound (needs a custom forward; see the monkeypatch below)
        rows_out = list(rows)
        with open(os.path.join(TAB_DIR, "e8b_finetune_depth.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)

        # Summary
        print("\n[summary] mean bAcc by freeze depth")
        for setting in ["layer4", "layer3", "layer2", "all"]:
            v = [r["bAcc"] for r in rows if r["setting"] == setting]
            print(f"  freeze@{setting:6s} bAcc={np.mean(v):.3f} +- {np.std(v):.3f}")
        print("  reference: position-only LR = 0.964 (E5); majority baseline ~0.363")
        print(f"[saved] {os.path.join(TAB_DIR, 'e8b_finetune_depth.csv')}")

# =====================================================================
# E8C  training-data configuration ablation
# =====================================================================
def stage_e8c():
    """Training-data configuration ablation (see ``e8c_data_side.py`` in this package)."""
    # -*- coding: utf-8 -*-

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

# =====================================================================
# E9  third survey: zero-shot evaluation
# =====================================================================
def stage_e9():
    """Third survey: zero-shot evaluation (see ``e9_parihaka.py`` in this package)."""
    # -*- coding: utf-8 -*-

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

# =====================================================================
# E9B  third survey: facies-conditioned prediction
# =====================================================================
def stage_e9b():
    """Third survey: facies-conditioned prediction (see ``e9b_parihaka_phase.py`` in this package)."""
    # -*- coding: utf-8 -*-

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

# =====================================================================
# E9C  third survey: MTD gradient analysis
# =====================================================================
def stage_e9c():
    """Third survey: mtd gradient analysis (see ``e9c_mtd_gradient.py`` in this package)."""
    # -*- coding: utf-8 -*-

    PAR_DIR = os.path.join(CB, "Parihaka")
    CROP_TR, CROP_T = 100, 230
    N_WIN = 500
    RNG = np.random.default_rng(47)

    PHASES = {0: "Basement", 1: "MudstoneA", 2: "MTD", 3: "MudstoneB",
              4: "SlopeValley", 5: "Canyon"}

    def main():
        set_threads()
        seis = np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r")
        lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
        model = make_model(1)

        F, P, D = [], [], []
        tried = 0
        while len(F) < N_WIN and tried < N_WIN * 6:
            tried += 1
            i = int(RNG.integers(0, seis.shape[0]))
            x0 = int(RNG.integers(0, 590 - CROP_TR + 1))
            t0 = int(RNG.integers(0, 1006 - CROP_T + 1))
            lc = np.asarray(lab[i, x0:x0 + CROP_TR, t0:t0 + CROP_T])
            v = lc[lc > 0]
            if v.size < 0.5 * lc.size:      # Discard windows where valid labels cover less than half the crop
                continue
            fr = np.array([(v == k).mean() for k in range(6)], dtype=float)
            sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
            sk, _ = skel_for_model(sec)
            p = predict_proba(model, normalize_sample(sk)[None])[0]
            F.append(fr); P.append(p); D.append(float(sk.mean()))
            if len(F) % 100 == 0:
                print(f"  {len(F)}/{N_WIN}", flush=True)

        F = np.array(F); P = np.array(P); D = np.array(D)
        print(f"[collected] {len(F)} windows")

        # ---- Gradient table: binned by MTD area fraction
        bins = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.01]
        rows = []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (F[:, 2] >= a) & (F[:, 2] < b)
            if m.sum() == 0:
                continue
            rows.append(dict(bin=f"{a:.2f}-{min(b,1):.2f}", n=int(m.sum()),
                             mtd=float(F[m, 2].mean()),
                             chaotic=float((P[m].argmax(1) == 4).mean()),
                             parallel=float((P[m].argmax(1) == 0).mean()),
                             p_chaotic=float(P[m, 4].mean())))

        # ---- Gradient table: binned by Canyon area fraction (vs fill probability)
        crows = []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (F[:, 5] >= a) & (F[:, 5] < b)
            if m.sum() == 0:
                continue
            crows.append(dict(bin=f"{a:.2f}-{min(b,1):.2f}", n=int(m.sum()),
                              canyon=float(F[m, 5].mean()),
                              fill=float((P[m].argmax(1) == 2).mean()),
                              p_fill=float(P[m, 2].mean())))

        # ---- Correlation
        r_mtd, p_mtd = spearmanr(F[:, 2], P[:, 4])
        r_can, p_can = spearmanr(F[:, 5], P[:, 2])
        hi = F[:, 2] >= 0.10
        lo = F[:, 2] <= 0.005
        if hi.sum() >= 5 and lo.sum() >= 5:
            u_stat, u_p = mannwhitneyu(P[hi, 4], P[lo, 4], alternative="greater")
        else:
            u_p = np.nan

        with open(os.path.join(TAB_DIR, "e9c_mtd_gradient.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["mtd_frac_bin", "n", "mean_mtd_frac", "pred_chaotic_rate", "pred_parallel_rate", "mean_p_chaotic"])
            for r in rows:
                w.writerow([r["bin"], r["n"], f"{r['mtd']:.3f}", f"{r['chaotic']:.3f}",
                            f"{r['parallel']:.3f}", f"{r['p_chaotic']:.4f}"])
            w.writerow([])
            w.writerow(["canyon_frac_bin", "n", "mean_canyon_frac", "pred_fill_rate", "", "mean_p_fill"])
            for r in crows:
                w.writerow([r["bin"], r["n"], f"{r['canyon']:.3f}", f"{r['fill']:.3f}", "", f"{r['p_fill']:.4f}"])
            w.writerow([])
            w.writerow(["spearman_mtd_vs_p_chaotic", f"{r_mtd:.3f}", f"p={p_mtd:.4g}"])
            w.writerow(["spearman_canyon_vs_p_fill", f"{r_can:.3f}", f"p={p_can:.4g}"])
            w.writerow(["MWU p(hi_mtd > lo_mtd, p_chaotic)", f"{u_p:.4g}"])

        # ---- Facies-vs-prediction correlation matrix
        with open(os.path.join(TAB_DIR, "e9c_phase_corr.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["phase"] + [f"rho_{c}" for c in CLASSES] + [f"p_{c}" for c in CLASSES])
            for k in range(6):
                rhos, ps = [], []
                for j in range(N_CLS):
                    r, pv = spearmanr(F[:, k], P[:, j])
                    rhos.append(f"{r:+.3f}"); ps.append(f"{pv:.3g}")
                w.writerow([PHASES[k]] + rhos + ps)

        np.savez(os.path.join(CACHE_DIR, "e9c.npz"), frac=F, prob=P, dens=D)

        print("\n[MTD gradient]")
        for r in rows:
            print(f"  MTD {r['bin']:9s} n={r['n']:3d}  chaotic={r['chaotic']*100:5.1f}%  parallel={r['parallel']*100:5.1f}%")
        print(f"  Spearman(MTD frac, p_chaotic) = {r_mtd:+.3f}  (p={p_mtd:.3g}); MWU p={u_p:.3g}")
        print("\n[Canyon gradient]")
        for r in crows:
            print(f"  Canyon {r['bin']:9s} n={r['n']:3d}  fill={r['fill']*100:5.1f}%")
        print(f"  Spearman(Canyon frac, p_fill) = {r_can:+.3f}  (p={p_can:.3g})")

# =====================================================================
# E9D  geometry mediation analysis
# =====================================================================
def stage_e9d():
    """Geometry mediation analysis (see ``e9d_mediation.py`` in this package)."""
    # -*- coding: utf-8 -*-

    PAR_DIR = os.path.join(CB, "Parihaka")
    CROP_TR, CROP_T = 100, 230
    N_WIN = 500
    RNG = np.random.default_rng(47)     # Same as E9c -> reuse the same window set

    PHASES = {1: "MudstoneA", 2: "MTD", 3: "MudstoneB", 4: "SlopeValley", 5: "Canyon"}
    GEOM = ["density", "cc_mean", "endpoint_r", "orient_R", "horiz_frac", "coherence"]

    def main():
        set_threads()
        seis = np.load(os.path.join(PAR_DIR, "parihaka_seismic.npy"), mmap_mode="r")
        lab = np.load(os.path.join(PAR_DIR, "parihaka_labels.npy"), mmap_mode="r")
        model = make_model(1)

        F, P, G = [], [], []
        tried = 0
        while len(F) < N_WIN and tried < N_WIN * 6:
            tried += 1
            i = int(RNG.integers(0, seis.shape[0]))
            x0 = int(RNG.integers(0, 590 - CROP_TR + 1))
            t0 = int(RNG.integers(0, 1006 - CROP_T + 1))
            lc = np.asarray(lab[i, x0:x0 + CROP_TR, t0:t0 + CROP_T])
            v = lc[lc > 0]
            if v.size < 0.5 * lc.size:
                continue
            fr = np.array([(v == k).mean() for k in range(6)], dtype=float)
            sec = np.asarray(seis[i, x0:x0 + CROP_TR, t0:t0 + CROP_T], dtype=np.float64)
            sk, _ = skel_for_model(sec)
            p = predict_proba(model, normalize_sample(sk)[None])[0]
            g = stats_of(sk)
            F.append(fr); P.append(p)
            G.append([g[k] for k in GEOM])
            if len(F) % 100 == 0:
                print(f"  {len(F)}/{N_WIN}", flush=True)

        F, P, G = np.array(F), np.array(P), np.array(G)
        dom = F[:, 1:].argmax(1) + 1          # Dominant facies 1..5 (valid labels only)
        print(f"[collected] {len(F)} windows")

        rows = []

        def rep(tag, x, y):
            r, pv = spearmanr(x, y)
            rows.append([tag, len(x), f"{r:+.3f}", f"{pv:.3g}"])

        # (1) All samples: geometry vs output
        ih = GEOM.index("horiz_frac"); ie = GEOM.index("endpoint_r"); ir = GEOM.index("orient_R")
        rep("all | horiz_frac -> p_parallel", G[:, ih], P[:, 0])
        rep("all | endpoint_r -> p_chaotic", G[:, ie], P[:, 4])
        rep("all | orient_R -> p_parallel", G[:, ir], P[:, 0])
        rep("all | MTD_frac -> p_chaotic", F[:, 2], P[:, 4])
        rep("all | MTD_frac -> p_parallel", F[:, 2], P[:, 0])

        # (2) Within facies belts: does geometry still matter?
        for ph, name in PHASES.items():
            m = dom == ph
            if m.sum() < 15:
                continue
            rep(f"{name}(n={int(m.sum())}) | horiz_frac -> p_parallel", G[m, ih], P[m, 0])
            rep(f"{name}(n={int(m.sum())}) | endpoint_r -> p_chaotic", G[m, ie], P[m, 4])

        # (3) Explanatory-power comparison (5-fold CV R2 predicting p_parallel)
        kf = KFold(5, shuffle=True, random_state=0)
        Xg = G
        Xp = np.eye(5)[dom - 1]
        r2g = cross_val_score(LinearRegression(), Xg, P[:, 0], cv=kf, scoring="r2").mean()
        r2p = cross_val_score(LinearRegression(), Xp, P[:, 0], cv=kf, scoring="r2").mean()
        r2gp = cross_val_score(LinearRegression(), np.hstack([Xg, Xp]), P[:, 0], cv=kf, scoring="r2").mean()

        with open(os.path.join(TAB_DIR, "e9d_mediation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["comparison", "n", "spearman_rho", "p"])
            for r in rows:
                w.writerow(r)
            w.writerow([])
            w.writerow(["CV R2 (5-fold) predicting p_parallel", "geometry_only", f"{r2g:.3f}"])
            w.writerow(["CV R2 (5-fold) predicting p_parallel", "phase_onehot_only", f"{r2p:.3f}"])
            w.writerow(["CV R2 (5-fold) predicting p_parallel", "geometry+phase", f"{r2gp:.3f}"])

        np.savez(os.path.join(CACHE_DIR, "e9d.npz"), frac=F, prob=P, geom=G, dom=dom)

        print("\n[correlations]")
        for r in rows:
            print(f"  {r[0]:58s} n={r[1]:3d}  rho={r[2]}  p={r[3]}")
        print(f"\n[CV R2 -> p_parallel]  geometry={r2g:.3f}  phase={r2p:.3f}  geom+phase={r2gp:.3f}")

# =====================================================================
# E10  closed-loop experiment
# =====================================================================
def stage_e10():
    """Closed-loop experiment (see ``e10_closedloop.py`` in this package)."""
    # -*- coding: utf-8 -*-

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

# =====================================================================
# E11  geometry diagnostics
# =====================================================================
def stage_e11():
    """Geometry diagnostics: formation dip, canyon-window prototypes, and output-prototype agreement."""
    # -*- coding: utf-8 -*-

    WIN_X, WIN_T = 100, 230

    # ---------------------------------------------------------------- (1) Formation dip
    def dip_of(sk):
        """Structure-tensor tangent angle -> absolute dip from horizontal (degrees, weighted median / mean)"""
        f = ndi.gaussian_filter(sk.astype(np.float64), 1.2)
        gy, gx = np.gradient(f)
        Jxx = ndi.gaussian_filter(gx * gx, 3.0)
        Jyy = ndi.gaussian_filter(gy * gy, 3.0)
        Jxy = ndi.gaussian_filter(gx * gy, 3.0)
        tr = Jxx + Jyy
        coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-12)
        theta_g = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
        ang = np.mod(theta_g + np.pi / 2.0, np.pi)
        w = (coh * sk).ravel()
        a = np.degrees(ang).ravel()
        dip = np.minimum(a, 180.0 - a)          # angle to the horizontal, [0, 90]
        m = w > 0
        if m.sum() < 10:
            return np.nan, np.nan, np.nan
        w, dip = w[m], dip[m]
        order = np.argsort(dip)
        d_s, w_s = dip[order], w[order]
        cw = np.cumsum(w_s) / w_s.sum()
        med = float(d_s[np.searchsorted(cw, 0.5)])
        mean = float((w * dip).sum() / w.sum())
        frac15 = float(w[dip > 15].sum() / w.sum())
        return med, mean, frac15

    def dip_block():
        d = np.load(os.path.join(CACHE_DIR, "e8_target_skels.npz"))
        out = {}
        for name in ("F3", "Penobscot"):
            med, mean, f15 = [], [], []
            for sk in d[name]:
                a, b, c = dip_of(sk)
                if np.isfinite(a):
                    med.append(a); mean.append(b); f15.append(c)
            med, mean, f15 = map(np.array, (med, mean, f15))
            out[name] = dict(n=len(med), med=med, mean=mean, frac15=f15)
            print(f"[dip] {name:10s} n={len(med)}  median={np.median(med):.1f} deg "
                  f"IQR=[{np.percentile(med,25):.1f},{np.percentile(med,75):.1f}] "
                  f"mean={mean.mean():.1f} deg  frac>15 deg={f15.mean():.3f}")
        u = stats.mannwhitneyu(out["F3"]["med"], out["Penobscot"]["med"],
                               alternative="greater")
        print(f"[dip] Mann-Whitney U (F3 > Pen): U={u.statistic:.0f}, p={u.pvalue:.3e}")
        out["mw_p"] = float(u.pvalue)
        return out

    # ------------------------------------------------- (2)(3) Prototypes and distribution tests
    def proto_labels(feats, centz, mu, sd):
        z = (np.asarray(feats, float) - mu) / sd
        d2 = ((z[:, None, :] - centz[None, :, :]) ** 2).sum(2)
        return d2.argmin(1)

    def cosine(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def main():
        set_threads()
        os.makedirs(TAB_DIR, exist_ok=True)
        lines = []

        def emit(s=""):
            print(s)
            lines.append(s)

        emit("=" * 72)
        emit("Geometry diagnostics: formation dip, canyon-window prototypes, and output-prototype agreement")
        emit("=" * 72)

        # ---------- (1) Formation dip
        emit("\n[1] Skeleton tangential dip angle, F3 versus Penobscot (the same 200 crops of 100 x 230 used in E8)")
        dip = dip_block()
        for name in ("F3", "Penobscot"):
            v = dip[name]
            emit(f"  {name:10s} n={v['n']}  median dip={np.median(v['med']):.2f} deg  "
                 f"IQR=[{np.percentile(v['med'],25):.2f}, {np.percentile(v['med'],75):.2f}]  "
                 f"mean={v['mean'].mean():.2f} deg  fraction of pixels >15 deg={v['frac15'].mean():.3f}")
        emit(f"  Mann-Whitney U, one-sided (F3 > Penobscot): p={dip['mw_p']:.2e}")

        # ---------- (2) Canyon-window prototypes
        crops = np.load(os.path.join(CACHE_DIR, "e10_field_crops.npz"), allow_pickle=True)
        prot = np.load(os.path.join(CACHE_DIR, "e10_protos.npz"))
        centz, mu, sd = prot["cent"], prot["mu"], prot["sd"]
        fev = crops["Parihaka_fev"]
        proto = proto_labels(fev, centz, mu, sd)

        lab = np.load(os.path.join(CB, "Parihaka", "parihaka_labels.npy"), mmap_mode="r")
        keys = crops["Parihaka_kev"]
        pl = []
        for row in keys:
            _, ii, x0, t0 = [int(v) if not isinstance(v, str) else v for v in row]
            lc = np.asarray(lab[ii, x0:x0 + WIN_X, t0:t0 + WIN_T])
            v = lc[lc > 0]
            if v.size < 0.5 * lc.size:
                pl.append(-1); continue
            fr = np.bincount(v, minlength=6); fr[0] = 0
            pl.append(int(fr.argmax()))
        pl = np.array(pl)
        canyon = pl == 5
        emit(f"\n[2] Parihaka evaluation windows: n={len(pl)}; canyon windows n={int(canyon.sum())}")
        cc = np.bincount(proto[canyon], minlength=5)
        emit("  Canyon-window prototype composition: " +
             "  ".join(f"{c}={cc[i]}({cc[i]/max(cc.sum(),1)*100:.1f}%)"
                       for i, c in enumerate(CLASSES)))
        emit(f"  Fill prototypes in canyon windows = {cc[2]}; parallel + clinoform = {cc[0]+cc[1]}")
        allc = np.bincount(proto, minlength=5)
        emit("  All evaluation windows: " +
             "  ".join(f"{c}={allc[i]}" for i, c in enumerate(CLASSES)))

        # ---------- (3) Holdout distribution agreement
        emit("\n[3] E10, three training configurations: Parihaka output distribution versus geometric prototype distribution")
        proto_dist = allc / allc.sum()
        rows = {}
        for cfg in ("base", "mix", "holdout"):
            P = np.load(os.path.join(CACHE_DIR, f"e10_eval_{cfg}.npz"))["P_Parihaka"]
            pred = P.argmax(1)
            cnt = np.bincount(pred, minlength=5)
            pd_ = cnt / cnt.sum()
            chi2, pchi = stats.chisquare(cnt, f_exp=proto_dist * cnt.sum())
            cos = cosine(pd_, proto_dist)
            # Per-window agreement and its random baseline (expected agreement = sum p^2)
            agree = float((pred == proto).mean())
            p0 = float((proto_dist ** 2).sum())
            pbin = float(stats.binomtest(int(round(agree * len(pred))), len(pred), p0,
                                         alternative="greater").pvalue)
            # Window bootstrap of the cosine difference against base
            rng = np.random.default_rng(1)
            null = np.array([cosine(rng.multinomial(cnt.sum(), proto_dist) / cnt.sum(),
                                    proto_dist) for _ in range(5000)])
            pperm = float((null >= cos).mean())
            rows[cfg] = dict(pred=pred, dist=pd_, cos=cos, chi2=chi2, pchi=pchi,
                             pperm=pperm, agree=agree, pbin=pbin)
            emit(f"  {cfg:8s} dist=" + "/".join(f"{v:.2f}" for v in pd_) +
                 f"  cos={cos:.3f}  chi2={chi2:.1f} (p={pchi:.2e})"
                 f"  agreement={agree:.3f} (random baseline {p0:.3f}, binomial p={pbin:.1e})")

        # Specificity: is the holdout output closer to Parihaka or to other-survey prototypes?
        for other, key in (("F3", "F3_fev"), ("Penobscot", "Penobscot_fev")):
            o = np.bincount(proto_labels(crops[key], centz, mu, sd), minlength=5)
            od = o / o.sum()
            emit(f"  holdout distribution versus {other} prototype distribution: cos={cosine(rows['holdout']['dist'], od):.3f}")
        emit(f"  holdout distribution versus Parihaka prototype distribution: cos={rows['holdout']['cos']:.3f}")

        # Bootstrap: cosine difference between holdout and base
        rng = np.random.default_rng(2)
        n = len(rows['holdout']['pred'])
        diffs = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            ch = np.bincount(rows['holdout']['pred'][idx], minlength=5) / n
            cb = np.bincount(rows['base']['pred'][idx], minlength=5) / n
            diffs.append(cosine(ch, proto_dist) - cosine(cb, proto_dist))
        diffs = np.array(diffs)
        emit(f"  cos(holdout)-cos(base) = {rows['holdout']['cos']-rows['base']['cos']:+.3f} "
             f"(95% CI [{np.percentile(diffs,2.5):+.3f}, {np.percentile(diffs,97.5):+.3f}])")

        # ---------- (4) T2 mixed probe feasibility
        emit("\n[4] T2 mixed probe (t0 + convolutional features): not evaluated because window-level depth coordinates are unavailable")

        np.savez(os.path.join(CACHE_DIR, "e11_geometry_diagnostics.npz"),
                 dip_F3=dip["F3"]["med"], dip_Pen=dip["Penobscot"]["med"],
                 dip_p=dip["mw_p"], canyon_proto=cc, proto_all=allc,
                 cos_holdout=rows["holdout"]["cos"], pperm_holdout=rows["holdout"]["pperm"],
                 chi2_holdout=rows["holdout"]["chi2"], pchi_holdout=rows["holdout"]["pchi"],
                 agree_holdout=rows["holdout"]["agree"], pbin_holdout=rows["holdout"]["pbin"],
                 agree_base=rows["base"]["agree"], cos_base=rows["base"]["cos"])

        with io.open(os.path.join(TAB_DIR, "e11_geometry_diagnostics.txt"), "w",
                     encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print("\n[saved] tables/e11_geometry_diagnostics.txt, cache/e11_geometry_diagnostics.npz")

# =====================================================================
# E12  mixed-feature probe
# =====================================================================
def stage_e12():
    """Mixed-feature probe (see ``e12_mixed_probe.py`` in this package)."""
    # -*- coding: utf-8 -*-

    N = 150
    SEEDS = [0, 1, 2, 3, 4]
    OUT_CSV = os.path.join(TAB_DIR, "e12_mixed_probe.csv")
    OUT_NPZ = os.path.join(CACHE_DIR, "e12_mixed_probe.npz")

    def balanced_take(y, pool, n, rng):
        take = []
        cls = np.unique(y[pool])
        per = {int(k): n // len(cls) + (1 if i < n % len(cls) else 0)
               for i, k in enumerate(cls)}
        for k in cls:
            pk = pool[y[pool] == k]
            take += list(rng.choice(pk, min(per[int(k)], len(pk)), replace=False))
        return np.array(take)

    def bacc(p, y):
        return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))

    def probe(F, y, itr, ite, seed):
        rng = np.random.default_rng(seed)
        take = balanced_take(y, itr, N, rng)
        sc = StandardScaler().fit(F[take])
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
        clf.fit(sc.transform(F[take]), y[take])
        p = clf.predict(sc.transform(F[ite]))
        return bacc(p, y[ite])

    def frozen_feats(X, model, tag):
        ex = FeatureExtractor(model)
        t0 = time.time()
        F = []
        for s in range(0, len(X), 32):
            xb = torch.from_numpy(np.asarray(X[s:s + 32], dtype=np.float32))[:, None]
            F.append(ex(xb))
        ex.close()
        F = np.concatenate(F, 0)
        print(f"[feat] {tag:5s} {F.shape} ({time.time() - t0:.0f}s)", flush=True)
        return F.astype(np.float32)

    def main():
        set_threads()
        d = pen_build()
        y = d["y"]
        iid = d["iid"]
        t0 = d["t0"].astype(np.float64)
        x0 = d["x0"].astype(np.float64)
        itr, ite = pen_split_idx(iid)
        print(f"train {len(itr)}  test {len(ite)}", flush=True)

        model = make_model(1)
        F_skel = frozen_feats(d["skel"], model, "skel")
        F_amp = frozen_feats(d["amp"], model, "amp")

        pos = np.stack([t0, x0], 1)
        # Normalise by window height so the position prior has interpretable units
        pos = pos / np.array([128.0, 128.0])

        blocks = {
            "skel": F_skel,
            "amp": F_amp,
            "t0": pos[:, :1],
            "t0+x0": pos,
            "skel+t0": np.concatenate([F_skel, pos[:, :1]], 1),
            "skel+t0+x0": np.concatenate([F_skel, pos], 1),
            "amp+t0": np.concatenate([F_amp, pos[:, :1]], 1),
        }

        rows, store = [], {}
        for name, F in blocks.items():
            vals = [probe(F, y, itr, ite, s) for s in SEEDS]
            vals = np.array(vals)
            store[name] = vals
            print(f"  {name:12s} bAcc={vals.mean():.3f}±{vals.std():.3f}", flush=True)

        # "Few convolutional features": PCA-16 fitted on the training folds, then concatenated with t0
        vals = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            take = balanced_take(y, itr, N, rng)
            pca = PCA(n_components=16, random_state=0).fit(F_skel[take])
            Fm = np.concatenate([pca.transform(F_skel), pos[:, :1]], 1)
            sc = StandardScaler().fit(Fm[take])
            clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
            clf.fit(sc.transform(Fm[take]), y[take])
            vals.append(bacc(clf.predict(sc.transform(Fm[ite])), y[ite]))
        vals = np.array(vals)
        store["skel16+t0"] = vals
        print(f"  {'skel16+t0':12s} bAcc={vals.mean():.3f}±{vals.std():.3f}", flush=True)

        for name, vals in store.items():
            rows.append(dict(probe=name, n_per_class=N // 3, seeds=len(SEEDS),
                             bAcc_mean=round(float(vals.mean()), 4),
                             bAcc_sd=round(float(vals.std()), 4)))

        os.makedirs(TAB_DIR, exist_ok=True)
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(OUT_NPZ, **store)
        print("saved", OUT_CSV)

# =====================================================================
# FIGURES
# =====================================================================
def run_figures(names=None):
    """Draw the figures listed in ``names`` (default: all twelve)."""
    for name in (names or FIGURES):
        globals()[name]()

# -*- coding: utf-8 -*-

matplotlib.use("Agg")

# ----------------------------------------------------------------- style
W = 6.10                                     # print width in inches (15.5 cm)
INK = "#22252A"
GRID = "#DCDFE3"
MUTED = "#9AA0A6"

# colour-blind safe (Okabe-Ito / Paul Tol)
C_DOM = {"cigFacies": "#4477AA", "F3": "#CC3311", "Penobscot": "#009988",
         "Parihaka": "#EE7733"}
C_CLS = ["#4477AA", "#EE7733", "#228833", "#CCBB44", "#9E9E9E"]
C_ALT = ["#4477AA", "#CC3311", "#EE7733", "#009988", "#AA3377"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7.2,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.7,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
    "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.45,
    "figure.dpi": 150, "savefig.dpi": 600,
    "savefig.pad_inches": 0.02,
    "hatch.linewidth": 0.45,
})

RNG = np.random.default_rng(5)
FIGURES = ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6",
       "fig7", "fig8", "fig9", "fig10", "fig11", "fig12"]

# ----------------------------------------------------------------- helpers
def read_csv(name):
    p = os.path.join(TAB_DIR, name)
    if not os.path.exists(p):
        print(f"[warn] missing {p}")
        return None
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"), bbox_inches="tight",
                dpi=600, facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"), bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"[saved] {name}")

def head(ax, s, title=None, pad=2.5):
    """Bold panel letter with a short left-aligned caption."""
    txt = rf"$\bf{{({s})}}$" + (f" {title}" if title else "")
    ax.set_title(txt, loc="left", pad=pad, fontsize=7.2, color=INK)

def tidy(ax, grid="y"):
    if grid in ("y", "both"):
        ax.yaxis.grid(True)
    if grid in ("x", "both"):
        ax.xaxis.grid(True)
    ax.tick_params(direction="out", pad=1.4)

def tcol(bg):
    """Readable text colour on a given background."""
    r, g, b = mcolors.to_rgb(bg)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else INK

def class_legend(fig, ncol=5, y=0.004, fontsize=6.2):
    handles = [Patch(facecolor=C_CLS[k], edgecolor="none", label=CLASSES[k])
               for k in range(N_CLS)]
    return fig.legend(handles=handles, ncol=ncol, loc="lower center",
                      bbox_to_anchor=(0.5, y), fontsize=fontsize, frameon=False,
                      columnspacing=1.1, handlelength=1.2, handletextpad=0.5)

def img_panel(ax, arr, invert=False, lo=2, hi=98, letter=None):
    a = np.asarray(arr, dtype=float)
    h, w = a.shape
    if invert:
        ax.imshow(a, cmap="gray_r", vmin=0, vmax=max(a.max(), 1e-9),
                  interpolation="nearest", aspect="auto")
    else:
        v0, v1 = np.percentile(a, [lo, hi])
        ax.imshow(a, cmap="gray", vmin=v0, vmax=max(v1, v0 + 1e-9),
                  interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.4); s.set_color("#8A8F96")
    if letter:
        ax.text(0.04, 0.94, f"({letter})", transform=ax.transAxes, ha="left", va="top",
                fontsize=7.0, fontweight="bold", color="k", zorder=20,
                bbox=dict(boxstyle="square,pad=0.14", facecolor="white",
                          edgecolor="none", alpha=0.80))

def scalebar(ax, frac=0.217, label="50 traces"):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xa = x1 - 0.05 * (x1 - x0)
    xb = xa - frac * (x1 - x0)
    y = max(y0, y1) - 0.075 * abs(y1 - y0)
    ax.plot([xb, xa], [y, y], color="w", lw=2.4, solid_capstyle="butt", zorder=15)
    ax.plot([xb, xa], [y, y], color="k", lw=0.9, solid_capstyle="butt", zorder=16)
    ax.text((xa + xb) / 2, y - 0.02 * abs(y1 - y0), label, color="k", fontsize=5.2,
            ha="center", va="bottom", zorder=17,
            bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none",
                      alpha=0.78))

def runs(seq):
    out, s = [], 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[s]:
            out.append((s, i - s, int(seq[s])))
            s = i
    return out

# ----------------------------------------------------------------- Fig 1
def fig1():
    """Source samples and target surveys: amplitude versus skeleton."""
    items = source_valid_items()
    by_cls = {}
    for p, y in items:
        by_cls.setdefault(y, []).append(p)
    f3, _ = load_f3()
    pen, _ = load_penobscot()

    # Field panels: one 100-trace x 100-sample window per survey, drawn as
    # (time, trace) so the reflectors run horizontally, exactly as the model sees
    # them. Amplitude and skeleton are then rendered in the same frame -- the
    # pipeline returns (time, trace), so the amplitude window is transposed once
    # for display and the two panels of a pair line up pixel for pixel.
    NW = 100
    i3 = int(RNG.integers(0, f3.shape[0]))
    ip = int(RNG.integers(0, pen.shape[0]))
    sec3 = np.asarray(f3[i3], dtype=float)[300:300 + NW, 100:100 + NW]   # (trace, time)
    sk3, _ = skel_for_model(sec3)                                        # -> (time, trace)
    wf = sec3.T
    secp = np.asarray(pen[ip], dtype=float)[100:100 + NW, 300:300 + NW]   # (trace, time)
    skp, _ = skel_for_model(secp)
    wp = secp.T

    # figure height is fixed so each of the eight panels comes out at 1.333 in
    PW, HGAP = 1.333, 0.26
    fig = plt.figure(figsize=(W, (2 + HGAP) * PW / 0.918))
    gs = fig.add_gridspec(2, 4, left=0.088, right=0.998, top=0.930, bottom=0.012,
                          height_ratios=[1, 1], wspace=0.055, hspace=HGAP)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)]

    # the whole top row is source domain: four of the five cigFacies classes
    for j, c in enumerate([0, 4, 1, 3]):          # parallel, chaotic, clinoform, hummocky
        img_panel(ax[0][j], load_dat(by_cls[c][j]), invert=True, letter="abcd"[j])
        ax[0][j].set_title(CLASSES[c], fontsize=7.0, pad=2.0, color=INK)

    img_panel(ax[1][0], wf, letter="e"); scalebar(ax[1][0], frac=0.25, label="25 traces")
    img_panel(ax[1][1], sk3, invert=True, letter="f")
    img_panel(ax[1][2], wp, letter="g"); scalebar(ax[1][2], frac=0.25, label="25 traces")
    img_panel(ax[1][3], skp, invert=True, letter="h")
    for j, t in enumerate(["F3, amplitude", "F3, skeleton",
                           "Penobscot, amplitude", "Penobscot, skeleton"]):
        ax[1][j].set_title(t, fontsize=7.0, pad=2.0)

    fig.text(0.016, 0.727, "Source domain (cigFacies)", rotation=90, va="center",
             ha="center", fontsize=6.6, color=C_DOM["cigFacies"], fontweight="bold")
    fig.text(0.016, 0.215, "Target surveys", rotation=90, va="center", ha="center",
             fontsize=6.6, color=C_DOM["F3"], fontweight="bold")
    fig.add_artist(Line2D([0.048, 0.048], [0.530, 0.924], color=C_DOM["cigFacies"],
                          lw=1.4, transform=fig.transFigure, solid_capstyle="butt"))
    fig.add_artist(Line2D([0.048, 0.048], [0.018, 0.412], color=C_DOM["F3"],
                          lw=1.4, transform=fig.transFigure, solid_capstyle="butt"))
    save(fig, "fig1_domains")

# ----------------------------------------------------------------- Fig 2
def fig2():
    """Zero-shot diagnostics: class share, confidence, along-survey behaviour."""
    files = [("cigFacies", os.path.join(CACHE_DIR, "e1_source.npz")),
             ("F3", os.path.join(CACHE_DIR, "e1_f3.npz")),
             ("Penobscot", os.path.join(CACHE_DIR, "e1_pen.npz"))]
    if not all(os.path.exists(f) for _, f in files):
        print("[warn] fig2 needs e1 cache"); return

    fig, ax = plt.subplots(1, 3, figsize=(W, 1.90),
                           gridspec_kw={"width_ratios": [1.1, 1.0, 1.35]})
    fig.subplots_adjust(left=0.078, right=0.986, top=0.845, bottom=0.245, wspace=0.30)

    xs = np.arange(N_CLS)
    for k, (name, f) in enumerate(files):
        d = np.load(f)
        dist = np.bincount(d["pred"], minlength=N_CLS) / len(d["pred"])
        ax[0].bar(xs + (k - 1) * 0.26, dist, 0.245, color=C_DOM[name], alpha=0.95,
                  edgecolor="white", linewidth=0.4, label=name, zorder=3)
        ax[1].hist(d["prob"].max(1), bins=np.linspace(0.3, 1.0, 36), histtype="step",
                   lw=1.05, color=C_DOM[name], label=name, density=True, zorder=3)
    rnd = np.load(os.path.join(CACHE_DIR, "e1_random.npz"))
    ax[1].hist(rnd["prob"].max(1), bins=np.linspace(0.3, 1.0, 36), histtype="step",
               lw=0.9, ls=(0, (3, 2)), color="0.35", label="_nolegend_",
               density=True, zorder=2)
    ax[1].annotate("random init\n(all at 1.0)", xy=(0.985, 16), xytext=(0.60, 12),
                   fontsize=5.4, color="0.30", ha="left", va="center",
                   arrowprops=dict(arrowstyle="->", lw=0.6, color="0.45",
                                   shrinkA=2, shrinkB=2))

    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([c[:4] for c in CLASSES], rotation=30, ha="right")
    ax[0].set_ylabel("share of sections")
    ax[0].set_ylim(0, 1.10); ax[0].set_xlim(-0.62, 5.05)
    ax[0].axhline(1 / N_CLS, ls=(0, (3, 2)), lw=0.7, color="0.45", zorder=2)
    ax[0].text(4.42, 1 / N_CLS + 0.012, "chance", fontsize=5.6, color="0.35", ha="left")
    ax[0].legend(loc="upper right", handlelength=1.0, borderpad=0.1, labelspacing=0.2,
                 handletextpad=0.4)
    head(ax[0], "a", "class share"); tidy(ax[0])

    ax[1].set_xlabel("max softmax confidence")
    ax[1].set_ylabel("density")
    ax[1].set_xlim(0.3, 1.015)
    ax[1].set_yscale("log"); ax[1].set_ylim(2e-3, 30)
    head(ax[1], "b", "confidence"); tidy(ax[1])

    pf = np.load(os.path.join(CACHE_DIR, "e1_f3.npz"))["pred"]
    pp = np.load(os.path.join(CACHE_DIR, "e1_pen.npz"))["pred"]
    for row, (p, nm) in enumerate([(pp, "Penobscot"), (pf, "F3")]):
        for start, length, val in runs(p):
            ax[2].broken_barh([(start, length)], (row - 0.26, 0.52),
                              facecolors=C_CLS[val], edgecolor="none")
        top = int(np.bincount(p, minlength=N_CLS).argmax())
        ax[2].text(len(p) + 10, row, f"{np.mean(p == top):.0%} {CLASSES[top][:4]}",
                   va="center", fontsize=6.0, color=C_CLS[top])
    ax[2].set_yticks([0, 1]); ax[2].set_yticklabels(["Penobscot", "F3"])
    ax[2].set_ylim(-0.58, 1.58)
    ax[2].set_xlim(0, max(len(pf), len(pp)) * 1.32)
    ax[2].set_xlabel("section index")
    head(ax[2], "c", "prediction along the survey")
    tidy(ax[2], grid="x"); ax[2].yaxis.grid(False)
    save(fig, "fig2_zeroshot")

# ----------------------------------------------------------------- Fig 3
def fig3():
    """Skeleton geometry statistics of the three surveys (the six statistics of Table 5)."""
    d = np.load(os.path.join(CACHE_DIR, "e2_stats.npz"))
    doms = ["cigFacies", "F3", "Penobscot"]
    metrics = [("density", "density", "fraction of px"),
               ("cc_mean", "component size", "px"),
               ("endpoint_r", "fragmentation", "endpoints / px"),
               ("orient_R", "orientation $R$", "$R$"),
               ("horiz_frac", "horizontal fraction", "fraction of px"),
               ("coherence", "mean coherence", "")]
    fig, axs = plt.subplots(2, 3, figsize=(W, 2.85))
    fig.subplots_adjust(left=0.075, right=0.992, top=0.910, bottom=0.115,
                        wspace=0.42, hspace=0.62)
    ax = axs.ravel()

    for k, (m, title, unit) in enumerate(metrics):
        data = [d[f"{dm}__{m}"] for dm in doms]
        bp = ax[k].boxplot(data, widths=0.50, showfliers=False, patch_artist=True,
                           medianprops=dict(color="white", lw=1.0),
                           whiskerprops=dict(lw=0.75), capprops=dict(lw=0.75),
                           boxprops=dict(lw=0.55))
        for b, dm in zip(bp["boxes"], doms):
            b.set_facecolor(C_DOM[dm]); b.set_alpha(0.88); b.set_edgecolor(INK)
        for i, v in enumerate(data):
            ax[k].scatter(i + 1 + RNG.normal(0, 0.052, len(v)), v, s=1.6, color="k",
                          alpha=0.26, linewidths=0, zorder=4)
        ax[k].set_xticks(range(1, 4))
        ax[k].set_xticklabels(["cigFacies", "F3", "Penobscot"], rotation=26,
                              ha="right", fontsize=5.8)
        if unit:
            ax[k].set_ylabel(unit)
        head(ax[k], "abcdef"[k], title)
        tidy(ax[k])
        if m == "orient_R":
            ax[k].set_ylim(0.15, 1.03)
        elif m in ("horiz_frac", "coherence"):
            ax[k].set_ylim(0.0, 1.03)
    save(fig, "fig3_skeleton_stats")

# ----------------------------------------------------------------- Fig 4
def fig4():
    """Passband scale factor k: skeleton density and output distribution (F3).

    The per-class output distribution and e1b_dtsweep.csv come from the same E1b
    run: the former is cached in Input_Data/derived_cache/e1b_crops.npz (key
    f3_dt{k}_prob), the latter is its per-class summary, so the two agree.
    """
    rows = read_csv("e1b_dtsweep.csv")
    if rows is None:
        return
    cache_f = os.path.join(CACHE_DIR, "e1b_crops.npz")
    if not os.path.exists(cache_f):
        print("[skip] fig4 needs e1b_crops.npz for the per-class shares")
        return
    z = np.load(cache_f)
    ks = np.array([float(r["k"]) for r in rows])
    xt = sorted(set(ks))
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.05),
                           gridspec_kw={"width_ratios": [1.0, 1.02]})
    fig.subplots_adjust(left=0.095, right=0.845, top=0.855, bottom=0.215, wspace=0.40)

    ax[0].axhspan(0.089 - 0.0035, 0.089 + 0.0035, color=C_DOM["cigFacies"],
                  alpha=0.13, lw=0, zorder=1)
    ax[0].axhline(0.089, ls=(0, (3, 2)), lw=0.8, color=C_DOM["cigFacies"], zorder=2)
    ax[0].plot(ks, [float(r["mean_density"]) for r in rows], "o-", ms=3.4, lw=1.2,
               color=C_DOM["F3"], mec="white", mew=0.5, zorder=3)
    ax[0].text(xt[0], 0.089 + 0.0055, "training density 0.089", fontsize=5.9,
               color=C_DOM["cigFacies"], ha="left", va="bottom")
    ax[0].set_xticks(xt)
    ax[0].set_xticklabels([f"{v:g}" for v in xt])
    ax[0].set_xlim(xt[0] - 0.35, xt[-1] + 0.35)
    ax[0].set_ylim(0.079, 0.128)
    ax[0].set_xlabel("passband scale factor $k$")
    ax[0].set_ylabel("skeleton density")
    head(ax[0], "a", "density"); tidy(ax[0], grid="both")

    # ---- panel (b): horizontal stacked shares, one row per k
    for i, k in enumerate(xt):
        P = z[f"f3_dt{k}_prob"]
        dist = np.bincount(P.argmax(1), minlength=N_CLS) / len(P)
        y = len(xt) - 1 - i
        left = 0.0
        for c in range(N_CLS):
            if dist[c] <= 0.002:
                continue
            ax[1].barh(y, dist[c], left=left, height=0.60, color=C_CLS[c],
                       edgecolor="white", linewidth=0.35, zorder=3)
            if dist[c] >= 0.09:
                ax[1].text(left + dist[c] / 2, y, f"{dist[c] * 100:.0f}",
                           ha="center", va="center", fontsize=5.4,
                           color=tcol(C_CLS[c]), zorder=4)
            left += dist[c]
    ax[1].set_yticks(np.arange(len(xt)))
    ax[1].set_yticklabels([f"{v:g}" for v in xt][::-1])
    ax[1].set_ylim(-0.55, len(xt) - 0.05)
    ax[1].set_xlim(0, 1.0)
    ax[1].set_xlabel("prediction share")
    ax[1].set_ylabel("passband scale factor $k$")
    ax[1].axvline(0.5, ls=(0, (1, 2)), lw=0.6, color="0.55", zorder=1)
    hd = [Patch(facecolor=C_CLS[c], edgecolor="none", label=CLASSES[c])
          for c in range(N_CLS)]
    lg = ax[1].legend(handles=hd, loc="upper left", bbox_to_anchor=(1.015, 1.02),
                      ncol=1, frameon=False, fontsize=5.4, handlelength=0.9,
                      labelspacing=0.32, handletextpad=0.4, borderpad=0.0)
    lg.set_zorder(6)
    head(ax[1], "b", "output distribution"); tidy(ax[1], grid="x")
    save(fig, "fig4_dt_coupling")

# ----------------------------------------------------------------- Fig 5
def fig5():
    """Controlled perturbation curves of the source-domain samples."""
    rows = read_csv("e3_perturbation.csv")
    if rows is None:
        return
    fam = {}
    for r in rows:
        fam.setdefault((r["family"], r["tag"]), []).append(r)

    fig, axs = plt.subplots(2, 2, figsize=(W, 3.75))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.925, bottom=0.195,
                        wspace=0.24, hspace=0.52)
    ax = axs.ravel()
    panels = [("rotate", "rot", "rotation angle (deg)", "orient_R", "rotation"),
              ("gaps", "gap", "gap injection ratio", "endpoint_r", "gap injection"),
              ("scale", "scl", "vertical rescale factor", None, "vertical rescale"),
              ("thick", "thk", "dilation (+) / erosion (-)", None, "thickness")]
    offsets = {"Penobscot": (44, -11), "F3": (-12, -8)}

    try:
        st = np.load(os.path.join(CACHE_DIR, "e2_stats.npz"))
        marks = {"gaps": {"Penobscot": float(np.mean(st["Penobscot__endpoint_r"])),
                          "F3": float(np.mean(st["F3__endpoint_r"]))}}
    except Exception:
        marks = {}

    for k, (famk, tag, xlab, statx, title) in enumerate(panels):
        rs = sorted(fam.get((famk, tag), []), key=lambda r: float(r["level"]))
        if not rs:
            continue
        x = [float(r["level"]) for r in rs]
        ax[k].plot(x, [float(r["OA"]) for r in rs], "o-", ms=3.0, lw=1.2,
                   color=C_ALT[0], mec="white", mew=0.5, label="overall acc.", zorder=5)
        ax[k].plot(x, [float(r["bAcc"]) for r in rs], "s--", ms=2.8, lw=1.0,
                   color=C_ALT[1], mec="white", mew=0.5, label="balanced acc.", zorder=5)
        for ci, cls in enumerate(["rec_parallel", "rec_clinoform", "rec_chaotic"]):
            ax[k].plot(x, [float(r[cls]) for r in rs], "-", lw=0.85, alpha=0.8,
                       color=C_CLS[[0, 1, 4][ci]], label=cls.replace("rec_", ""), zorder=3)
        if statx and famk in marks:
            es = [float(r[statx]) for r in rs]
            bx = [float(r["bAcc"]) for r in rs]
            for dm, v in marks[famk].items():
                if v <= min(es):
                    x_star, yv = x[0], bx[0]
                elif v >= max(es):
                    x_star, yv = x[-1], bx[-1]
                else:
                    x_star = float(np.interp(v, es, x))
                    yv = float(np.interp(x_star, x, bx))
                ax[k].vlines(x_star, 0, yv, colors="0.45", linestyles=(0, (2, 2)),
                             lw=0.7, zorder=6)
                ax[k].scatter([x_star], [yv], marker="*", s=85, zorder=8,
                              color=C_DOM[dm], edgecolor="k", linewidths=0.35)
            # Fragmentation nearly coincides for the two surveys here, so the markers overlap; use one combined label
            # Place it in the empty lower-left of the panel so the two labels do not overlap.
            lab = "  ·  ".join(f"{d} {marks[famk][d]:.2f}"
                               for d in ("F3", "Penobscot") if d in marks[famk])
            ax[k].text(0.035, 0.10, "targets  $r_e$ = " + lab, fontsize=5.4,
                       color="0.30", ha="left", va="bottom", zorder=9,
                       transform=ax[k].transAxes)
        ax[k].set_xlabel(xlab)
        ax[k].set_ylim(-0.03, 1.10)
        head(ax[k], "abcd"[k], title); tidy(ax[k])
        if k % 2 == 0:
            ax[k].set_ylabel("score")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6.2,
               bbox_to_anchor=(0.5, 0.012), columnspacing=1.4, handlelength=1.5,
               handletextpad=0.5)
    save(fig, "fig5_perturbation")

# ----------------------------------------------------------------- Fig 6 (S1)
def fig6():
    """Representation ablation on the interval-window task."""
    rows = read_csv("e4_probe.csv")
    if rows is None:
        return
    modes = ["skel", "amp", "skel_amp", "skel_dip", "all"]
    labels = {"skel": "skeleton", "amp": "amplitude", "skel_amp": "skeleton + amplitude",
              "skel_dip": "skeleton + dip", "all": "all three"}
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95))
    fig.subplots_adjust(left=0.085, right=0.988, top=0.845, bottom=0.265, wspace=0.30)
    ax = axs.ravel()

    for i, m in enumerate(modes):
        xs, ms, ss = [], [], []
        for r in rows:
            if r["mode"] == m and r["n_train"] and r["n_train"].isdigit() \
                    and int(r["n_train"]) <= 800:
                xs.append(int(r["n_train"]))
                vals = ([float(x) for x in r["test_bAcc"].split(",")]
                        if "," in r["test_bAcc"] else [float(r["test_bAcc"])])
                ms.append(np.mean(vals)); ss.append(np.std(vals))
        o = np.argsort(xs)
        ax[0].errorbar(np.array(xs)[o], np.array(ms)[o], yerr=np.array(ss)[o],
                       marker="o", ms=3.0, lw=1.05, capsize=1.6, elinewidth=0.7,
                       label=labels[m], color=C_ALT[i], mec="white", mew=0.4)
    ax[0].axhline(1 / 3, ls=(0, (3, 2)), lw=0.7, color="0.45")
    ax[0].text(8, 0.345, "chance", fontsize=5.6, color="0.4")
    ax[0].set_xscale("log"); ax[0].set_xlabel("labelled windows")
    ax[0].set_ylabel("balanced accuracy"); ax[0].set_ylim(0.25, 0.90)
    head(ax[0], "a", "frozen-feature probe"); tidy(ax[0])

    ft = read_csv("e4_finetune.csv")
    if ft:
        for i, m in enumerate(modes):
            pts = {}
            for r in ft:
                if r["mode"] == m:
                    pts.setdefault(int(r["n_shot"]), []).append(float(r["bAcc"]))
            if pts:
                xs = sorted(pts)
                ax[1].errorbar(xs, [np.mean(pts[x]) for x in xs],
                               yerr=[np.std(pts[x]) for x in xs], marker="s", ms=3.0,
                               lw=1.05, capsize=1.6, elinewidth=0.7, label=labels[m],
                               color=C_ALT[i], mec="white", mew=0.4)
        ax[1].axhline(1 / 3, ls=(0, (3, 2)), lw=0.7, color="0.45")
        ax[1].set_xscale("log"); ax[1].set_xlabel("labelled windows")
        ax[1].set_ylabel("balanced accuracy"); ax[1].set_ylim(0.20, 0.82)
        head(ax[1], "b", "few-shot fine-tune"); tidy(ax[1])

    sc = read_csv("e4_scratch.csv")
    if sc:
        agg = {}
        for r in sc:
            agg.setdefault(r["mode"], []).append(float(r["bAcc"]))
        avail = [m for m in modes if m in agg]
        vals = [np.mean(agg[m]) for m in avail]
        errs = [np.std(agg[m]) for m in avail]
        ax[2].bar(range(len(avail)), vals, 0.60, yerr=errs, capsize=2,
                  color=[C_ALT[modes.index(m)] for m in avail], edgecolor="white",
                  linewidth=0.5, error_kw=dict(elinewidth=0.7, capthick=0.7))
        for i, v in enumerate(vals):
            ax[2].text(i, v + 0.035, f"{v:.2f}", ha="center", fontsize=5.8)
        ax[2].set_xticks(range(len(avail)))
        ax[2].set_xticklabels(["skel", "amp", "all"][:len(avail)], rotation=0)
        ax[2].set_ylim(0, 1.05); ax[2].set_ylabel("balanced accuracy")
        head(ax[2], "c", "from-scratch CNN"); tidy(ax[2])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.0, frameon=False,
               bbox_to_anchor=(0.5, 0.002), columnspacing=1.0, handlelength=1.5,
               handletextpad=0.45)
    save(fig, "fig6_representation")

# ----------------------------------------------------------------- Fig 7
def fig7():
    """Position-only baselines."""
    rows = read_csv("e5_position_prior.csv")
    if rows is None:
        return
    rows = sorted(rows, key=lambda r: float(r["bAcc"]))
    names = [r["feature"] for r in rows]
    vals = [float(r["bAcc"]) for r in rows]
    fig, ax = plt.subplots(figsize=(W, 2.00))
    fig.subplots_adjust(left=0.190, right=0.988, top=0.895, bottom=0.225)

    cols = [C_DOM["F3"] if "t0" in n else MUTED for n in names]
    y = np.arange(len(names))
    ax.barh(y, vals, height=0.60, color=cols, edgecolor="white", linewidth=0.5, zorder=3)
    for yi, v in zip(y, vals):
        inside = v > 0.55
        ax.text(v - 0.012 if inside else v + 0.012, yi, f"{v:.3f}", va="center",
                ha="right" if inside else "left", fontsize=6.4,
                color="white" if inside else INK)
    ax.axvline(1 / 3, ls=(0, (3, 2)), lw=0.8, color="0.40", zorder=4)
    ax.text(1 / 3 + 0.01, len(names) - 0.30, "chance 0.333", fontsize=5.8, color="0.35")
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, 1.06); ax.set_xlabel("balanced accuracy (3 interval classes)")
    ax.set_ylim(-0.6, len(names) - 0.15)
    ax.xaxis.grid(True)
    ax.tick_params(direction="out", pad=1.6)
    # keep the printed width identical to the other figures (tight bbox otherwise
    # crops this single-panel figure to its content)
    fig.add_artist(Line2D([0.002, 0.998], [0.5, 0.5], lw=0.01, color="white",
                          transform=fig.transFigure))
    save(fig, "fig7_position_prior")

# ----------------------------------------------------------------- Fig 8 (S2)
def fig8():
    """Depth-balanced continuity task."""
    pr = read_csv("e6_continuity_probe.csv")
    ft = read_csv("e6_continuity_ft.csv")
    if pr is None and ft is None:
        print("[warn] fig8 needs e6 tables"); return
    modes = ["skel", "amp", "skel_amp"]
    labels = {"skel": "skeleton", "amp": "amplitude", "skel_amp": "skeleton + amplitude"}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.00))
    fig.subplots_adjust(left=0.092, right=0.985, top=0.845, bottom=0.275, wspace=0.26)
    ax = axs.ravel()

    if pr:
        ax[0].axhspan(0.45, 0.55, color="0.85", alpha=0.55, lw=0, zorder=1)
        for i, m in enumerate(modes):
            pts = {}
            for r in pr:
                if r["mode"] == m and r["n"] not in ("full", ""):
                    pts.setdefault(int(r["n"]), []).append(float(r["bAcc"]))
            if pts:
                xs = sorted(pts)
                ax[0].errorbar(xs, [np.mean(pts[x]) for x in xs],
                               yerr=[np.std(pts[x]) for x in xs], marker="o", ms=2.9,
                               lw=1.1, capsize=1.5, elinewidth=0.7, label=labels[m],
                               color=C_ALT[i], mec="white", mew=0.4, zorder=4)
        full = {r["mode"]: float(r["bAcc"]) for r in pr if r["n"] == "full"}
        for m, v in full.items():
            ax[0].scatter([2200], [v], marker="*", s=70, color=C_ALT[modes.index(m)],
                          edgecolor="k", linewidths=0.35, zorder=6, clip_on=False)
            ax[0].annotate(f"{v:.2f}", (2200, v), textcoords="offset points",
                           xytext=(0, -9), fontsize=5.4, ha="center",
                           color=C_ALT[modes.index(m)])
        ax[0].set_xscale("log"); ax[0].set_xlim(6, 4000)
        ax[0].set_xlabel("labelled windows (full = all)")
        ax[0].set_ylabel("balanced accuracy"); ax[0].set_ylim(0.33, 0.60)
        ax[0].text(8, 0.505, "chance band", fontsize=5.4, color="0.45", va="bottom")
        head(ax[0], "a", "linear probe"); tidy(ax[0])
    if ft:
        ax[1].axhspan(0.45, 0.55, color="0.85", alpha=0.55, lw=0, zorder=1)
        for i, m in enumerate(modes):
            pts = {}
            for r in ft:
                if r["mode"] == m:
                    pts.setdefault(int(r["n_shot"]), []).append(float(r["bAcc"]))
            if pts:
                xs = sorted(pts)
                ax[1].errorbar(xs, [np.mean(pts[x]) for x in xs],
                               yerr=[np.std(pts[x]) for x in xs], marker="s", ms=2.9,
                               lw=1.1, capsize=1.5, elinewidth=0.7, label=labels[m],
                               color=C_ALT[i], mec="white", mew=0.4, zorder=4)
        ax[1].set_xscale("log"); ax[1].set_xlim(15, 400)
        ax[1].set_xlabel("labelled windows")
        ax[1].set_ylabel("balanced accuracy"); ax[1].set_ylim(0.33, 0.60)
        head(ax[1], "b", "few-shot fine-tune"); tidy(ax[1])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.2, frameon=False,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.6, handlelength=1.8)
    save(fig, "fig8_continuity")

# ----------------------------------------------------------------- Fig 9 (S3)
def fig9():
    """Skeletonization-operator ablation."""
    geo = read_csv("e8a_operator.csv")
    zs = read_csv("e8a_operator_zeroshot.csv")
    if geo is None:
        print("[warn] fig9 needs e8a tables"); return
    ops = []
    for r in geo:
        if r["op"] not in ops:
            ops.append(r["op"])
    short = [o.split(" ", 1)[1] for o in ops]
    x = np.arange(len(ops))
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.15),
                            gridspec_kw={"width_ratios": [1.05, 1, 1]})
    fig.subplots_adjust(left=0.095, right=0.988, top=0.845, bottom=0.335, wspace=0.30)
    ax = axs.ravel()

    wd = 0.36
    for k, dom in enumerate(["F3", "Penobscot"]):
        vals = [next(float(r["endpoint_r"]) for r in geo if r["op"] == o and r["domain"] == dom)
                for o in ops]
        ax[0].bar(x + (k - 0.5) * wd, vals, wd, color=C_DOM[dom], alpha=0.95,
                  edgecolor="white", linewidth=0.35, label=dom, zorder=3)
    ax[0].axhline(0.125, ls=(0, (3, 2)), lw=0.85, color="k", zorder=4)
    ax[0].text(0.02, 0.140, "source reference", fontsize=5.6, ha="left")
    ax[0].set_xticks(x); ax[0].set_xticklabels(short, rotation=34, ha="right", fontsize=6.0)
    ax[0].set_ylabel("fragmentation (endpoints / px)")
    head(ax[0], "a", "geometry")
    lg = ax[0].legend(loc="upper left", fontsize=5.9, handlelength=1.1,
                      handletextpad=0.4, labelspacing=0.25, borderpad=0.15,
                      frameon=False)
    lg.get_frame().set_visible(False)
    tidy(ax[0])

    if zs:
        for k, dom in enumerate(["F3", "Penobscot"]):
            bot = np.zeros(len(ops))
            for ci, c in enumerate(CLASSES):
                vals = np.array([next(float(r[c]) for r in zs
                                      if r["op"] == o and r["domain"] == dom)
                                 for o in ops])
                ax[k + 1].bar(x, vals, 0.64, bottom=bot, color=C_CLS[ci],
                              edgecolor="white", linewidth=0.35, zorder=3)
                for xi, (b, v) in enumerate(zip(bot, vals)):
                    if v > 0.16:
                        ax[k + 1].text(xi, b + v / 2, f"{v:.0%}", ha="center",
                                       va="center", fontsize=5.2,
                                       color=tcol(C_CLS[ci]), fontweight="bold")
                bot += vals
            ax[k + 1].set_xticks(x)
            ax[k + 1].set_xticklabels(short, rotation=34, ha="right", fontsize=6.0)
            ax[k + 1].set_ylim(0, 1.03); ax[k + 1].set_ylabel("predicted share")
            head(ax[k + 1], "bc"[k], f"{dom} zero-shot")
            tidy(ax[k + 1])
        class_legend(fig, ncol=5, y=0.004)
    save(fig, "fig9_operator")

# ----------------------------------------------------------------- Fig 10
def fig10():
    """Unfreezing depth and training-data configuration."""
    dep = read_csv("e8b_finetune_depth.csv")
    dat = read_csv("e8c_data_side.csv")
    if dep is None and dat is None:
        print("[warn] fig10 needs e8b/e8c tables"); return
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.30),
                            gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.subplots_adjust(left=0.095, right=0.985, top=0.845, bottom=0.275, wspace=0.28)
    ax = axs.ravel()

    if dep:
        order = ["layer4", "layer3", "layer2", "all"]
        labels = ["fc only", "layer4 + fc", "layer3/4 + fc", "all layers"]
        vals = [[float(r["bAcc"]) for r in dep if r["setting"] == st] for st in order]
        bp = ax[0].boxplot(vals, widths=0.52, showfliers=False, patch_artist=True,
                           medianprops=dict(color="white", lw=1.0),
                           whiskerprops=dict(lw=0.75), capprops=dict(lw=0.75),
                           boxprops=dict(lw=0.55))
        for patch, c in zip(bp["boxes"], C_ALT):
            patch.set_facecolor(c); patch.set_alpha(0.88); patch.set_edgecolor(INK)
        for i, v in enumerate(vals):
            ax[0].scatter(np.full(len(v), i + 1) + RNG.normal(0, 0.045, len(v)), v,
                          s=4.5, color="k", alpha=0.55, zorder=5, linewidths=0)
        ax[0].axhline(0.964, ls=(0, (3, 2)), lw=0.9, color=C_DOM["F3"], zorder=2)
        ax[0].text(4.42, 0.978, "position-only 0.964", fontsize=5.7, color=C_DOM["F3"],
                   ha="right", va="bottom")
        ax[0].axhline(1 / 3, ls=(0, (2, 2)), lw=0.7, color="0.45", zorder=2)
        ax[0].set_xticks(range(1, 5))
        ax[0].set_xticklabels(labels, rotation=16, ha="right", fontsize=6.1)
        ax[0].set_xlim(0.4, 4.6)
        ax[0].set_ylabel("balanced accuracy"); ax[0].set_ylim(0.28, 1.10)
        head(ax[0], "a", "unfreezing depth"); tidy(ax[0])

    if dat:
        cfgs = [r["config"] for r in dat]
        x = np.arange(len(cfgs)); wd = 0.22
        series = [("src_OA", "source OA", "#4477AA", None),
                  ("Penobscot_topfrac", "Penobscot: top-class share", "#009988", "////"),
                  ("F3_topfrac", "F3: top-class share", "#CC3311", "....")]
        for k, (key, lab, col, ht) in enumerate(series):
            ax[1].bar(x + (k - 1) * wd, [float(r[key]) for r in dat], wd, color=col,
                      alpha=0.95, label=lab, hatch=ht,
                      edgecolor="white" if ht is None else "0.30", linewidth=0.35,
                      zorder=3)
        ax[1].set_xticks(x); ax[1].set_xticklabels(cfgs, rotation=14, ha="right",
                                                   fontsize=6.1)
        # Annotate the dominant predicted class of both surveys at the top of each group,
        # because the reassignment after drop_parallel is not visible in the dominant-class rate alone.
        for xi, r in zip(x, dat):
            ax[1].text(xi, 1.04, f"{r['Penobscot_top'][:4]}/{r['F3_top'][:4]}",
                       ha="center", va="bottom", fontsize=5.0, color="0.30", zorder=4)
        ax[1].set_ylim(0, 1.34); ax[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax[1].set_ylabel("OA / share of top class")
        head(ax[1], "b", "training-data configuration")
        ax[1].legend(loc="upper center", ncol=2, fontsize=5.7, columnspacing=0.8,
                     handlelength=1.4, handletextpad=0.4, borderpad=0.2,
                     labelspacing=0.2, bbox_to_anchor=(0.5, 1.005))
        tidy(ax[1])
    save(fig, "fig10_e8_ablations")

# ----------------------------------------------------------------- Fig 11
def fig11():
    """Third survey (Parihaka): geometry, zero-shot, facies conditioning, mediation."""
    e2 = np.load(os.path.join(CACHE_DIR, "e2_stats.npz"))
    p9 = np.load(os.path.join(CACHE_DIR, "e9_parihaka.npz"))
    c1 = np.load(os.path.join(CACHE_DIR, "e1b_crops.npz"))
    m9 = np.load(os.path.join(CACHE_DIR, "e9d.npz"))

    fig, axs = plt.subplots(2, 2, figsize=(W, 4.30))
    fig.subplots_adjust(left=0.09, right=0.988, top=0.945, bottom=0.145,
                        wspace=0.30, hspace=0.40)
    ax = axs.ravel()

    A = ax[0]
    for key, lab, col, s in [("cigFacies", "cigFacies (source)", C_DOM["cigFacies"], 2.6),
                             ("Penobscot", "Penobscot", C_DOM["Penobscot"], 3.2),
                             ("F3", "F3", C_DOM["F3"], 3.2)]:
        A.scatter(e2[f"{key}__endpoint_r"], e2[f"{key}__orient_R"], s=s, alpha=0.30,
                  color=col, linewidths=0, label=lab)
    A.scatter(p9["geom__endpoint_r"], p9["geom__orient_R"], s=6, alpha=0.70,
              color=C_DOM["Parihaka"], linewidths=0, label="Parihaka")
    mx, my = e2["cigFacies__endpoint_r"].mean(), e2["cigFacies__orient_R"].mean()
    A.scatter([mx], [my], marker="*", s=85, color="k", zorder=7, linewidths=0,
              label="source mean")
    lg = A.legend(loc="lower right", fontsize=5.8, handletextpad=0.4, borderpad=0.25,
                  labelspacing=0.22, markerscale=0.85, framealpha=0.92,
                  frameon=True, edgecolor="none", facecolor="white")
    lg.get_frame().set_linewidth(0)
    lg.get_frame().set_alpha(0.92)
    A.set_xlabel("fragmentation (endpoints / px)")
    A.set_ylabel("orientation coherence $R$")
    A.set_xlim(0.02, 0.52); A.set_ylim(0.16, 1.04)
    head(A, "a", "skeleton geometry"); tidy(A, grid="both")

    B = ax[1]
    probs = [c1["F3_prob"], c1["Penobscot_prob"], p9["prob"]]
    names = ["F3", "Penobscot", "Parihaka"]
    shares = np.array([[np.mean(p.argmax(1) == k) for k in range(N_CLS)] for p in probs])
    bottom = np.zeros(len(names))
    for k in range(N_CLS):
        B.bar(names, shares[:, k], bottom=bottom, color=C_CLS[k], edgecolor="white",
              linewidth=0.4, label=CLASSES[k], zorder=3)
        for i, v in enumerate(shares[:, k]):
            if v > 0.22:
                B.text(i, bottom[i] + v / 2, f"{v:.0%}", ha="center", va="center",
                       fontsize=5.8, color=tcol(C_CLS[k]), fontweight="bold")
        bottom += shares[:, k]
    B.set_ylabel("predicted share"); B.set_ylim(0, 1.02)
    head(B, "b", "zero-shot, same crop protocol"); tidy(B)

    C = ax[2]
    rows = read_csv("e9b_parihaka_phase.csv")
    if rows:
        phs = [r for r in rows if r["phase_name"] != "MTD"]
        x = np.arange(len(phs)); bottom = np.zeros(len(phs))
        for k, c in enumerate(CLASSES):
            v = np.array([float(r[f"pred_{c}"]) for r in phs])
            C.bar(x, v, bottom=bottom, color=C_CLS[k], edgecolor="white", linewidth=0.4,
                  zorder=3)
            for i, (b, vv) in enumerate(zip(bottom, v)):
                if vv > 0.22:
                    C.text(i, b + vv / 2, f"{vv:.0%}", ha="center", va="center",
                           fontsize=5.8, color=tcol(C_CLS[k]), fontweight="bold")
            bottom += v
        C.set_xticks(x)
        C.set_xticklabels([r["phase_name"].replace("Slope", "Slope ") for r in phs],
                          fontsize=6.0)
        C.set_ylabel("predicted share"); C.set_ylim(0, 1.02)
        head(C, "c", "facies-conditioned prediction"); tidy(C)

    D = ax[3]
    hf = m9["geom"][:, 4]; pp = m9["prob"][:, 0]
    D.scatter(hf, pp, s=2.4, alpha=0.20, color=C_DOM["cigFacies"], linewidths=0, zorder=2)
    edges = np.linspace(hf.min(), hf.max(), 11)
    idx = np.digitize(hf, edges) - 1
    cx, cy, ce = [], [], []
    for b in range(10):
        mm = idx == b
        if mm.sum() > 5:
            cx.append(hf[mm].mean()); cy.append(pp[mm].mean()); ce.append(pp[mm].std())
    D.errorbar(cx, cy, yerr=ce, fmt="o-", ms=3.0, lw=1.3, capsize=1.8,
               color=C_DOM["F3"], mec="white", mew=0.5, elinewidth=0.7, zorder=5)
    D.set_xlim(0.02, 1.0); D.set_ylim(-0.05, 1.08)
    D.text(0.03, 0.955, "Spearman $\\rho$ = +0.855 ($n$ = 500)", transform=D.transAxes,
           va="top", fontsize=5.6, color=INK,
           bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none",
                     alpha=0.85))
    D.set_xlabel("horizontal-pixel fraction")
    D.set_ylabel("$p$(parallel)")
    head(D, "d", "output mediated by geometry"); tidy(D, grid="both")

    class_legend(fig, ncol=5, y=0.002)
    save(fig, "fig11_parihaka")

# ----------------------------------------------------------------- Fig 12
def fig12():
    """Closed-loop experiment."""
    path = os.path.join(TAB_DIR, "e10_closedloop.csv")
    if not os.path.exists(path):
        print("[skip] e10_closedloop.csv not found"); return
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cfgs = ["base", "mix", "holdout"]
    doms = ["F3", "Penobscot", "Parihaka"]
    get = lambda c, d, k: next(r for r in rows if r["config"] == c and r["domain"] == d)[k]

    fig, axs = plt.subplots(1, 3, figsize=(W, 2.35),
                            gridspec_kw={"width_ratios": [1.15, 1.05, 0.95]})
    fig.subplots_adjust(left=0.082, right=0.988, top=0.815, bottom=0.275, wspace=0.32)
    ax = axs.ravel()

    A = ax[0]; w = 0.24; xs = np.arange(3)
    for ci, c in enumerate(cfgs):
        for di, d in enumerate(doms):
            z = np.load(os.path.join(CACHE_DIR, f"e10_eval_{c}.npz"))[f"P_{d}"]
            dist = np.bincount(z.argmax(1), minlength=5) / len(z)
            bottom = 0.0
            for k in range(N_CLS):
                if dist[k] <= 0:
                    continue
                A.bar(di + (ci - 1) * w, dist[k], w, bottom=bottom, color=C_CLS[k],
                      edgecolor="white", linewidth=0.3, zorder=3)
                bottom += dist[k]
        A.text((ci - 1) * w, 0.015, c, ha="center", va="bottom", rotation=90,
               fontsize=5.2, color="white", alpha=0.95)
    A.set_xticks(xs); A.set_xticklabels(doms)
    A.set_ylim(0, 1.16); A.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    A.set_ylabel("prediction share")
    head(A, "a", "prediction mix"); tidy(A)

    B = ax[1]; w = 0.26
    shades = ["#2B2B2B", "#7A7A7A", "#C4C4C4"]
    for ci, c in enumerate(cfgs):
        ag = [float(get(c, d, "proto_agree")) for d in doms]
        B.bar(np.arange(3) + (ci - 1) * w, ag, w * 0.88, color=shades[ci], label=c,
              edgecolor="white", linewidth=0.4, zorder=3)
        for x, v in zip(np.arange(3) + (ci - 1) * w, ag):
            B.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.2,
                   color=tcol(shades[ci]) if v > 0.5 else INK, va="bottom")
    B.set_xticks(np.arange(3)); B.set_xticklabels(doms)
    B.set_ylim(0, 1.24); B.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    B.set_ylabel("prototype agreement")
    head(B, "b", "follows geometry?")
    B.legend(loc="upper center", ncol=3, fontsize=5.6, columnspacing=0.7,
             handlelength=1.1, handletextpad=0.35, borderpad=0.15,
             labelspacing=0.15, bbox_to_anchor=(0.5, 1.01))
    tidy(B)

    # (c) geometric prototypes of the 34 canyon windows
    C = ax[2]
    add = np.load(os.path.join(CACHE_DIR, "e11_geometry_diagnostics.npz"))
    proto = add["canyon_proto"].astype(float)
    share = proto / proto.sum()
    present = [k for k in range(N_CLS) if share[k] > 0]
    bottom = 0.0
    for k in present:
        C.bar(["canyon\nwindows"], share[k], 0.42, bottom=bottom, color=C_CLS[k],
              edgecolor="white", linewidth=0.4, zorder=3)
        C.text(0, bottom + share[k] / 2, f"{share[k]:.0%}\n({int(proto[k])})",
               ha="center", va="center", fontsize=5.6, color=tcol(C_CLS[k]),
               fontweight="bold")
        bottom += share[k]
    C.set_xlim(-0.62, 0.62); C.set_ylim(0, 1.34); C.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    C.set_ylabel("share of geometric prototypes")
    C.text(0, 1.09, "0 of 34 carry a fill prototype\nno configuration predicts fill",
           ha="center", va="center", fontsize=5.4, color=INK, linespacing=1.35,
           bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="0.72",
                     linewidth=0.4))
    head(C, "c", "the gap is geometric"); tidy(C)

    class_legend(fig, ncol=5, y=0.002)
    save(fig, "fig12_closedloop")

# ============================================================== dispatcher
STAGE_ORDER = [
    ("e1a", "zero-shot diagnostics on field sections"),
    ("e1b", "crop-protocol and passband (dt) sensitivity"),
    ("e1", "in-domain vs zero-shot diagnostics"),
    ("e2", "skeleton geometry statistics per domain"),
    ("e3", "controlled perturbations of source samples"),
    ("e4", "input-representation ablation (probe/fine-tune)"),
    ("e5", "position-only baselines"),
    ("e6", "depth-balanced continuity task"),
    ("e6fix", "continuity task, fine-tune repair"),
    ("e6b", "continuity task, from-scratch CNN"),
    ("e7b", "orientation-convention self-check"),
    ("e8a", "skeletonisation-operator ablation"),
    ("e8b", "unfreezing-depth scan"),
    ("e8c", "training-data configuration ablation"),
    ("e9", "third survey: zero-shot evaluation"),
    ("e9b", "third survey: facies-conditioned prediction"),
    ("e9c", "third survey: MTD gradient analysis"),
    ("e9d", "geometry mediation analysis"),
    ("e10", "closed-loop experiment"),
    ("e11", "geometry diagnostics"),
    ("e12", "mixed-feature probe"),
]

STAGES = {
    "e1a": stage_e1a,
    "e1b": stage_e1b,
    "e1": stage_e1,
    "e2": stage_e2,
    "e3": stage_e3,
    "e4": stage_e4,
    "e5": stage_e5,
    "e6": stage_e6,
    "e6fix": stage_e6fix,
    "e6b": stage_e6b,
    "e7b": stage_e7b,
    "e8a": stage_e8a,
    "e8b": stage_e8b,
    "e8c": stage_e8c,
    "e9": stage_e9,
    "e9b": stage_e9b,
    "e9c": stage_e9c,
    "e9d": stage_e9d,
    "e10": stage_e10,
    "e11": stage_e11,
    "e12": stage_e12,
}


def run_all():
    for name, _ in STAGE_ORDER:
        print(f"\n===== {name} =====", flush=True)
        STAGES[name]()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Cross-survey generalisation study: analysis stages and figures.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="stages: " + ", ".join(n for n, _ in STAGE_ORDER))
    ap.add_argument("targets", nargs="*", default=[],
                    help="stage names, 'figures', or 'all'")
    ap.add_argument("--list", action="store_true", help="list stages and exit")
    args = ap.parse_args(argv)

    if args.list or not args.targets:
        print(f"{'stage':<8} description")
        for name, desc in STAGE_ORDER:
            print(f"{name:<8} {desc}")
        return

    set_threads()
    for t in args.targets:
        if t in ("all",):
            run_all()
        elif t in ("fig", "figures", "figure"):
            run_figures()
        elif t in STAGES:
            STAGES[t]()
        else:
            raise SystemExit(f"unknown stage: {t} (see --list)")


if __name__ == "__main__":
    main()
