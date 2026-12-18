# -*- coding: utf-8 -*-
"""
Shared library for the experiments.

Provides path resolution, loaders for the three surveys, the official
skeletonization pipeline, a ResNet-50 with configurable input channels, metrics
and bootstrap confidence intervals. All experiment scripts import from here so
the protocol stays consistent.

Conventions
-----------
* cigFacies training samples: 128x128 int32 binary, read as reshape(128,128).T,
  per-sample mean-std normalisation.
* F3 axes: (inline=401, crossline=701, time=255); section f3[i] is (crossline, time).
* Penobscot axes: (inline=460, crossline=471, depth=870); section pen[i] is
  (crossline, depth). The two volumes are isomorphic; extracting a section needs
  no transpose. The only transpose in the chain is pipeline (trace,time) ->
  model (time,trace), applied by skel_for_model.
* Skeletonization must use the full nine-step official pipeline with a time-axis
  length matching the source domain; otherwise the effective passband shifts,
  skeleton density drifts, and an artificial domain shift is introduced.
"""
import os
import sys
import json
import random
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

try:
    from paths import (setup_env, FIELD_DIR as CB, CACHE_DIR, TAB_DIR, FIG_DIR,
                       WEIGHTS, PEN_DIR)
    setup_env()   # Environment variables must be set before importing train_baseline / skeletonize
except ImportError:  # Standalone fallback (original relative-path layout)
    CB = os.path.abspath(os.path.join(_HERE, "..", "..", "cross_benchmark"))
    CACHE_DIR = os.path.abspath(os.path.join(_HERE, "..", "cache"))
    TAB_DIR = os.path.abspath(os.path.join(_HERE, "..", "tables"))
    FIG_DIR = os.path.abspath(os.path.join(_HERE, "..", "figures"))
    WEIGHTS = os.environ.get("CIG_WEIGHTS") or os.path.join(CB, "..", "..",
                "source_model_runs", "runs_full_cpu", "best_model.pt")
    PEN_DIR = os.path.join(CB, "Penobscot")

from skeletonize import skeletonize_section, data_process_official, F3_DIR  # noqa: E402
from train_baseline import build_model, CLASSES, DATA_ROOT, CLASS_DIRS  # noqa: E402
for _d in (FIG_DIR, TAB_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

N_CLS = 5


# ---------------------------------------------------------------- Basic utilities
def set_threads(n=16):
    torch.set_num_threads(min(n, os.cpu_count() or 8))


def normalize_sample(s01):
    """Per-sample mean-std normalisation, matching train_baseline.load_sample."""
    s = np.asarray(s01, dtype=np.float32)
    sd = s.std()
    if sd > 0:
        s = (s - s.mean()) / sd
    return s


def load_dat(path):
    s = np.fromfile(path, dtype=np.int32)
    if s.size != 128 * 128:
        raise ValueError(f"{path}: size={s.size}")
    return normalize_sample(s.reshape(128, 128).T)


def skel_for_model(section):
    """Field section -> model input. Key conventions (verified against the official notebook and the training samples):

    * data_process / find_2D_peaks use (trace, time) internally; the band-pass
      filters along axis=1 (time);
    * official .dat training samples are stored (trace, time) and read with
      reshape(128,128).T, so the model sees (time, trace) with horizontal
      reflections drawn as horizontal lines;
    * field skeletons therefore need one more transpose before being fed to the
      model, otherwise the input is effectively rotated by 90 degrees.
    Returns (skel_T, proc_T), both laid out as (time, trace)."""
    sk, proc = skeletonize_section(section)
    return sk.T.copy(), proc.T.copy()


# ---------------------------------------------------------------- Data: source domain
def source_valid_items(seed=42, valid_ratio=0.2):
    """Reproduces the train_baseline.build_items split to obtain the source-domain validation set (never used in training)."""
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


# ---------------------------------------------------------------- Data: target surveys
def load_f3():
    seis = np.load(os.path.join(F3_DIR, "train_seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(F3_DIR, "train_labels.npy"), mmap_mode="r")
    return seis, lab


def load_penobscot():
    seis = np.load(os.path.join(PEN_DIR, "seismic.npy"), mmap_mode="r")
    lab = np.load(os.path.join(PEN_DIR, "seismic_labels.npy"), mmap_mode="r")
    return seis, lab


PEN_SPLIT = json.load(open(os.path.join(PEN_DIR, "split_train_val_test_penobscot.json"),
                           encoding="utf-8"))
# Official split: train inline 0-400 (xline 0-410), test_1 inline 411-460 (xline 0-471)
PEN_TRAIN_I = (PEN_SPLIT["train_inline_min"], PEN_SPLIT["train_inline_max"])
PEN_TEST_I = (PEN_SPLIT["test_1_inline_min"], PEN_SPLIT["test_1_inline_max"])


# ---------------------------------------------------------------- Model
def inflate_conv1(state, n_ch):
    """Inflate the single-channel conv1 weights to n_ch channels (preserving the mean); return all other parameters unchanged."""
    if n_ch == 1:
        return state
    sd = dict(state)
    w = sd["conv1.weight"]                     # (64,1,7,7)
    sd["conv1.weight"] = w.repeat(1, n_ch, 1, 1) / n_ch
    return sd


def make_model(n_ch=1, device="cpu"):
    m = build_model("resnet50")
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    if n_ch != 1:
        import torch.nn as nn
        m.conv1 = nn.Conv2d(n_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        sd = inflate_conv1(sd, n_ch)
    m.load_state_dict(sd, strict=True)
    return m.to(device)


class FeatureExtractor:
    """2048-D penultimate features after global average pooling following layer4."""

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
    """X: (N,128,128) or (N,C,128,128)."""
    model.eval()
    if X.ndim == 3:
        X = X[:, None]
    out = []
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(X[s:s + bs]).float()
        out.append(torch.softmax(model(xb), 1).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- Metrics
def basic_metrics(pred, y):
    oa = float((pred == y).mean())
    rec = {int(k): float((pred[y == k] == k).mean()) for k in np.unique(y)}
    bacc = float(np.mean(list(rec.values())))
    return oa, bacc, rec


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=0):
    """Resample examples; returns (OA_lo, OA_hi, bAcc_lo, bAcc_hi)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    oas, bs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        oa = (yt == yp).mean()
        recs = [(yp[yt == k] == k).mean() for k in np.unique(yt) if (yt == k).sum() > 0]
        oas.append(oa)
        bs.append(np.mean(recs))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(oas) + q(bs)


def entropy_norm(p):
    """Normalised Shannon entropy (0 = certain, 1 = uniform)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1)
    return float(-(p * np.log(p)).sum(1).mean() / np.log(p.shape[1]))


def ece(prob, y, n_bins=10):
    """Expected calibration error."""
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
    """1-D spatial autocorrelation along inline order: standard Moran's I = (n/S0)*(sum_W z_i z_j / sum z_i^2). I ~ 0 is indistinguishable from a random permutation; I > 0 means adjacent sections tend to share predictions."""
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
    """Permutation-test p-value for Moran's I (one-sided, testing spatial clustering)."""
    v = np.asarray(values)
    obs = moran_i(v)
    rng = np.random.default_rng(seed)
    null = np.array([moran_i(rng.permutation(v)) for _ in range(n_perm)])
    p = (1 + (null >= obs).sum()) / (n_perm + 1)
    return float(obs), float(p)
