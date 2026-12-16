# -*- coding: utf-8 -*-
"""
E11 - Geometry diagnostics (no reported numbers are modified)
=============================================================
Quantitative checks on skeleton geometry and predicted-class distributions:

  (1) Mean formation dip (structure-tensor tangential angle) on F3 and
      Penobscot, to test whether the more fragmented F3 skeletons can be
      explained by a steeper formation dip.
  (2) Geometric prototype composition of the submarine-canyon evaluation
      windows in E10, to show that not predicting "fill" inside canyons is
      the geometrically correct behaviour.
  (3) Agreement between the Parihaka zero-shot output distribution and the
      geometric prototype distribution under the E10 holdout configuration
      (chi-square, cosine similarity and a permutation test).

Output: tables/e11_geometry_diagnostics.txt (human-readable) and
        derived_cache/e11_geometry_diagnostics.npz.
"""
import os
import sys
import io
import numpy as np
from scipy import ndimage as ndi
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CB, TAB_DIR, CACHE_DIR, CLASSES, set_threads  # noqa: E402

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


if __name__ == "__main__":
    main()
