# -*- coding: utf-8 -*-
"""
E1a - Zero-shot inference on whole field sections.

Both volumes are stored (inline, crossline, sample), so a single inline section
vol[i] is already (trace, time) - the convention used internally by the official
pipeline, whose output skel_for_model converts to the model input (time, trace).
No transpose is applied when extracting sections; an extra transpose is
equivalent to a 90-degree rotation.

  F3         401 inlines, section (crossline=701, time=255)
  Penobscot  460 inlines, section (crossline=471, depth=870)

Outputs: Input_Data/derived_cache/e1_f3_prob.npy, e1_pen_prob.npy.
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CACHE_DIR, CLASSES, set_threads, make_model, skel_for_model,
    normalize_sample, load_f3, load_penobscot, predict_proba,
)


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


if __name__ == "__main__":
    main()
