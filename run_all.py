# -*- coding: utf-8 -*-
"""
One-command reproduction entry point
====================================
python run_all.py                  # full pipeline (baseline training skipped; shipped weights used)
python run_all.py --with-train     # retrain the source-domain ResNet-50 first, then run everything
python run_all.py e2 e16           # run only the named stages / scripts
python run_all.py --list           # list all targets

Targets:
  train  source-domain ResNet-50 reproduction (skipped by default; weights shipped at
         Model_Weights/weights/best_model.pt)
  core   e1a-e12 main experiments (built-in stages of cigfacies_analysis.py)
  extra  e13/e13b/e14/e15/e16/e6b follow-up experiments (standalone scripts)
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

CORE_STAGES = ["e1a", "e1b", "e1", "e2", "e3", "e4", "e5", "e6", "e6fix", "e6b",
               "e7b", "e8a", "e8b", "e8c", "e9", "e9b", "e9c", "e9d", "e10", "e11", "e12"]
EXTRA_SCRIPTS = ["e13_sampling.py", "e13b_paired.py", "e14_shortcut.py",
                 "e15_random_control.py", "e16_geometry_cv.py", "e6b_coord_baseline.py"]


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        raise SystemExit(f"[run_all] failed: {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", default=[])
    ap.add_argument("--with-train", action="store_true",
                    help="retrain the source-domain baseline (default: use shipped weights)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print("core:", *CORE_STAGES)
        print("extra:", *[s[:-3] for s in EXTRA_SCRIPTS])
        print("train")
        return

    only = set(args.targets)
    picked = only or None

    def want(name):
        return picked is None or name in only

    if args.with_train:
        run([PY, "train_baseline.py", "--out", os.path.join("Model_Weights", "weights")])
    if want("core") or any(s in only for s in CORE_STAGES):
        stages = [s for s in CORE_STAGES if picked is None or s in only]
        if stages:
            run([PY, "cigfacies_analysis.py", *stages])
    for s in EXTRA_SCRIPTS:
        if want(s[:-3]):
            run([PY, s])
    print("\n[run_all] done. Tables/figures: Model_Weights/; "
          "intermediate cache: Input_Data/derived_cache/")


if __name__ == "__main__":
    main()
