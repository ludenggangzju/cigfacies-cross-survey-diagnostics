# -*- coding: utf-8 -*-
"""
Single source of truth for all paths.

This folder is the reproduction package: Input_Data/ holds inputs,
Model_Weights/ holds weights and run outputs. Every script resolves paths via
paths.py; environment variables can override the defaults:
  CIG_DATA_ROOT      source-domain skeleton root (Input_Data/benchmark_skeleton)
  CIG_BENCH_DIR      field-survey root (Input_Data/field)
  CIG_CACHE_DIR      experiment cache (Input_Data/derived_cache)
  CIG_WEIGHTS        source ResNet-50 weights (Model_Weights/weights/best_model.pt)
  CIG_OFFICIAL_DIR   official cigFaciesNet preprocessing (Third_Party_Modules/cigFaciesNet)
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR  = os.path.join(ROOT, "Input_Data")
BENCH_DIR = os.path.join(DATA_DIR, "benchmark_skeleton")
FIELD_DIR = os.path.join(DATA_DIR, "field")
CACHE_DIR = os.path.join(DATA_DIR, "derived_cache")

RESULTS   = os.path.join(ROOT, "Model_Weights")
TAB_DIR   = os.path.join(RESULTS, "tables")
FIG_DIR   = os.path.join(RESULTS, "figures")
WEIGHTS   = os.path.join(RESULTS, "weights", "best_model.pt")

OFFICIAL  = os.path.join(ROOT, "Third_Party_Modules", "cigFaciesNet")

F3_DIR    = os.path.join(FIELD_DIR, "F3")
PEN_DIR   = os.path.join(FIELD_DIR, "Penobscot")
PAR_DIR   = os.path.join(FIELD_DIR, "Parihaka")


def setup_env():
    """Call before importing train_baseline / skeletonize so their relative-path fallbacks resolve to this snapshot layout."""
    os.environ.setdefault("CIG_DATA_ROOT", BENCH_DIR)
    os.environ.setdefault("CIG_BENCH_DIR", FIELD_DIR)
    os.environ.setdefault("CIG_CACHE_DIR", CACHE_DIR)
    os.environ.setdefault("CIG_WEIGHTS", WEIGHTS)
    os.environ.setdefault("CIG_OFFICIAL_DIR", OFFICIAL)


def describe():
    lines = []
    for k, v in [("ROOT", ROOT), ("BENCH_DIR", BENCH_DIR), ("FIELD_DIR", FIELD_DIR),
                 ("CACHE_DIR", CACHE_DIR), ("TAB_DIR", TAB_DIR), ("FIG_DIR", FIG_DIR),
                 ("WEIGHTS", WEIGHTS), ("OFFICIAL", OFFICIAL)]:
        ok = "OK" if os.path.exists(v) else "MISSING"
        lines.append(f"  {k:10s} [{ok}] {v}")
    return "\n".join(lines)

if __name__ == "__main__":
    print("cigFacies cross-survey diagnostics — snapshot layout")
    print(describe())
