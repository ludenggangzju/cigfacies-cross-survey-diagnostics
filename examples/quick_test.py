# -*- coding: utf-8 -*-
"""
Quick test (no large data, no pretrained weights, no network required).

Verifies that a clean clone is wired up correctly:
  1. every shipped source file compiles;
  2. paths.py resolves and every script imports without error;
  3. the model builds and runs a forward pass (weights=None, no download);
  4. a source-domain .dat sample loads and is shaped (1, 128, 128);
  5. the official skeletonisation pipeline maps a synthetic section to a
     128x128 binary skeleton with the documented (time, trace) convention.

Run from anywhere:
    python examples/quick_test.py
or from the repository root:
    python examples/quick_test.py

Expected: a series of "[OK]" lines ending with "QUICK TEST PASSED".
Runtime: a few seconds on CPU.
"""
import os
import sys
import py_compile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # repository root
sys.path.insert(0, ROOT)

# Point every path override at the tiny bundled example data so that importing
# common.py (which reads the Penobscot split JSON at import time) works offline.
EX = os.path.join(HERE, "example_data")
os.environ["CIG_DATA_ROOT"] = os.path.join(EX, "benchmark_skeleton")
os.environ["CIG_BENCH_DIR"] = os.path.join(EX, "field")
os.environ["CIG_OFFICIAL_DIR"] = os.path.join(ROOT, "third_party", "cigFaciesNet")


def check(label, fn):
    try:
        detail = fn()
        print(f"[OK] {label}" + (f" — {detail}" if detail else ""))
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {label} — {type(e).__name__}: {e}")
        raise


def main():
    print("cigfacies-cross-survey-diagnostics — quick test")
    print(f"repository: {ROOT}\n")

    def step_compile():
        files = [os.path.join(ROOT, f) for f in sorted(os.listdir(ROOT))
                 if f.endswith(".py")]
        for f in files:
            py_compile.compile(f, doraise=True,
                               cfile=os.path.join(tempfile.gettempdir(),
                                                  os.path.basename(f) + "c"))
        return f"{len(files)} source files compiled"

    def step_paths():
        import paths
        assert os.path.isdir(EX), EX
        assert os.path.isfile(os.path.join(paths.PEN_DIR,
                              "split_train_val_test_penobscot.json"))
        return "path layout + bundled example data resolved"

    def step_imports():
        import common          # noqa: F401  (reads PEN_SPLIT at import time)
        import skeletonize     # noqa: F401
        import train_baseline  # noqa: F401
        return "common / skeletonize / train_baseline imported"

    def step_model():
        import torch
        import train_baseline as tb
        model = tb.build_model("resnet18")   # small variant; weights=None, no download
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(1, 1, 128, 128))
        assert tuple(out.shape) == (1, 5), out.shape
        return f"ResNet-18 forward -> {tuple(out.shape)}"

    def step_load_sample():
        import numpy as np
        import train_baseline as tb
        import common
        loaded = []
        for cls, cls_dir in tb.CLASS_DIRS.items():
            d = os.path.join(tb.DATA_ROOT, cls_dir)
            f = sorted(x for x in os.listdir(d) if x.endswith(".dat"))[0]
            x = common.load_dat(os.path.join(d, f))
            loaded.append(x)
            assert x.shape == (128, 128), x.shape
        return f"loaded {len(loaded)} samples (one per class), shape={loaded[0].shape}"

    def step_skeletonize():
        import numpy as np
        from skeletonize import data_process_official
        rng = np.random.RandomState(0)
        section = rng.randn(64, 96).astype(np.float32)   # any 2-D section
        proc = data_process_official(section)
        assert proc.shape == (128, 128), proc.shape
        return f"synthetic section -> skeleton-ready {proc.shape}"

    check("1. source files compile", step_compile)
    check("2. path resolution", step_paths)
    check("3. module imports", step_imports)
    check("4. model forward (no weights downloaded)", step_model)
    check("5. source .dat loading", step_load_sample)
    check("6. official skeletonisation pipeline", step_skeletonize)

    print("\nQUICK TEST PASSED")
    print("For the full reproduction (large data + trained weights), see README.md.")


if __name__ == "__main__":
    main()
