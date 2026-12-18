# Tutorial: typical use cases

Four short workflows, from a clean clone to a full reproduction. All commands
are run from the repository root. See [README.md](../README.md) for the full
layout, dependencies, inputs, outputs and options.

## Case 1 — Verify a clean clone (no large data, no network)

```bash
pip install -r requirements.txt
python examples/quick_test.py
```

Expected: six `[OK]` lines and `QUICK TEST PASSED` in a few seconds on CPU. The
test compiles every shipped source file, resolves the path layout, imports the
shared modules, builds a small ResNet and runs a forward pass with
`weights=None`, loads one `.dat` sample per class, and runs the official
nine-step pipeline on a synthetic section. A failure here means the environment
is misconfigured (usually a missing package), not that the science failed.

Then check which paths are available:

```bash
python paths.py
```

`[MISSING]` on the large data/weights paths is expected until the Zenodo
archive is unpacked.

## Case 2 — Reproduce one result table

After unpacking the Zenodo archive into the repository root, regenerate a
single experiment without running the whole pipeline:

```bash
python run_all.py --list                 # show available targets
python run_all.py e11                    # geometry diagnostics (Excel sheet D28)
python cigfacies_analysis.py --list      # show the built-in stages
python cigfacies_analysis.py e2          # skeleton statistics only
```

CSV tables appear in `Model_Weights/tables/` and caches in
`Input_Data/derived_cache/`. Compare them with the corresponding worksheet in
`Derived_Data_Tables.xlsx`. Standalone follow-up scripts can be run directly,
e.g. `python e13b_paired.py`.

## Case 3 — Full reproduction

```bash
# 1. Download and unpack https://doi.org/10.5281/zenodo.24820958
#    so that Input_Data/ and Model_Weights/weights/ are populated.
python paths.py                          # all paths should now read [OK]
python run_all.py                        # full pipeline, shipped weights
```

Use `python run_all.py --with-train` instead to retrain the source-domain
ResNet-50 before the experiments; this overwrites
`Model_Weights/weights/best_model.pt`. The run prints each command, halts on
the first non-zero exit and ends with `[run_all] done.`. It takes roughly 18–25 h
on CPU.

## Case 4 — Use your own data

Point the environment overrides at your own directory tree, then run the same
commands:

```bash
export CIG_DATA_ROOT=/path/to/your/benchmark_skeleton
export CIG_BENCH_DIR=/path/to/your/field
export CIG_CACHE_DIR=/path/to/your/cache
export CIG_WEIGHTS=/path/to/your/weights.pt
export CIG_OFFICIAL_DIR=/path/to/cigFaciesNet
python paths.py                          # confirm the overrides resolved
python run_all.py e2
```

On Windows use `set CIG_DATA_ROOT=...` (cmd) or `$env:CIG_DATA_ROOT = "..."`
(PowerShell). Source `.dat` samples must be `int32` `128 x 128` binary
skeletons read as `reshape(128,128).T`; field volumes are `uint8` for Penobscot
and the Parihaka mirror is fourfold inline-downsampled. Keep the official
nine-step pipeline unchanged, otherwise skeleton density drifts and an
artificial domain shift appears.

## Troubleshooting

| Symptom | Cause / action |
|---|---|
| `[FAIL]` in the quick test | missing package from `requirements.txt` |
| `[MISSING]` for large paths | Zenodo archive not unpacked yet |
| `RuntimeError` naming `CIG_OFFICIAL_DIR` | set it to `third_party/cigFaciesNet` |
| `[run_all] failed: ...` | the listed command exited non-zero; fix that stage first |
