# Recorded QLoRA continuation

The historical trainer and supporting library are byte-identical copies of the
retained 13 November package. Their checksums are listed in
[`../../docs/source_code_provenance.json`](../../docs/source_code_provenance.json).
The new entry point delegates training to that retained implementation; it does
not rewrite the optimization or silently start a fresh adapter.

From the repository root, inspect the recipe without loading a model:

```sh
python research/training/train_continuation.py
```

The full historical trajectory used 63 training / 7 validation targets, an
epoch-ten starting adapter at step 420, a fresh optimizer, 210 additional updates
and checkpoints after 105 / 210 updates. Grounded5 means the 105-update point.
LoRA rank/alpha/dropout were 16/32/0.05; only query/value projections were adapted.
NF4 base loading, BF16 compute, response-only loss and the retained end-of-turn
token are distinct from subsequent Q4 deployment quantization.

## Execution prerequisites

Exact weights, the starting adapter, `train.json`, `val.json` and the reference
manifest are **not distributed**. Hashes and the observed core package versions
are in [`../../configs/grounded5_training.json`](../../configs/grounded5_training.json).
That version list is a historical record, not a complete dependency lock or a
claim that a newly installed environment has passed GPU validation.

If you independently have the original permitted assets and a suitable allocated
GPU, the explicit local-asset entry point is:

```sh
python research/training/train_continuation.py --execute \
  --data-dir /path/to/reference-data \
  --model-dir /path/to/pinned-base \
  --adapter-dir /path/to/epoch10-adapter \
  --output-dir /path/to/new-output
```

It validates the exact retained asset hashes before entering training, uses
offline model loading, rejects existing output directories and retains the
original A40/adapter/update checks. It neither requests HPC resources nor supplies
the private experiment approval packet. The original historical command-line
driver's separate orchestration entry point is not the public entry point above.

This repository's GPU execution path has **not** been rerun during portfolio
preparation. Offline CI verifies the evidence and parsers, not training convergence.
Historical `synthetic=false` flags referred to actual provider responses rather
than invented response fixtures; the profile inputs themselves were synthetic.
