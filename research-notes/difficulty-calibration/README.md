# Difficulty calibration Oracle pilot

This study archives a fixed 12-combination search, then evaluates three combinations selected before reading the second-stage data. It reuses the frozen primary design and original mixture weights. The previous Strong Contrast covariance and new equal-trace balanced covariances are local to this pilot. The original covariance law, MLE code, production archives, and Beamer are read-only inputs.

[Configuration](config.json) · [Derivation](../../theory/difficulty-calibration.md) · [Results and all confusion matrices](../../results/difficulty-calibration/report.md) · [Run log](../../results/difficulty-calibration/run.log)

Run from the project root in `yellow`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src"
conda run --no-capture-output -n yellow python research-notes/difficulty-calibration/run.py search --jobs 3
conda run --no-capture-output -n yellow python research-notes/difficulty-calibration/run.py select
conda run --no-capture-output -n yellow python research-notes/difficulty-calibration/run.py confirmation --jobs 2
conda run -n yellow python research-notes/difficulty-calibration/report.py
```

`selection.json` preserves the search decision and the summaries that support it. Each evaluated combination and seed retains the MAP scores, separate integral audit, individual posterior arrays, truth labels and simulated responses. Checkpointed outputs are reused only when their signature matches. The final report uses the reserved confirmation seeds for the difficulty classification.
