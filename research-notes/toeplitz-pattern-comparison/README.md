# Enhanced Toeplitz and period-three pilot

The [run configuration](config.json) locks the two designs and the first three archived Toeplitz seed pairs. Run from the project root. Each scenario has a fixed 400-subject training set and independent 120-subject holdout per seed.

```sh
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for stage in verify original-diagnostics oracle fit; do
  conda run --no-capture-output -n yellow python research-notes/toeplitz-pattern-comparison/run.py "$stage" || break
done
conda run -n yellow python research-notes/toeplitz-pattern-comparison/figures.py
conda run -n yellow python research-notes/toeplitz-pattern-comparison/report.py
```

The verification stage independently recomputes covariance geometry for all three patterns and checks reproduction of the original responses. The original-diagnostics stage computes the two new Oracle diagnostics on archived seeds and stores them in the comparison directory. The fit entry point requires all six new Full and PCA Oracle evaluations to pass both training and test precision with the unchanged thresholds. The initial one-dimensional check at orders 128 and 192 failed its target during preflight, so marginal quadrature orders 256 and 512 were compared against independent adaptive integration before the six-case Oracle run. The log retains the preflight failure. A blocked Oracle writes its attained integration results and keeps the gate closed. Production fit settings use the original source and configuration. Existing stage checkpoints with matching metadata are reusable.

[Derivations](../../theory/toeplitz-pattern-comparison.md) · [Enhanced archive](../../results/enhanced-toeplitz-pilot/README.md) · [Period-3 archive](../../results/period3-toeplitz-pilot/README.md) · [Comparison archive](../../results/toeplitz-pattern-comparison/README.md)
