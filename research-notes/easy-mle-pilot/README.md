# Easy Independent PCA-MLE pilot

[Locked configuration](config.json) · [Mathematical and assessment notes](../../theory/easy-mle-pilot.md) · [Full study report](../../results/easy-mle-pilot/report.md) · [Execution log](../../results/easy-mle-pilot/run.log)

The five training datasets are the previously calibrated Easy cohort. The fresh independent test size is 120. The runner checks the full-precision design, archived training data and production protocol before using the frozen estimator. Representative heatmaps use replicate 1.

Run from the project root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src"
conda run --no-capture-output -n yellow python research-notes/easy-mle-pilot/run.py
conda run -n yellow python research-notes/easy-mle-pilot/figures.py
conda run -n yellow python research-notes/easy-mle-pilot/report.py
```

Completed fits and matching fit/audit checkpoints are reusable. Partial optimization logs and failure records remain in each replicate directory. The first preflight launch had a path parsing error on the decimal in the scenario archive name and exited before fitting. The original error records are preserved as `preflight-path-error.json`. A rerun of that fixed path logic verified every archived training response before fitting. No statistical setting changed.
