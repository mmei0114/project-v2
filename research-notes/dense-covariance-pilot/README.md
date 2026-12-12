# Dense covariance pilot
     
[Locked plan](config.json) · [Exact attachment](covariance-input.json) · [Methods](../../theory/dense-covariance-pilot.md) · [Standalone report](../../results/dense-covariance-pilot/report.md)

Execute from the project root, using the yellow Conda environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src"
conda run --no-capture-output -n yellow python research-notes/dense-covariance-pilot/run.py verify
conda run --no-capture-output -n yellow python research-notes/dense-covariance-pilot/run.py fit
conda run --no-capture-output -n yellow python research-notes/dense-covariance-pilot/run.py oracle
conda run --no-capture-output -n yellow python research-notes/dense-covariance-pilot/run.py rank-probe
conda run -n yellow python research-notes/dense-covariance-pilot/figures.py
conda run -n yellow python research-notes/dense-covariance-pilot/report.py
```

The first preflight asserted bitwise equality between two algebraically equivalent Fourier calculations, which differed by at most (5.01\times10^{-15}) from multiplication order. The check now uses an absolute tolerance of (10^{-13}) and an exact coordinate-name match. The failed preflight, successful audit, checkpoints, longitudinal outcomes, posterior scores and full iteration logs remain archived. Restart reuses complete records or the matching frozen fit endpoint. All diagnostic Oracle ranks leave the MLE at rank four.
