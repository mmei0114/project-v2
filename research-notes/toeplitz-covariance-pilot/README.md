# Toeplitz covariance pilot reproduction

Run from the project root. The locked protocol pairs Dense repetitions 1–3, including their independent 120-subject holdouts. The data use the frozen Easy fixed effects, design and class weights. Each fit uses the original initialization and production configuration. The only DGP change is the pair of full-rank coefficient covariances in [config.json](config.json).

```sh
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
conda run --no-capture-output -n yellow python research-notes/toeplitz-covariance-pilot/run.py verify
conda run --no-capture-output -n yellow python research-notes/toeplitz-covariance-pilot/run.py fit
conda run --no-capture-output -n yellow python research-notes/toeplitz-covariance-pilot/run.py oracle
conda run -n yellow python research-notes/toeplitz-covariance-pilot/figures.py
conda run -n yellow python research-notes/toeplitz-covariance-pilot/report.py
```

The preflight checks the exact Fourier order, spectra, covariance geometry, Dense label streams and the streaming Oracle integration. It writes a full design archive. Fit and Oracle runners reuse complete same-configuration stage artifacts and retain separate checkpoints, parameter snapshots, posteriors, seed metadata, iteration logs, terminal audits and resource samples. The first launcher call resolved to the Dense script and returned its cached results. The corrected launcher verifies that each output belongs to this protocol. The run log preserves both sequences.

See the [derivation](../../theory/toeplitz-covariance-pilot.md), [artifact index](../../results/toeplitz-covariance-pilot/README.md) and [report](../../results/toeplitz-covariance-pilot/report.md). The pilot ends at review after three fits and their paired Oracles.
