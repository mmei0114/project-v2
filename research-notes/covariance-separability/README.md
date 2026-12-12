# Covariance separability Oracle pilot

Stage 1 compares the four prespecified designs with five matched seeds. It calls the original design and truth generator, replaces only the covariance loadings of the new scenarios, and shares the same latent normal draws and Bernoulli uniforms. All archived formal inputs are read-only. Stage 2 is reserved for review.

- [Configuration](config.json)
- [Derivation](../../theory/covariance-separability-oracle.md)
- [Independent results report](../../results/covariance-separability/report.md)
- [Run log](../../results/covariance-separability/run.log)

Run from the project root using `yellow`. The two-worker setting limits simultaneous quadrature memory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src"
conda run --no-capture-output -n yellow python research-notes/covariance-separability/run.py --jobs 2
conda run --no-capture-output -n yellow python research-notes/covariance-separability/recheck.py
conda run -n yellow python research-notes/covariance-separability/report.py
conda run -n yellow python research-notes/covariance-separability/make_figure.py
```

Each dataset and scenario have a result JSON, a quadrature JSONL and a compressed file of labels, responses and posterior vectors. Row order is matched within each seed. The configuration digest is checked before reuse. `design.json` includes the spectra and differences at all distinct temporal lags. Every attempted integration budget remains in the output, including checks that fail. The two binary decisions are calculated from marginal class-group probabilities.
