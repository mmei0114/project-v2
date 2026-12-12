# Period-4 and Period-5 pilot reproduction

From the project root, run the following with the existing yellow environment.

```sh
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for stage in verify oracle fit; do
  conda run --no-capture-output -n yellow python research-notes/periodic-toeplitz-extension/run.py "$stage" || break
done
conda run -n yellow python research-notes/periodic-toeplitz-extension/figures.py
conda run -n yellow python research-notes/periodic-toeplitz-extension/report.py
```

The [protocol](config.json) locks Period-4 and Period-5, three seed pairs inherited from Period-3, and the exact analytic zero mask. The effective protocol in each scenario also stores the inherited settings. The first two setup attempts exposed a config import-order error and an inherited equality-of-spectra assertion that is specific to the preceding alternating-sign scenario. These issues were corrected in the new pilot preflight before any Oracle or fit ran. Earlier setup messages remain in the run archive. The full-rank inputs were constructed by the formulas throughout.

A scenario requires its design preflight and all three observed-data Oracle checks on both splits before fitting. Failed scenario checks stop that scenario. The launcher reuses completed same-protocol Oracle and fit outputs. Within an interrupted run the underlying workers can resume after completed Oracle blocks, MLE optimization, or the saved certificate. Compatible source, stage metadata and seeds are checked. Marginal integration and all Oracle precision thresholds and production fitting thresholds are inherited. The only new scoring rule is to exclude analytic zero positions from sign accuracy and to evaluate them separately.

[Theory](../../theory/periodic-toeplitz-extension.md) · [Period-4 archive](../../results/period4-toeplitz-pilot/README.md) · [Period-5 archive](../../results/period5-toeplitz-pilot/README.md) · [Comparison archive](../../results/periodic-toeplitz-extension/README.md)
