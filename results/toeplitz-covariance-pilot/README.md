# Toeplitz covariance pilot archive

- [Research report](report.md) and [machine-readable summary](summary.json).
- [Locked configuration and reproduction](../../research-notes/toeplitz-covariance-pilot/README.md), [model and methods](../../theory/toeplitz-covariance-pilot.md), and [preflight checks](preflight.md).
- [Design and seeds](design.json) contains the full coefficient covariances, PCA targets, Fourier design, complete visit covariances and marginal probabilities.
- [Pattern recovery](pattern-results.json) contains per-fit and per-class subdiagonal calculations, aligned mean covariances and between-fit elementwise standard deviations.
- [Repetition 1](rep-01/), [repetition 2](rep-02/) and [repetition 3](rep-03/) contain results, raw and aligned parameters, posteriors, convergence certificates, iteration logs and runtime samples. [Run log](run.log) records stage exits.
- [Figures](figures/) contains PNG and PDF versions. Each comparable signed heatmap family shares a symmetric color range across the full truth, PCA target, three fits and aligned mean.

This archive covers three paired repetitions and ends at review.
