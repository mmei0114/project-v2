# PCA-reduced mixture GLMMs for discrete longitudinal clustering

The course specification is [Project.pdf](Project.pdf). This study asks whether subject-level dependence separates clusters with identical one-visit marginals, and when truncating covariance directions removes that information. The proposed estimator jointly learns class probabilities, regression coefficients and covariance loadings from discrete trajectories.

## Research record

- Course requirements read. The presentation serves as the formal report and addresses all nine questions in Section 6.
- Primary starting design fixed at four crossed classes, 400 subjects, 50 visits, p = 12, q = 10, r = 4 and equal class probabilities. Pilot checks precede the independent formal datasets.
- The main estimator uses posterior simulation with a categorical Gibbs transition and a corrected independence MH move. The Bayesian comparison fits the same reduced likelihood with proper priors and a structured variational approximation.
- Implementation, pilot validation and all 139 formal jobs are complete. The supplementary analyses cover three longer continuations, three proposal protocols and the oracle rank curve. The 66-page Beamer PDF compiled cleanly and each page was inspected.

## Workspace

- `Project.pdf` is the course specification.
- `src/` holds model, numerical inference, simulation and reporting code.
- `configs/` records study budgets and seeds.
- `results/`, `logs/` and `figures/` hold results, execution records and generated exhibits.
- `references/` records publication details and access.
- `slides/` holds the editable Beamer source, bibliography and compiled PDF.

### Pilot and replication decisions

The pilot retained all primary dimensions and set the fixed-effect contrast to 0.60. The full Oracle classified 77.5% of the middle pilot correctly. Its fixed-group and covariance-group accuracies were 93.0% and 82.75%. The 50-visit fixed and random designs had condition number 1.00. The covariance pair had an exactly matched pointwise variance, a latent trajectory covariance gap of 100 in Frobenius norm and minimum coefficient-covariance eigenvalue 0.05. See `results/pilot.json`.

A common 10-visit schedule would make the pooled 12-column design rank deficient. Short schedules therefore use independent within-cell jitter with all ten visits retained. The separate irregular experiment uses jitter and randomly omits visits. The original-dimension sensitivity sets `p = q + 2`. Count designs retain the binary design's linear predictors, which produce heavy right tails under the log link. The pilot records the count tails and formal experiments keep every simulated response.

Validation passed before formal fitting. The first batch of 16 primary datasets was extended to 50 under the same seeds, budgets and stopping thresholds. The one-factor sensitivities use three matched replicate indices per setting and the matched algorithm and prior comparisons use four. These smaller comparisons are exploratory.

## Model and implementation

Each subject has one latent categorical label. Conditional on class and on a full-rank Gaussian coefficient vector, the DGP draws independent visits using the Bernoulli logit, Poisson log or negative-binomial log family. Negative-binomial size is 3. Equal variance for sine and cosine within each harmonic pair makes the latent pointwise variance constant. Equal sums of pair variances give exact equality of every visit marginal within a fixed-effect group. The full covariance contrast changes the joint distribution. Theory in the deck applies to general known design matrices, with the random-effect columns a subset of the fixed design.

The fitted random effect is `A_k u_i` with a standard `r`-dimensional Gaussian score and unknown `q × r` loading. The full DGP covariances are strictly positive definite. Estimation uses a PSD covariance of rank at most `r` with no isotropic residual term. Class parameters are estimated independently. Class truth and true random coefficients are absent from initialization and estimation. A Hungarian permutation is applied only to scoring. The test scores reuse the training permutation. Membership ARI and NMI compare partitions directly when fitted `K` differs from four.

- `src/model.py` gives data structures, the exact DGP, response kernels, the initialization and scrambled-Sobol Student-t importance quadrature.
- `src/mcem.py` implements the categorical Gibbs sweep, corrected conditional and joint independence MH, Rao–Blackwellized generalized M-step and independent batch-means ascent checks. The likelihood objective is unpenalized. After fitting, spectral summaries use covariance eigendecompositions and projector distances rather than comparing loading coordinates.
- `src/vb.py` fits a Bayesian model with Gaussian priors on an orthonormal logit contrast, fixed effects and loadings. It uses diagonal local/global variational Gaussians and the exact conditional label law. The rank-`r` point estimate evaluates `AAᵀ` at the variational location, and intervals transform draws from the global approximation. Mean transformed posterior covariance could have a higher rank.
- `src/diagnostics.py` runs fixed-parameter chain diagnostics at representative entropy quantiles. `src/followup.py` separates the conditional Student-t and blocked proposals, and continues the first three primary fits at a larger budget and evaluates oracle memberships along the rank curve.
- `src/validate.py` runs derivative and likelihood cross-checks, simulation and rank checks, an MH detailed-balance check, and a rank-two Gauss–Hermite comparison.
- `src/pilot.py` measures design conditioning, rank, latent contrast, observed response distribution, pairwise log-density ratios and Oracle difficulty.
- `src/study.py` executes the registered scenarios, both Oracle benchmarks, held-out scoring, rank selection diagnostics and matched comparisons.
- `src/report.py` calculates intervals across independent replications, writes the result summary, generates vector exhibits and creates Beamer table fragments.
- `src/verify_study.py` checks the run inventory, seed independence, covariance rank, reported values and final TeX log.
- [Literature access and use](references/reading.md) records the DOI, accessed material and methodological connection for each paper.

## Configuration, seeds and scoring

`configs/study.json` records all settings and nominal budgets. For each zero-based replicate index, NumPy expands `SeedSequence([682031, replicate])` to separate data, test, initialization, posterior-sampling and evaluation seeds. Each start has consecutive seed offsets. All seeds appear in the corresponding run record. A sensitivity scenario matches the first three replicate indices. The algorithm and prior comparisons match the first four. Training and test subjects are distinct. The pilot seeds, 2001–2009, and small numerical validation seeds have separate purposes.

Both fitted-likelihood scoring and Oracle evaluation use independent conditional Student-t importance quadrature in the dimension of the relevant covariance. The Oracle audit compares 512 points with an independent 1,024-point scramble, reports effective weight concentration and label changes, and interprets ties separately. At small rank we verified the implementation with tensor Gauss–Hermite quadrature. Likelihoods restore response-dependent log-mass constants.

The study reports both full and PCA-target coefficient-covariance errors, the latent trajectory covariance error, principal subspaces and angles, fixed/mixing recovery, ARI, NMI, row-level confusion and probability scoring. The longitudinal metric gives each subject's contribution an inverse squared visit-count factor. BIC uses `n` independent subjects and the identifiable parameter count. It is descriptive for finite-budget mixture fits. Per-start convergence flags record the ascent gate, covariance stability and independent stationarity residual. Start-level clustering performance from initialization is a scoring diagnostic.

## Reproduce

Run from the project directory. The experiment runner preserves completed JSON jobs and prints their cached status. Use fresh output paths or archive existing generated results before requesting a fresh repetition with different settings.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/bayes-cluster-mpl
export XDG_CACHE_HOME=/private/tmp/bayes-cluster-cache
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

conda run --no-capture-output -n yellow python src/validate.py
conda run --no-capture-output -n yellow python src/pilot.py
conda run --no-capture-output -n yellow python src/study.py --group all --jobs 5
conda run --no-capture-output -n yellow python src/followup.py --jobs 2
conda run --no-capture-output -n yellow python src/report.py
(cd slides && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
conda run --no-capture-output -n yellow python src/verify_study.py
```

Runs used macOS arm64, Python 3.11.11 in `yellow`, NumPy 2.4.2, SciPy 1.16.3, scikit-learn 1.8.0, PyTorch 2.10.0 CPU and Matplotlib 3.10.8. The build uses pdfTeX 1.40.29 from TeX Live 2026, BibTeX and Latexmk 4.87. Wall-clock timing includes fit overhead and can vary with machine load and concurrent jobs.

## Result and figure index

| File or directory | Contents |
|---|---|
| `results/pilot.json`, `results/validation.json` | Pilot and numerical checks. |
| `results/runs/<scenario>-<replicate>-<method>.json` | Raw fit parameters, true parameters, seeds, objectives, per-iteration errors and sampler diagnostics, test score, recoveries and Oracle metrics. VB records ELBO and interval estimates. |
| `results/continuation-*.json`, `results/kernel-diagnostics.json` | Larger budgets on the first three primary datasets and fixed-parameter proposal comparisons. |
| `results/summary.json` | Aggregate uncertainty, coefficients, fits, rank and model sensitivity, comparative accuracy, runtime and coverage. |
| `figures/design.pdf`, `figures/contrasts.pdf` | Analytic response marginals, latent covariance and spectral structure from the simulation design. |
| `figures/confusion.pdf` | Primary Oracle and fitted confusion matrices pooled across subjects after aligning each replicate. |
| `results/oracle-rank-curve.json`, `figures/oracle-rank-curve.pdf` | Matched variation in retained variance and covariance-class accuracy for the primary and tail contrasts. |
| `figures/heatmaps.pdf`, `figures/spectrum.pdf` | True, truncated and estimated covariance from the first primary dataset. |
| `figures/inner.pdf`, `figures/outer.pdf`, `figures/elbo.pdf` | Conditional score traces, first-dataset population fit and variational objective checks. |
| `slides/main.tex`, `slides/appendix.tex`, `slides/references.bib` | Beamer source and bibliographic database. |
| `slides/generated/`, `slides/main.pdf` | Data-driven result macros and table rows, and compiled presentation. |
| `logs/` | Pilot and validation outputs, job progress and any exceptions, plus the Beamer compilation transcript. |

## Main findings and limitations

- Across 50 independent primary datasets, adaptive MCEM averaged 0.314 ARI, 82.8% fixed-effect-group accuracy and 76.1% covariance-group accuracy. The full-covariance Oracle averaged 84.1% covariance-group accuracy. The primary rank-four Oracle preserved nearly the same covariance-group accuracy.
- In the tail contrast the rank-four Oracle retained 80.6% of covariance variance and averaged 51.7% covariance-group accuracy over three datasets. Its group posteriors are exactly tied within each fixed-effect group. At rank six accuracy rose to 69.8%. The full-covariance Oracle gave 69.9%.
- All 50 selected primary fits stopped at the adaptive Monte Carlo cap with unresolved ascent. None met the predefined certification rule. All three larger-budget continuations improved the estimated observed likelihood and later stopped with unresolved ascent. Treat the fitted accuracy and covariance recovery as finite-budget performance.
- The blocked label–score move substantially increased class switching on the selected diagnostic subjects. The fit-level ablations compare endpoints at different precision levels. Runtime alone cannot establish a speedup at equal optimization accuracy.
- Variational Bayes ran faster in the paired experiments and showed more covariance error than adaptive MCEM. Shrinking the loading prior improved covariance recovery on those four datasets. The empirical credible-interval coverage shown in the deck remains below its nominal 90% for several targets.
- Each one-factor sensitivity and the rank references have only three independent datasets. Each Bayesian or algorithm ablation has four. Practical identification and optimization remain sensitive to shorter series, covariance decay, component count and the selected start.
- The consulted sources provided the Booth–Hobert and Huang–Li–Guan abstracts and related material. Their complete papers, including the latter's appendices, were unavailable. See the literature access record for details.

## MCEM convergence investigation

The historical 50-dataset results above describe the original finite-budget algorithm. The follow-up freezes primary replicates 0 and 1 and both original data-driven starts before examining the new experiments. The DGP and observed-data model are unchanged. Formal simulation expansion is paused. The initial task is to distinguish finite-sample E-step noise, incomplete optimization of the weighted GLM, the ascent gate, genuine EM slowdown and between-start differences. Configuration and thresholds are recorded in `configs/convergence.json`.

The two archived checkpoints separate training error and the ascent decision. At 48 training sweeps per subject, increasing the per-class optimizer limit from four to 45 drives the sampled M-step gradient below 7 × 10⁻⁷. It changes the observed-likelihood gain by about −0.005 and +0.012 nats across the two datasets. With the tighter M-step, the 48-sweep candidates gain about 2.05 and 4.21 observed log-likelihood nats. Both fail the original gain gate. The first has a negative quadrature Q difference, while the second has a small positive difference. At both checkpoints the deterministic quadrature EM step still improves the objective by over 3 nats, even though the archived observed score already meets the legacy residual threshold.

The convergence implementation and [derivation](theory/mcem-convergence.md) use four independent training chains, four fresh validation chains per look, correlated-error estimates, tighter M-step optimization, and a paired numerical likelihood check for MCMC-generated proposals. A classwise score covariance expansion is evaluated before reduction in the validation surrogate. The reduction and rotation checks run independently of the fitted experiments. [Reading notes](references/convergence-reading.md) give the source access and the specific basis for each change.

### Reproduce the targeted checks

The follow-up reads the existing baseline data seeds and initializations. Its records go to `results/convergence/`; independent validation changes neither the original results nor the original deck. The numerical comparison has two stages. First inspect the deliberately frozen importance-node fit for surrogate overfitting, then use the re-anchored Gauss–Hermite fit and independent QMC audits as the likelihood reference.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/bayes-cluster-mpl
export XDG_CACHE_HOME=/private/tmp/bayes-cluster-cache
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

conda run --no-capture-output -n yellow python src/validate_convergence.py
conda run --no-capture-output -n yellow python src/convergence_experiment.py references --jobs 3
conda run --no-capture-output -n yellow python src/convergence_experiment.py attribution --jobs 3
conda run --no-capture-output -n yellow python src/convergence_experiment.py refine --jobs 3
conda run --no-capture-output -n yellow python src/convergence_experiment.py mcem --jobs 3
conda run --no-capture-output -n yellow python src/convergence_experiment.py acceleration --jobs 2
conda run --no-capture-output -n yellow python src/convergence_experiment.py ecme --jobs 2
conda run --no-capture-output -n yellow python src/report_convergence.py
```

- `convergence_reference.py` implements adaptive importance and Gauss–Hermite integration, an identifiable coordinate chart, weighted M-steps, reduction and directional score residuals.
- `convergence_experiment.py` fixes the observations and original starts, performs the same-sample four-versus-tolerance M-step experiments, and generates the independent likelihood references.
- `adaptive_mcem.py` implements the paired ordinary and expanded methods. The SQUAREM pilot starts at the same data-driven initialization. The loading-only ECME continuation starts at the archived selected fits and compares its optional block with the just-accepted PX update inside each iteration. Its clock has a different starting point and cannot be compared directly to the from-initialization clocks.
- `validate_convergence.py` checks reduction on the original predictor and covariance scales, Gaussian surrogate gain, identity-expansion equivalence, score differentiation and numerical rotation error.
- `convergence_information.py` uses the conditional complete score variance and expected complete curvature to quantify missing information along identifiable directions. It checks the curvature through finite differences of the same frozen numerical likelihood and records the fitted state used.
- The `.jsonl` files hold sequential diagnostics for failed and accepted attempts. Final `.json` runs include the endpoint parameters, timing, independent integration audits and multi-chain diagnostics. The summary rechecks comparable accuracy using the refreshed reference, regardless of which references were available when a run finished. The `--partial` report flag exposes pending run records during analysis.

### Diagnostic evidence

On primary dataset 1, ten deterministic EM iterations with four optimizer steps and ten with the optimizer solved to tolerance differ in audited likelihood by about 0.02 nats. The terminal weighted M-step residual decreases from 6.63 × 10⁻⁵ to 6.15 × 10⁻⁷. The latter EM path still trails the refreshed direct reference by about 28.9 nats. Deterministic PX-EM leads ordinary EM by about 2.2 nats at iteration ten. This is a finite-iteration gain, with an endpoint that still has appreciable covariance motion and distance to the reference.

The Louis decomposition on an identifiable loading-scale direction gives missing-information fractions 0.730 and 0.739 at the first archive and the second refreshed reference, respectively. The same check on the last fixed harmonic gives 0.344 and 0.355. These are directional curvature diagnostics, with a numerical check against the frozen-rule likelihood's central second difference. They do not estimate the spectral radius of the full EM map.

On fixed high-, medium- and low-entropy subjects, increasing retained samples from 32 to 512 per chain decreases membership MCSE from about 0.028 to 0.006–0.008. In the 512-draw comparisons the worst split/folded R-hat is below 1.005. Burn-in 40 shows no consistent improvement over burn-in 10 when both initialize from the same conditional Student-t proposal design. This comparison concerns the specified states and statistics. Full-data candidate gains remain independently checked during the fit.

The frozen-node optimizer demonstrated severe numerical overfitting. For one start the final frozen objective was −10743.90, versus −11338.37 nats on independent refreshed 4,096-point importance quadrature. The re-anchored Gauss–Hermite references for initial start 1 reach −11160.37 and −11080.13 on the two datasets. Their GH9 stationarity residuals are 1.16 × 10⁻⁴ and 5.07 × 10⁻⁵. These values provide audited local comparisons at the same model and data, with no global optimum guarantee.

At the refreshed dataset-2 reference, a single ordinary MCEM update trained on four chains of 16 draws moves the largest relative covariance by 0.0213. PX-MCEM moves it by 0.0232. The same nested chains with 64 draws per chain give 0.0125 and 0.0118. With 256 per chain they give 0.0057 and 0.0047. All six perturbations decrease the independently integrated observed likelihood under the refreshed rule. This is direct evidence of the stochastic update floor at an approximately stationary point, not a reason to relax the 0.015 threshold. Repeated observed-likelihood rescues can keep the comparison protocol at 16 draws per chain despite this noise. The ECME-continuation pilot explicitly increases sampling after repeated rescues and otherwise keeps the same evidence requirements.

The replay commands reconstruct candidate parameters from the saved training streams and original acceptance decisions. They independently evaluate an early common target five nats above the archived selected likelihood. This allows a matched intermediate accuracy timing without treating that target as convergence.

```sh
conda run --no-capture-output -n yellow python src/convergence_information.py
conda run --no-capture-output -n yellow python src/convergence_chains.py
conda run --no-capture-output -n yellow python src/convergence_noise_floor.py
conda run --no-capture-output -n yellow python src/replay_convergence.py 0 mcem
conda run --no-capture-output -n yellow python src/replay_convergence.py 0 pxmcem
```

The original cold-start comparator queue included extra ordinary/PX pairs beyond the first matched dataset. After confirming the sampling floor on the fixed reference, five cold-start variants that had not launched were deferred before launch. The completed first-dataset ordinary/PX pair, the other started ordinary fit, both starts of the deterministic references, and the dataset-2 acceleration and archived-continuation comparisons remain in the assessment. The deferred records are explicitly tagged and carry no estimates. To reproduce this budget decision for a clean follow-up, run `convergence_experiment.py defer-unused-comparisons` before the adaptive comparator command. The independent endpoint audit uses `src/audit_convergence.py` after the stochastic runs.

### Verified local result

On dataset 2 at the first original initialization, PX-MCEM with safeguarded SQUAREM reached the local certification criteria in 28 accepted updates. The final three relative covariance changes were 0.01469, 0.00772 and 0.00835. Four terminal chains gave a worst monitored rank-normalized split/folded R-hat of 1.0052 and a minimum bulk ESS of 714 on the selected score and membership diagnostics. The full-data last-update Q gain had MCSE 0.013 nats, bulk ESS 887 and R-hat 1.0012. The last candidate passed the separate observed-likelihood gate. The refreshed GH9 endpoint likelihood was −11080.63, 0.51 nats below the same-start numerical reference, and its normalized observed score residual was 3.71 × 10⁻⁴. Multiple independent importance quadratures also fall within the prespecified two-nat target. This run provides evidence of local convergence on the stated dataset, with its full trajectory in `results/convergence/pxsquare-1-0.json`.

In the dataset-1 matched early-target replay, the first ordinary and PX iterates clearing the independently checked threshold −11188.12 were updates 10 and 9. Recorded elapsed times were 133.4 and 123.7 seconds. This is an intermediate-target comparison under concurrent jobs. It does not measure time to a common certified endpoint.

The deck's new MCEM follow-up appendix records the verified local result and audit methods. The original estimates and the original zero-of-fifty certification statement refer to the original algorithm. No new 50-dataset fit has been launched.

### Follow-up decision

Seven adaptive fits finished and five secondary cold-start fits were deferred. The guarded PX + SQUAREM path satisfied the local diagnostics on both datasets.

| Dataset and reference | Accepted updates | Endpoint log likelihood | Gap to numerical reference | Interpretation |
|---|---:|---:|---:|---|
| 2, same-start refreshed numerical reference | 28 | −11080.63 | 0.51 nats | Satisfies the prespecified comparison and the local certificate |
| 1, post hoc numerical reference from ordinary MCEM's endpoint | 68 | −11144.32 | 0.42 nats | Independently corroborates local convergence in the higher-likelihood basin reached by stochastic fitting |

For dataset 1, the ordinary and PX-from-initialization runs both exhausted 75 updates. Their independently evaluated terminal likelihoods were −11144.55 and −11149.44. The two original direct-likelihood starts found lower likelihoods, −11160.37 and −11181.29. Re-anchoring a direct refinement at the completed ordinary MCEM fit raised the numerical target to −11143.91. Because the lower-order QMC comparison differed from GH9 by more than 0.75 nats, two additional independent 8,192-point audits were run. Both agree with GH9 within 0.31 nats. The guarded algorithm's post hoc result remains distinguished from the prespecified same-start test.

The loading-block ECME continuations met the local stability checks. They failed the full reference comparison, through a materially lower likelihood on dataset 1 and one out-of-tolerance independent scramble on dataset 2. PX alone supplied a modest early gain and did not solve the outer convergence problem. Guarded PX + SQUAREM is the candidate for further testing. The high precision needed near the optimum, the cold-start basin differences and the limited matched timing comparison remain relevant. The original 50 replicates have not been rerun.

The updated [72-slide Beamer PDF](slides/main.pdf) has a six-slide convergence addendum. The [follow-up summary](results/convergence/summary.json), [cost and covariance trace figure](figures/mcem-convergence.png), and [iteration logs](results/convergence/) retain the evidence separately from the original study.

## Guarded PX-MCEM + SQUAREM validation

The validation protocol fixes original replicate indices 0–9 and uses original initialization 0, which was also the archived selected start on all ten datasets. Replicates 0 and 1 appeared in the exploratory convergence work and are identified separately. Replicate indices 2 and 5 are fixed for the matched ablations before the new runs. The data seeds, initialization seeds and test datasets are reused. The original 139 run records remain the historical comparison. Algorithm details, precision rules, limits and the rollout trigger appear in [configs/guarded_validation.json](configs/guarded_validation.json).

[Derivation and implementation notes](theory/guarded-px-squarem.md) give the expanded complete-data law, Gaussian covariance update, reduction map, loading alignment, squared extrapolation, and both levels of fallback. The mandatory local certificate combines independent-chain checks, Monte Carlo error on the full-data gain, the weighted GLM residual, three accepted covariance displacements, the observed score, and an independently integrated gap to a local direct-likelihood refinement. Grid and scramble agreement are empirical checks on the precision of the numerical comparison. A local refinement cannot identify the global mixture optimum.

Run the validation from the project root with the existing `yellow` environment and Numba 0.64.0 for the fused Bernoulli reductions. Worker counts below are for eight logical cores, one numerical-library thread per fit.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run --no-capture-output -n yellow python src/guarded_validation.py primary --jobs 6
conda run --no-capture-output -n yellow python src/guarded_validation.py ablation --jobs 2
conda run --no-capture-output -n yellow python src/report_guarded_validation.py --matched
```

[The validation report](results/guarded-validation/report.md) and its [machine-readable summary](results/guarded-validation/summary.json) use one-based dataset numbers for presentation. Raw logs use zero-based archives. Each `.jsonl` contains the random seeds, M-step residuals, independent Q diagnostics, guard decisions, accepted parameters and numerical move audits. The matching `.json` adds higher-order endpoint quadratures, held-out chain traces summarized by statistic, the numerical reference trace, and paired recovery metrics. The terminal checkpoint is saved before this last phase so the endpoint remains available if a reporting or integration error occurs.

Implementation checks on a fixed small irregular Bernoulli dataset re-used the same chain draws on the reference and fused weighted GLM paths. The fitted loading difference was 4.34 × 10⁻¹³ in Frobenius norm. The fused integration scores agreed with the original evaluator to 3 × 10⁻¹² absolute tolerance. A synthetic rotation, the unit-step SQUAREM identity, shrinkage to the last accepted map after repeated likelihood rejection, and the shadow audit for the unguarded arm were also verified. The original study's inventory and compiled PDF passed `src/verify_study.py`.

The prespecified rollout requires at least nine local certificates among the ten archived datasets and agreement on all endpoint and accepted-move numerical audits. The test includes all ten fits. The local stopping flag, based on three quiet updates and a small score, can fire before the two-nat reference test passes. A small M-step score assesses the current conditional objective, while a small observed score can coexist with an extended, weakly curved neighborhood of the observed likelihood.

For a rejected endpoint, the optional block probe compares the endpoint with the same-basin numerical reference, both jointly and with selected blocks replaced one at a time. It uses the original data and re-anchored GH7/GH9; it has no effect on the frozen results or the rollout. Rotation-invariant covariance displacements are reported per class. The block differences are conditional likelihood comparisons and may be negative because the optimized fixed effects, mixture weights and covariances interact.

```sh
conda run --no-capture-output -n yellow python src/diagnose_guarded_endpoint.py 4
```

### Outcomes on the first ten datasets

Four of ten fits passed the full local certificate, on datasets 2, 3, 8 and 10. All ten passed the endpoint quadrature and accepted-move audits. Nine met the inner stopping rule. Five of those nine still exceeded the two-nat conservative gap by enough to fail the reference test. The sixth failure, dataset 7, used all 75 outer updates, with final covariance displacements between 3.82% and 7.01% and a 25.61-nat conservative gap. The final 16-draw validation on dataset 7 was sufficient for its positive Q lower bound but had Q-gain R-hat 1.0255, bulk ESS 55 and MCSE 0.292 nats. Acceptance and terminal accuracy answer different questions. The 9/10 rollout gate failed. The full main and sensitivity runs were withheld. The current Beamer body records the preceding study, and the original results serve as historical comparison.

The main bottleneck is residual joint movement after local stability appears. Every main fit's largest attempted weighted GLM residual was below 6.67 × 10⁻⁷, and every terminal diagnostic chain passed its criteria. The five apparently stable failures still required a largest class-specific covariance displacement of 13.8%–48.0% to the numerical reference. Joint likelihood improvement persisted in the fixed-effect, mixture and covariance probe even when replacing a single block reduced the likelihood. Procrustes alignment and covariance-based distances identify observable changes in these cases. The archived slow-direction and multiple-start evidence still applies. This validation uses one matched stochastic initialization and only local numerical references.

At the dataset-7 endpoint, nested training runs with 16, 64 and 256 retained draws per chain gave covariance movements of 4.06%, 3.01% and 2.94%. The order-7 quadrature E-step gave 2.95%. Higher sampling precision brought the one-step movement toward the deterministic value, which still exceeded the stability threshold and gained 2.843 nats independently under GH7. The latest small-budget sampling adds measurable noise, and substantial observable ascent remains when that noise is removed. This retrospective probe fixes the endpoint and uses just one set of nested chains. It leaves the validation verdict unchanged.

```sh
conda run --no-capture-output -n yellow python src/diagnose_guarded_endpoint.py 6 --sampling
```

On dataset 3, ordinary MCEM, PX-MCEM, and guarded PX-MCEM with SQUAREM reached the common independently checked likelihood and score target in 479.2, 355.3 and 381.9 wall-clock seconds, respectively. The corresponding updates were 24, 19 and 16. Thus PX reduced both time and steps at that target, while SQUAREM removed three more steps and introduced additional wall time. On dataset 6 no arm reached the common target. Across both datasets, the guarded SQUAREM arm had a modest terminal likelihood advantage over the PX-only arm of 0.13 and 0.49 nats. The no-observed-safeguard arm stopped at the sampling cap on both, despite favorable shadow checks on its final base candidates (Q lower bounds −0.0348 and −0.0282 nats). The safeguard's observed benefit here was rescuing valid advances. No arm had an independently confirmed decrease. The unguarded timing includes shadow quadrature. Fit wall-clock times include parallel resource contention, with no standalone timing speed claim.

All ten improved the training likelihood over the previous archived fit, by 38.40 nats on average under the same GH9 rule. The paired mean training Brier change was −0.0379 and training ARI changed by +0.0146. Mean fixed-effect and covariance grouping accuracy changed by +2.0 and +0.83 percentage points. Relative full-covariance error fell in five datasets and rose in five. The average changes in fixed-effect RMSE and relative covariance error were −0.0054 and −0.0170, and their paired intervals covered zero. Mean held-out ARI changed by −0.0025 and held-out log score by −0.0254 nats per subject. The matched results support gains in the fitted objective with variable gains in classification and recovery.

The [report](results/guarded-validation/report.md) gives all 16 fit outcomes, numerical checks and paired comparisons. The [matched trajectories](results/guarded-validation/matched-trajectories.png) show the covariance windows, likelihood and independently confirmed target crossings.

## Joint likelihood refinement after adaptive PX-MCEM

The [joint validation protocol](configs/joint_validation.json) fixes the six failed guarded endpoints, corresponding to datasets 1, 4, 5, 6, 7 and 9. The paired comparison restarts all three arms at the identical archived parameter for each dataset. Adaptive PX-MCEM and Guarded PX + SQUAREM retain the original kernel, tolerances and sampling budget. The new arm takes damped joint steps in mixture logits, fixed effects and locally identifiable loadings, then applies the original PX acceptance and certification rules. The cold-start run on dataset 7 exercises an initial PX phase and a local trigger with no reference likelihood in the Newton stopping rule. It is a standalone path check and is excluded from the paired timing comparison.

[The mathematical derivation](theory/joint-observed-refinement.md) gives the full mixture score, Louis information including the fixed-effect/loading cross block, and the projected Newton system with spectral damping, independent likelihood checks and PX fallback. [The reading notes](references/joint-refinement-reading.md) document the accessible primary and supplementary sources. Improved fits must be credited to the hybrid when the decisive updates are made by the quadrature-based optimizer. MCNR would estimate its derivative moments with simulation.

The first-dataset and fourth-dataset information calculations reproduced the existing Fisher score and matched central differences of a frozen-node likelihood. In both, GH5 and GH7 agree that the observed information has negative eigenvalues at the checkpoint. Conditioning on fixed effects masks the negative loading curvature in dataset 4, which appears in the Schur complement. This motivated a bounded spectral floor, damping and observed-likelihood line search even in the small-score regime.

Run from the project root with one numerical-library thread per worker. The first four groups can be run in separate shells. These are diagnostics on the six failed cases and one cold path, with the old results intact.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run --no-capture-output -n yellow python src/joint_validation.py baselines --jobs 4
conda run --no-capture-output -n yellow python src/joint_validation.py curvature --jobs 2
conda run --no-capture-output -n yellow python src/joint_validation.py joint --jobs 2
conda run --no-capture-output -n yellow python src/joint_validation.py cold --jobs 1
conda run --no-capture-output -n yellow python src/report_joint_validation.py
```

The joint timing target uses each archived reference's upper numerical estimate minus two nats and the same score threshold, checked at saved iterates. The archived value only supplies a stopping neighborhood in the paired diagnostic and a comparison target. It supplies no candidate vector, metric, or search direction. Optimization, endpoint audits and retrospective checks have separate recorded costs. The 9/10 expansion requirement has no new decision from these six selected continuations. The fifty-replicate main study is on hold.

The diagnostic soft clock is 600 seconds per continuation. A Gibbs/MH attempt or an integration already in progress can finish past it. Report timing includes concurrent job effects. Both stochastic baselines restart their adaptive sampling schedule at the same checkpoint, with identical chain streams until their state trajectories differ. The joint arm uses disjoint seeds for its safeguard and final PX phase.

Two postfit probes distinguish mechanism from certification. The first zeros only the fixed/loading cross block while preserving the score, all other curvature, spectral floor and guard; it tests one direction from each stored endpoint. The second checks whether a small-score Newton endpoint whose PX verification was unresolved still has materially negative observed curvature. Neither probe changes the fitted endpoints.

```sh
conda run --no-capture-output -n yellow python src/joint_validation.py cross-probe --jobs 1
conda run --no-capture-output -n yellow python src/joint_validation.py terminal-probe --rep 3 --jobs 1
```

The GH7 information matrix was indefinite at five of the six entry checkpoints, with one to three negative eigenvalues in the identifiable chart. The complete-information-scaled fixed/loading cross-block norm ranged from 0.299 to 0.340. Conditioning on fixed effects kept the loading block positive in four of the five indefinite cases, and profiling fixed effects exposed negative loading curvature in all four. The largest GH7 finite-difference discrepancy across the six fixed, loading, mixture and combined-direction checks was below 3.0 × 10⁻⁸. The single-step cross-block probe gave a larger guarded gain with the full block in four of six cases. At the same step length the advantage ranged from 0.321 to 0.969 nats on those four, whereas in the other two the full direction underwent more backtracking. The result supports retaining cross terms in the local direction and recording how often damping is needed, with no claim of a uniform single-step gain.

All six audited hybrid endpoints had positive-definite observed information under GH5 and GH7. The smallest scaled GH7 eigenvalues ranged from 0.0121 to 0.0569. These diagnostics are consistent with locally concave neighborhoods at the audited endpoints. A small-gain stochastic regime persists after the deterministic refinement, and the original accepted PX update window remains required.

### Matched continuation outcomes

The hybrid crossed the common independent likelihood and score target on all six datasets in 39–355 seconds, and all six still met it at their audited endpoints. Adaptive PX-MCEM and Guarded PX + SQUAREM each crossed on four of six, with final independent accuracy on three of six. Dataset 5 explains the difference between crossing and endpoint counts for both baselines. Its endpoint estimate was within two nats under GH9, but one independent high-order scramble was lower and pushed the conservative gap to 2.161 nats. The hybrid was faster on the four datasets where all three arms crossed. On dataset 7 its final independent likelihood exceeded even the archived reference's upper estimate by 2.35 nats, which also shows the limitation of a fixed local reference.

Only the two stochastic continuations on datasets 6 and 9 met the complete certificate, giving 2/6 for each baseline. All six hybrid arms reached the stochastic sampling cap without an accepted stable three-update window, giving 0/6 full certificates. Their final PX attempts had negative upper bounds on the independent Q gain. Five had negative observed comparisons. Dataset 7's last PX attempt had a small positive Hermite gain of 0.025 nats and discordant scramble estimates relative to the numerical margin. The observed optimization bottleneck improved, while the stochastic certification requirement remains an empirical limitation of this hybrid design. In particular, the evidence does not support a speed claim at equal full certification status.

The dataset-7 original-initialization demonstration triggered after 14 PX updates. Nine guarded joint updates moved the GH5 objective from −11394.65 to −11318.12 within the soft clock, and the endpoint audit gave −11318.04. It was 32.33 nats below the conservative archived local reference and had no remaining time for PX verification. This single demonstration establishes that the warm-start path works and leaves the end-to-end efficiency from original initialization unresolved.

[The joint comparison report](results/joint-validation/report.md) includes every continuation and the standalone run. Per-run files in [the run directory](results/joint-validation/) include full iterations, backtracking and guard estimates, boundary checks, independent precision and chain results, and the original recovery metrics. The original 9/10 gate still applies. The formal fifty fits and slides were left as historical records.

## Fixed-parameter endpoint certification

The [frozen endpoint protocol](configs/endpoint_certificate.json) tests the current joint refinement on new data without introducing an acceleration scheme. The final candidate uses existing Gibbs/MH, joint MH and adaptive PX, followed by the existing damped joint Newton method. SQUAREM showed no clear advantage over PX at matched numeric accuracy, so it remains a historical comparator. The warm phase stops after three small audited observed moves and a small observed score, on return of the adaptive routine, or at 26 updates or a soft budget of 650 seconds. The Newton phase stops after a guarded gain below 0.0003 nats per subject, covariance movement below 0.003 and the original small-score check, or on unresolved advancement or exhaustion. The overall optimization budget is 1,500 seconds and at most 28 joint updates. These are optimizer controls. The certificate is computed separately at the returned parameter, with independent diagnostic work timed separately.

The new certificate keeps the original numerical thresholds for observed likelihood precision, score, reference gap, conditional optimization and Monte Carlo precision. It uses regular identifiable information, two independently constructed deterministic PX maps, and new Gibbs/MH chains at the frozen endpoint in place of requiring three stochastic proposals to move it. In the full-data chains, use the deterministic PX candidate as a common fixed contrast and estimate the original Q statistic, Monte Carlo standard error and effective sample size independently. The likelihood agreement criteria remain at 0.15 nats for Hermite order and 0.75 nats for the independent absolute RQMC checks. The deterministic map's paired integration precision is checked more closely because the contrast is typically small. The fixed-point argument, numerical safeguards and limitations appear in [the derivation](theory/fixed-endpoint-certificate.md).

The same new criteria apply to all six retrospective datasets and three archived methods, while the original certificates remain recorded. The retrospective joint results use the last Newton iterate, including dataset 7, whose older final fit also included one subsequent accepted PX step. Separately, datasets 11–20 begin from their own original start 0 and do not use a previous fitted state. The earlier fits are excluded from the rollout gate. The frozen gate requires at least nine new certificates and all independent precision and accepted-move audits to pass.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run --no-capture-output -n yellow python src/validate_fixed_endpoint.py probe --jobs 4
conda run --no-capture-output -n yellow python src/validate_fixed_endpoint.py retrospective --jobs 3
conda run --no-capture-output -n yellow python src/validate_fixed_endpoint.py validation --jobs 5
conda run --no-capture-output -n yellow python src/report_fixed_endpoint.py
```

The [results directory](results/fixed-endpoint/) retains accepted parameters, rejected line-search trials, fixed-map proposals, independent endpoint and local reference audits, subject diagnostics and full-data chain summaries. The original archives are read-only inputs to this experiment.

On a separate small irregular dataset, the analytical expanded Q gain agreed with direct node-by-node evaluation within 1.95 × 10⁻¹³ nats. An orthogonal loading rotation preserved all recorded fixed-point displacements to floating-point precision. At the first four historical Newton endpoints, the GH9 deterministic covariance moves were 0.12%–0.39%, with independently paired GH9 observed gains from 0.00049 to 0.00601 nats. Each also passed the independent fixed-parameter chain checks. The old cap-based stochastic failures remain recorded alongside these retrospective results.

All six Newton anchors passed the two-order deterministic PX sub-check. Dataset 7 had the largest remaining motion, 1.246% in covariance and an independently supported gain of about 0.062 nats. Its positive deterministic Q gain of 0.043 nats and the later rejected stochastic candidate at a slightly different anchor answer different questions. Across the other anchors the deterministic gains and covariance displacements were substantially smaller than the old attempted motions. The pattern supports finite-sample perturbation as the primary explanation of the apparent conflict at most endpoints, while showing residual movement in dataset 7.

All six Newton anchors also passed the full retrospective endpoint checks. The GH9-compatible positive information lower estimates ranged from 0.0114 to 0.0561, and the fixed full-data Q-chain MCSE ranged from 0.00064 to 0.00596 nats. Five of the six conservative reference gaps were between 0.090 and 0.813 nats. Dataset 7 exceeded the archived reference. The historical zero-of-six result remains in its original report under the three-accepted-step rule.

### External validation and formal run

All ten untouched validation datasets passed the frozen endpoint certificate from archived initialization 0. The largest conservative likelihood gap was 0.542 nats against the original two-nat bound. The largest observed score residual was 2.38 × 10⁻⁴. The largest GH9 deterministic covariance displacement was 0.791%, against the 1.5% stability bound. All accepted fit steps and independent likelihood audits agreed. Dataset 12 reached the optimization clock limit and passed the separate fixed-parameter audit. The formal trigger was 9/10, and the observed count was 10/10.

On the earlier six-dataset continuation, applying the new rule to all three methods yielded six certificates for the Newton-only endpoints and one each for Adaptive PX-MCEM and Guarded PX + SQUAREM. Each stochastic comparator had two historical certificates. One of those historical passes had negative identifiable curvature and exceeded the endpoint reference-gap constraint under the new independent audit. The old and new columns in [the fixed-endpoint report](results/fixed-endpoint/report.md) keep their different interpretations.

The formal run started after the gate passed and completed on December 10, 2026. The ten external validation fits already used the frozen production algorithm. The run added the other 40 main archives and three repeats each for the nine prespecified sensitivity scenarios. They cover smaller and larger samples, shorter series, both directions for original covariance dimension, lower retained rank, tail information, weaker covariance separation, and irregular observation schedules. The nine scenarios are a subset of the original sensitivity inventory.

The [source manifest](results/fixed-endpoint/frozen-source.sha256) verifies the implementation and configuration fingerprints used in the formal run. After a machine-side interruption, 37 completed results were reused and unfinished jobs were restarted from their frozen initializations. The interrupted JSONL records are retained alongside the restarted logs. The [formal job log](logs/fixed-endpoint-rollout.log) includes repeated entries for reused results. Per-fit timings measure the recorded successful execution of each job and exclude interrupted attempts and queue delay.

The [50-fit comparison report](results/fixed-endpoint/formal-report.md) refreshes from completed records. It separates datasets 1–10 used in development, frozen external validation datasets 11–20, and additional formal datasets 21–50. It also reports the combined 40 datasets unused for tuning. For recovery, the old and hybrid estimates are evaluated by the same per-dataset quadrature on the same training and test samples. All available pairs enter, including any uncertified endpoints. For cost, report the time to produce certified hybrid endpoints and their independent audit costs, with the original selected-fit and two-start search costs alongside. The independently checked likelihood and score threshold determines whether an archived endpoint attained comparable numerical accuracy. The archived clock alone provides no time-to-target result for an endpoint below the target.

The hybrid certified 48/50 main fits, including 39/40 outside development and 29/30 in the additional formal datasets. All 50 met the common likelihood and score target. Datasets 7 and 49 failed the positive identifiable observed-information check at both Hermite orders. The frozen rule also certified 23/27 sensitivity fits. The [per-fit endpoint report](results/fixed-endpoint/report.md) gives the stopping reason, independent likelihood, information, score, covariance displacement, reference gap, chain diagnostics and timing for every fit.

The full-truth covariance error decreased from 0.5623 to 0.5437, training ARI increased from 0.3138 to 0.3246, and held-out Brier decreased from 0.6239 to 0.5827. Held-out ARI and subject log-score intervals span zero. For certified main fits, the optimization median was 779 seconds and the optimization-plus-audit median was 1,426 seconds, with a 90th percentile of 1,821 seconds. All 50 archived fits fell below the common numerical target at the Hermite screen. On four historical continuation cases where all methods reached the common local target, joint Newton took 39–174 seconds and Guarded PX + SQUAREM took 140–606 seconds. The [updated Beamer presentation](slides/main.pdf) reports the formal results.

```sh
conda run --no-capture-output -n yellow python src/report_formal_hybrid.py --jobs 1
```

After the formal inventory is complete, regenerate the Beamer section and compile the existing presentation.

```sh
conda run --no-capture-output -n yellow python src/render_formal_slides.py
(cd slides && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
```

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run --no-capture-output -n yellow python src/validate_fixed_endpoint.py rollout --jobs 8
conda run --no-capture-output -n yellow python src/report_fixed_endpoint.py
```

## Sample-size pilot

The [prespecified sample-size pilot](configs/sample_size_pilot.json) varies only the number of independent subjects. It adds five fresh runs at n=1,000, three at n=2,000 and one feasibility run at n=5,000. All runs retain T=50, K=4, p=12, q=10, r=4 and the complete main-study generating parameters. The runner verifies the truth against the primary experiment and calls the frozen `fit` and `finish` entry points with their original budgets, quadrature orders and certificate. The n=400 references come from the 50 formal main fits. The pilot uses independent datasets across repeats and sample sizes.

Each replicate keeps its seeds, initialization, latest accepted step, complete fit checkpoint, complete audit checkpoint, iteration JSONL and one-second resource log. A restart can reuse the fit or audit checkpoint. A mid-fit interruption restarts the fit from its original initialization and retains the earlier log. The OS process high-water mark supplies peak RSS. Process CPU divided by elapsed wall time gives utilization relative to one logical core. The independent likelihood, both deterministic PX maps, Louis information, local comparison and terminal chains use the original certificate. The primary rank-4 and full-rank Oracle classifiers are scored on the same data with the established Sobol precision and a separate higher-budget check. The [pilot report](results/sample-size-pilot/report.md) retains every scheduled repeat and separates the feasibility result from the replicated groups.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
conda run --no-capture-output -n yellow python src/sample_size_pilot.py 1000
conda run --no-capture-output -n yellow python src/sample_size_pilot.py 2000
conda run --no-capture-output -n yellow python src/sample_size_pilot.py 5000
conda run -n yellow python src/report_sample_size_pilot.py
```

The configured run uses at most three simultaneous n=1,000 fits, two n=2,000 fits and one n=5,000 fit, with one native computation thread per fit to limit memory pressure and nested parallelism. A separate fixed-workload benchmark measures speedup divided by the number of workers, with independent checks for batching, vectorized likelihood arithmetic and cache reuse. The benchmark does not enter inference or certification.

All nine runs finished on December 10, 2026. From n=1,000 to n=2,000, mean ARI increased from 0.4300 to 0.4568, full-truth covariance error decreased from 0.3130 to 0.2603, fixed-effect RMSE decreased from 0.0605 to 0.0413, and projection distance decreased from 0.1898 to 0.1393. Mixing-proportion RMSE rounded to 0.0118 at both sizes. Full-rank Oracle ARI was 0.5022 and 0.5099. These are small independent pilot groups. All fits enter the averages, with 4/5 and 2/3 passing the frozen certificate. The two failures at these sizes were isolated to independent likelihood precision.

The n=5,000 run completed on a 16 GiB host in 107.0 minutes with 7.20 GiB peak process RSS and 99.25% of one core on average. The fixed-parameter audit consumed 78.6 minutes, including 23.1 minutes for two deterministic PX map fits. Both optimizer phases reached the frozen clock bounds. The endpoint failed independent likelihood precision, identifiable score, observed information, deterministic PX stability and the local reference criterion. The conservative likelihood gap was 651.68 nats versus the original 25-nat bound at this n. The resulting ARI of 0.3624 describes this unverified fit and does not establish an n=5,000 recovery trend.

The [fixed-workload benchmark](results/sample-size-pilot/kernel-benchmark.json) used an archived n=1,000 pilot fit. Streaming GH9 nodes by subject batch reduced isolated process peak RSS from 1.625 to 0.441 GiB at 30.28 versus 30.37 seconds with identical recorded outcomes. Doubling the batch size took 27.71 seconds. The NumPy vectorized Bernoulli reducer took 34.67 seconds and agreed in score to 1.2 × 10⁻¹³. An existing exact-key cache hit took about 1.75 microseconds after its first evaluation. Across six fixed GH7 tasks, two workers delivered 1.89× speedup at 94.6% efficiency, and three delivered 2.52× at 84.1%. These measurements apply to the benchmark kernels. The candidate implementation was kept out of the pilot.

```sh
conda run --no-capture-output -n yellow python src/benchmark_sample_size_pilot.py
conda run -n yellow python src/report_sample_size_pilot.py
```

## Shared covariance subspace maximum likelihood

The prespecified pilot uses main-study datasets 1–5, the original full-rank DGP, and the same archived training and test seeds for (s=4,6,8,10). It uses no prior or penalty. Pooled PCA from the formal independent fit initializes the common plane, and a training-likelihood check can choose a nested start in a larger parameter space. Joint observed-likelihood Newton uses Grassmann graph coordinates, class loading gauges, the original paired integration safeguard and an independent constrained reference. The official MCEM estimator remains the main-study pipeline. See the [model, derivations and literature](theory/shared-subspace-mle.md) and the [complete paired report](results/shared-subspace/report.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
conda run --no-capture-output -n yellow python src/run_shared_subspace.py verify
conda run --no-capture-output -n yellow python src/run_shared_subspace.py first
conda run --no-capture-output -n yellow python src/run_shared_subspace.py rest --jobs 3
conda run -n yellow python src/report_shared_subspace.py
(cd slides && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
```

Study-specific cutoffs and budgets are in [the pilot configuration](configs/shared_subspace.json). Results contain a basis and class factors, accepted parameter checkpoints, optimizer and independent integral logs, per-class covariance and eigenvalue recovery, training BIC decisions and wall time. A local positive-information certificate does not establish the global maximum across mixture basins. The five data sets can reveal paired improvements and failure modes, with substantial uncertainty in the estimated dispersion and test ARI effects.

The five paired cases produced all 20 fits and respected the nested likelihood ordering. Certification counts for s=4, 6, 8 and 10 were 3, 4, 4 and 4. For s=6, full-truth covariance error was 0.4437 versus 0.5104 in the paired independent continuation, and projection error was 0.2387 versus 0.2805. Both errors fell in all five pairs. Mean held-out ARI increased from 0.3435 to 0.3728, with a paired interval spanning zero. The stronger s=4 restriction substantially reduced covariance-group separation. Training BIC preferred s=6 in all five cases, with four selections among certified fits and one selecting s=10. The pilot preserves the failed high-reference-gap s=8 endpoint and all other numerical failures. End-to-end wall-clock medians were 8.15, 7.82, 6.00 and 4.96 minutes per model, including independent audit and evaluation. These times reflect continuation from the archived independent fit and exclude its original computation.

## Oracle parameter attribution under independent PCA-MLE

This diagnostic uses historical main datasets 1–5 and their unchanged independent holdouts. Arms A and E use the archived full-fit estimate and the original rank-four truth rule. B, C and F fix one aligned block at its oracle value and refit the remaining blocks. D estimates each class from its observed training members and estimates the weights by empirical frequencies. All arms classify test trajectories without labels. The direct plug-ins and an unrestricted continuation initialized at D distinguish block substitution, nuisance reoptimization and a competing-basin probe. See the [objectives and score derivation](theory/oracle-parameter-attribution.md) and the [diagnostic results](results/oracle-attribution/report.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
conda run --no-capture-output -n yellow python src/run_oracle_attribution.py verify
conda run --no-capture-output -n yellow python src/run_oracle_attribution.py run --jobs 3
conda run -n yellow python src/report_oracle_attribution.py
(cd slides && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
```

[Diagnostic settings](configs/oracle_attribution.json) record the allowed objectives, seed cohort and numerical thresholds. Accepted parameter checkpoints and independent integral, reference and objective logs are stored by dataset and arm. The original simulation, production algorithm and archived certificate are read-only inputs. Oracle truth and training labels enter only these diagnostic comparisons.

The five datasets produced all 50 diagnostic records. The original fit and rank-four Oracle averaged 0.3030 and 0.5481 test ARI. Fixing rank-four truth covariance and refitting reached 0.4767, closing about 71% of that mean gap. Its plug-in alone reached 0.4408. The fixed-effect, known-training-label and fixed-weight refits reached 0.3769, 0.4564 and 0.3235. The gains cannot be added because each refit changes another estimand or more than one fitted block. The D-initialized unlabeled fit found three certified endpoints above A's training likelihood, with mixed effects on held-out ARI. B certified 4/5. C, D and F certified 5/5, and the basin probe certified 3/5. The report retains the three uncertified diagnostic fit records and distinguishes the archived runtime from evaluation and continuation costs.

## Exploratory covariance dimension reduction

This pilot uses the archived primary data and test seeds for datasets 1–5. Review the [research literature](research-notes/discriminative-covariance/literature.md), [model derivation](theory/discriminative-covariance-mle.md), [frozen pilot settings](research-notes/discriminative-covariance/config.json), and [paired report](results/discriminative-covariance/report.md). Shared Subspace PCA and SQUAREM experiments are paused. The formal fit, historical archives, and Beamer remain unchanged. Any independent validation or incorporation into the presentation follows review of this pilot.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src"
conda run --no-capture-output -n yellow python research-notes/discriminative-covariance/run.py verify
conda run --no-capture-output -n yellow python research-notes/discriminative-covariance/run.py pilot --jobs 3
conda run -n yellow python research-notes/discriminative-covariance/score_dependence.py
conda run -n yellow python research-notes/discriminative-covariance/report.py
```

## Covariance separability and Oracle performance

Stage 1 is an Oracle-only, five-seed paired comparison. It archives four trace-matched spectra independently of the original experiments and changes only the generating covariance. The formal estimator and Beamer remain frozen. The [study entry point and reproduction commands](research-notes/covariance-separability/README.md), [derivation](theory/covariance-separability-oracle.md), and [standalone report](results/covariance-separability/report.md) document the pilot. Fitting any new scenario belongs to stage 2 after review.

## Oracle calibration of simulation difficulty

This standalone exploratory study crosses three matched-trace covariance structures with four fixed-effect separation multipliers. The 36 initial PCA Oracle evaluations use three paired seeds. A locked screening rule selects three combinations for full, rank-four and latent-effect Oracle checks on five new paired seeds. The original Hard DGP and production MLE remain frozen, as does the Beamer presentation. See the [study entry point and configuration](research-notes/difficulty-calibration/README.md), [mathematical derivation](theory/difficulty-calibration.md), and [independent report](results/difficulty-calibration/report.md). The study stops at review after Oracle confirmation.

## Easy-scenario Independent PCA-MLE pilot

Five archived F × 1.5 calibration datasets are replayed exactly. The matching analysis uses fixed independent test seeds and the unchanged production Independent PCA-MLE and endpoint certificate. Covariance recovery and classification are assessed alongside the Full and PCA Oracles. See the [pilot entry point](research-notes/easy-mle-pilot/README.md), [methods](theory/easy-mle-pilot.md), and [independent report](results/easy-mle-pilot/report.md). This pilot stops at review. The Hard DGP, formal primary run and Beamer stay frozen.

## Dense-covariance Independent PCA-MLE pilot

This five-case paired pilot uses the supplied full-precision matrices and the frozen Easy design and seeds. It uses the unchanged production estimator with rank four and compares the paired Full and spectral PCA Oracles. See the [entry point and exact input](research-notes/dense-covariance-pilot/README.md), [methods](theory/dense-covariance-pilot.md), and [standalone report](results/dense-covariance-pilot/report.md). All results and checkpoints are archived separately. The run stops at review.

## Toeplitz coefficient covariance pilot

Three paired repetitions reuse the Dense pilot's first three training and independent holdout seeds. The Easy design and fixed effects are retained with two full-rank Toeplitz generating covariances. The unconstrained rank-four production fit uses its frozen endpoint certificate and is compared with both covariance Oracles. See the [configuration and reproduction commands](research-notes/toeplitz-covariance-pilot/README.md), [derivation](theory/toeplitz-covariance-pilot.md) and [results and figures](results/toeplitz-covariance-pilot/report.md). The pilot stops at review.

## Enhanced Toeplitz and Period-3 Toeplitz pilots

The two new full-rank covariance designs use the three archived Toeplitz seed pairs and a common positive Toeplitz covariance at ρ=0.9. Each scenario compares the production rank-four estimator with both observed-data Oracles, a marginal independence reference and a covariance-group rule observing the random effects. See the [protocol and reproduction commands](research-notes/toeplitz-pattern-comparison/README.md), [derivation](theory/toeplitz-pattern-comparison.md) and [paired research report](results/toeplitz-pattern-comparison/report.md).

## Period-4 and Period-5 Toeplitz pilots

The extension uses the three archived Period-3 seed pairs and the common positive Toeplitz generating covariance at ρ=0.9. Period-4's analytic zeros are evaluated separately from sign accuracy. See the [protocol and reproduction](research-notes/periodic-toeplitz-extension/README.md), [derivation](theory/periodic-toeplitz-extension.md) and [paired report](results/periodic-toeplitz-extension/report.md).

## Period-3 formal Monte Carlo study

The 1,000 new seeds, archived compatibility run, benchmark, monitoring and verified synchronization are tracked in the [formal simulation archive](results/period3-final-1000/README.md). The archived estimator and endpoint configuration are carried forward into the remote deployment.

## Period-3 remaining experiments

The final primary cohort is frozen at 100 replications. The [extension archive](results/period3-final-extension/README.md) tracks the paired MLE sensitivity, multi-start, Bayesian VB, rank Oracle, and baseline work on the 12-vCPU server. The estimator and the official Beamer source retain their archived versions.

### Period-3 count-response recovery and review

The [count recovery archive](results/period3-final-count-recovery/README.md) contains the original count preflight diagnostics, targeted numerical tests, and follow-up validation. The [self-contained review](results/period3-final-extension/reports/COMPREHENSIVE_REVIEW.md) compiles the frozen primary study, sensitivity analyses, baselines, multi-start runs, and VB comparisons.

### Four-class Bayesian separation study

The [Poisson VB study](research-notes/grid-vb-separation/POISSON.md) uses the original Poisson likelihood and VB updates. It reports optimization diagnostics and test ARI separately for the archived design and a matched frequency-band simulation.

The [original VB comparison](research-notes/grid-vb-separation/REPO-VB.md) calls the unchanged `src/vb.py` estimator and evaluates simple averaging of fixed effects and covariance matrices on the original four-class design.

The [grid VB study](research-notes/grid-vb-separation/README.md) pairs the original 50-visit binary model with four alternative separation scenarios. It evaluates training-only spectral preprocessing, row and column shrinkage, and an independent replication on new seeds. The study keeps the archived MCEM implementation and results unchanged.
