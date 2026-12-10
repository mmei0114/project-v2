# Frozen hybrid rollout

Main results are final only when all fifty records are present. Comparisons include every pair with estimates, irrespective of certification.

## Convergence across datasets

| Cohort | Finished / planned | Certified | 95% Wilson interval among finished | Archived certificates |
|---|---:|---:|---:|---:|
| All main datasets | 50/50 | 48/50 | 86.5%–98.9% | 0 |
| Used for algorithm development | 10/10 | 9/10 | 59.6%–98.2% | 0 |
| Never used for algorithm tuning | 40/40 | 39/40 | 87.1%–99.6% | 0 |
| External frozen validation | 10/10 | 10/10 | 72.2%–100.0% | 0 |
| Additional formal datasets | 30/30 | 29/30 | 83.3%–99.4% | 0 |

Failed endpoint checks among finished runs
- observed_information · 2

The archived counts use the original method’s rule. The new certificate requires fixed-point, curvature, likelihood and independent chain evidence. Datasets 1–10 were used during development. Datasets 11–20 contributed to the frozen rollout decision. Datasets 21–50 did neither.

## Paired recovery and prediction

| Outcome | Pairs | Old | Hybrid | Hybrid minus old | 95% paired interval | Improved / worsened |
|---|---:|---:|---:|---:|---|---:|
| Full-truth relative covariance error | 50 | 0.5623 | 0.5437 | -0.0185 | -0.0333, -0.0038 | 31/19 |
| PCA-target covariance error | 50 | 0.5646 | 0.5472 | -0.0174 | -0.0325, -0.0023 | 31/19 |
| Fixed-effect RMSE | 50 | 0.1120 | 0.1100 | -0.0020 | -0.0066, 0.0027 | 26/24 |
| ARI | 50 | 0.3138 | 0.3246 | 0.0108 | 0.0006, 0.0211 | 29/21 |
| Four-class accuracy | 50 | 0.6146 | 0.6393 | 0.0248 | 0.0141, 0.0354 | 33/13 |
| Fixed-effect grouping accuracy | 50 | 0.8280 | 0.8433 | 0.0153 | 0.0071, 0.0235 | 30/17 |
| Covariance grouping accuracy | 50 | 0.7607 | 0.7701 | 0.0094 | 0.0020, 0.0168 | 30/17 |
| Brier score | 50 | 0.6336 | 0.6069 | -0.0267 | -0.0465, -0.0069 | 26/24 |
| Held-out ARI | 50 | 0.2912 | 0.2991 | 0.0079 | -0.0099, 0.0258 | 25/25 |
| Held-out four-class accuracy | 50 | 0.5972 | 0.6258 | 0.0287 | 0.0112, 0.0462 | 28/18 |
| Held-out fixed-effect grouping | 50 | 0.8048 | 0.8252 | 0.0203 | 0.0063, 0.0344 | 32/14 |
| Held-out covariance grouping | 50 | 0.7678 | 0.7788 | 0.0110 | -0.0000, 0.0220 | 29/20 |
| Held-out Brier score | 50 | 0.6239 | 0.5827 | -0.0412 | -0.0717, -0.0108 | 29/21 |
| Held-out log score per subject | 50 | -28.8683 | -28.8819 | -0.0136 | -0.0414, 0.0142 | 22/28 |
| Training log likelihood, nats | 50 | -11240.8893 | -11198.1403 | 42.7490 | 36.6784, 48.8196 | 50/0 |

Old and new parameters use the same evaluation rule, data and held-out subjects on each replicate. Labels are aligned on training subjects and then fixed for the corresponding held-out assessment. Training log likelihood uses total nats. Held-out log score uses nats per subject. The paired intervals describe between-dataset variation and intervals are unadjusted for simultaneous comparisons. The archived selected start matches the hybrid start on 50/50 recorded pairs.

### Differences outside the tuning group

| Outcome | Pairs | Hybrid minus old | 95% paired interval |
|---|---:|---:|---|
| Full-truth relative covariance error | 40 | -0.0234 | -0.0392, -0.0077 |
| PCA-target covariance error | 40 | -0.0222 | -0.0384, -0.0060 |
| Fixed-effect RMSE | 40 | -0.0027 | -0.0080, 0.0027 |
| ARI | 40 | 0.0109 | -0.0015, 0.0233 |
| Four-class accuracy | 40 | 0.0255 | 0.0129, 0.0381 |
| Fixed-effect grouping accuracy | 40 | 0.0168 | 0.0072, 0.0265 |
| Covariance grouping accuracy | 40 | 0.0082 | 0.0002, 0.0162 |
| Brier score | 40 | -0.0253 | -0.0481, -0.0025 |
| Held-out ARI | 40 | 0.0088 | -0.0103, 0.0279 |
| Held-out four-class accuracy | 40 | 0.0317 | 0.0120, 0.0513 |
| Held-out fixed-effect grouping | 40 | 0.0233 | 0.0075, 0.0392 |
| Held-out covariance grouping | 40 | 0.0117 | -0.0012, 0.0246 |
| Held-out Brier score | 40 | -0.0447 | -0.0803, -0.0090 |
| Held-out log score per subject | 40 | -0.0084 | -0.0403, 0.0235 |
| Training log likelihood, nats | 40 | 43.8864 | 36.7974, 50.9754 |

## Cost of reaching independently supported accuracy

| Clock | Number | Min s | Median s | 90th percentile s | Max s |
|---|---:|---:|---:|---:|---:|
| Original selected fit | 50 | 14.5 | 27.3 | 38.6 | 70.2 |
| Original two-start search | 50 | 48.1 | 71.8 | 119.7 | 222.4 |
| Adaptive PX phase | 50 | 167.7 | 246.0 | 362.3 | 450.8 |
| Joint Newton phase | 50 | 324.6 | 557.2 | 1007.2 | 1272.1 |
| Hybrid fit, certified endpoints | 48 | 598.8 | 779.2 | 1254.8 | 1500.2 |
| Fixed-endpoint audit | 48 | 309.7 | 626.6 | 701.4 | 761.7 |
| Hybrid fit plus audit, certified endpoints | 48 | 1119.4 | 1425.9 | 1820.8 | 2098.9 |
| Hybrid fit, all estimated endpoints | 50 | 598.8 | 793.0 | 1264.1 | 1516.1 |
| Hybrid fit plus audit, all finished endpoints | 50 | 1119.4 | 1425.9 | 1886.8 | 2288.1 |

The hybrid run uses a soft optimization clock cap. Endpoint timing includes fixed-map checks, local numerical polishing and chain diagnostics. Wall-clock times depend on worker contention. Archived timings were collected in the original study.

50 finished hybrid endpoints passed the common likelihood and observed-score target. The threshold for that comparison is the local reference’s conservative upper estimate minus the original gap allowance.

Archived endpoint accuracy screening
- below common target at Hermite screen · 50

A clearly sub-target archived likelihood does not provide a time to the common accuracy target. Closest archived estimates receive the same independent endpoint precision checks. Archived run times describe their actual endpoints. The six-case matched continuation supplies local equal-accuracy times below. Its start is a previous fitted checkpoint.

| Dataset | Adaptive PX-MCEM (s) | Guarded PX + SQUAREM (s) | Joint Newton refinement (s) |
|---:|---:|---:|---:|
| 1 | — | — | 265.9 |
| 4 | 613.1 | 606.1 | 173.9 |
| 5 | 213.9 | 212.9 | 82.9 |
| 6 | 427.1 | 424.2 | 114.0 |
| 7 | — | — | 355.2 |
| 9 | 141.1 | 140.2 | 39.4 |

Missing times correspond to no independently verified crossing within the original continuation budget. These times exclude retrospective confirmation of the first adequate iterate.

## Sensitivity inventory

| Scenario | Finished / planned | Certified | Relative covariance error difference | Held-out log score difference |
|---|---:|---:|---:|---:|
| n100 | 3/3 | 2 | 0.1582 | -0.1888 |
| n1000 | 3/3 | 3 | -0.0957 | -0.0223 |
| T20 | 3/3 | 2 | 0.7865 | -0.0877 |
| q6 | 3/3 | 3 | -0.0994 | 0.0509 |
| q20 | 3/3 | 3 | 0.0942 | -0.0913 |
| r2 | 3/3 | 3 | 0.0100 | -0.0217 |
| tail | 3/3 | 2 | 0.0764 | 0.0080 |
| weakcov | 3/3 | 3 | 0.0472 | -0.0180 |
| irregular | 3/3 | 2 | 0.0584 | -0.1315 |
