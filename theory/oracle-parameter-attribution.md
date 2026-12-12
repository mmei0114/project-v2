# Oracle parameter attribution in the independent PCA mixture GLMM

## Likelihood and the five diagnostic interventions

For subject \(i\), the full-rank data-generating covariance remains as in the primary study. The fitted Bernoulli mixture uses \(a_k\in\mathbb R^{10\times4}\), \(D_k=a_ka_k^\mathsf T\), \(u\sim N_4(0,I)\) and \(\eta_{itk}(u)=x_{it}^\mathsf T\beta_k+z_{it}^\mathsf T a_ku\). The class-specific mass and observed likelihood are

\[
 L_{ik}=\int\phi_4(u)\exp\!\left[\sum_t\{y_{it}\eta_{itk}(u)-\log(1+e^{\eta_{itk}(u)})\}\right]du,
 \qquad \ell=\sum_i\log\sum_k\pi_k L_{ik}.
\]

Let \(D^*_{k,4}\) retain the four largest eigenpairs of the original \(D_k^*\). All targets below keep the same independent rank-four covariance family, designs, group structure and sample sizes.

| Arm | Training information and objective | Free coordinates |
|---|---|---:|
| A | Archived formal unconstrained mixture MLE | 187 |
| B | Fix \(\beta=\beta^*\), maximize \(\ell\) over \(D,\pi\) | 139 |
| C | Fix \(D=D^*_{4}\), maximize \(\ell\) over \(\beta,\pi\) | 51 |
| D | Observe labels, maximize joint label/outcome likelihood | 46 per class plus 3 weights |
| E | PCA Oracle at \((\beta^*,D^*_{4},\pi^*)\) | 0 |
| F | Fix \(\pi=\pi^*\), maximize \(\ell\) over \(\beta,D\) | 184 |

For D the objective factors as \(\sum_k n_k\log\pi_k+\sum_k\sum_{i:U_i=k}\log L_{ik}\). Thus \(\widehat\pi_k=n_k/n\), and a separate integrated GLMM is optimized in each class while integrating the four-dimensional score. D's reported training and test predictions use ordinary mixture responsibilities and no subject labels at prediction time. Its train ARI measures this classification rule on subjects used for fitting. The supervised optimization criterion is reported separately from its common marginal training likelihood. After D, an extra **basin probe** removes the labels and resumes the original unrestricted training objective from D's endpoint. It distinguishes a demonstrably better competing mixture fit from a change induced solely by supervised fitting. A single alternate start cannot establish a global maximum or rule out local optima.

## Label identities and plug-in comparisons

Using training truth labels solely for diagnosis, maximize the contingency-table assignment between true and archived hard classes by the Hungarian algorithm. Reorder A by this permutation before substituting any truth block. The component identities of that intervention are preserved for all subgroup and recovery measures, and the same identities carry over to the test set. A post-fit training-only remapping is stored as a sensitivity check for grouped scores. ARI is permutation invariant. Neither remapping uses test labels to fit or choose any model. Arm D uses observed training labels directly and E already has the truth ordering.

For each of \(\beta,D,\pi\), evaluate the aligned archived fit with that block replaced by its oracle value and all remaining parameters frozen. B, C and F start from the corresponding plug-in parameters, then update only the free blocks. Compare (i) plug-in minus A, which measures changing a block in its existing fitted context, and (ii) refit minus plug-in, which measures how reoptimization of the nuisance blocks changes the result. The combined effect can differ in sign from either component. Responsibilities depend nonlinearly on all blocks and ARI has a nonlinear hard-assignment threshold, so block-specific differences do not add to the A–E gap. Spectral truncation is also relevant. Under the full-rank DGP, fixed true \(\beta\), fixed true \(\pi\) or fixed PCA target need not maximize the population rank-four likelihood. E is a useful reference classifier with the same nominal integration rank. It is not a bound on realized ARI, and even the full-DGP Bayes classifier for zero-one loss does not maximize sample ARI.

## Restricted Fisher–Louis optimization and certification

Use log odds \(\log(\pi_k/\pi_K)\), unconstrained fixed effects, and the existing pivoted triangular loading gauge, which locally removes class-wise right rotations when each loading has full column rank. With complete class/score score \(S_i\) and negative Hessian \(I_{c,i}\), the observed quantities are \(g=\sum_i E[S_i\mid y_i]\) and \(I=\sum_i[E(I_{c,i}\mid y_i)-\operatorname{Cov}(S_i\mid y_i)]\). For one known class the same calculation has posterior class probability one, and missing information arises only from the random score. For an affine chart selector \(J\) of the free coordinates the restricted gradient is \(J^\mathsf T g\), and the restricted information is \(J^\mathsf T I J\). There is no parameter-map curvature term for this selector. Nonzero scores in fixed directions do not violate stationarity. The fixed covariance may rotate in the numerical gauge while remaining the same matrix. Finite differences on frozen-node GH3 verify the restricted score and information on dataset 1, including the single-class calculation, and each fitted constraint is compared to truth at the returned parameters.

Use the existing Fisher–Louis damped Newton scheme on the allowed coordinates. The eigenvalue floor and radius only control proposals. Each accepted step passes the existing Hermite/RQMC paired ascent check. For each fitted objective, compute GH7 and GH9 restricted scores and observed information, a conservative lower eigenvalue estimate, the predicted undamped local gain and its covariance change. Require independent absolute likelihood agreement plus a gap check against an independently polished restricted L-BFGS reference. For D, all four class-specific checks must pass and empirical weights must be interior. Exact fixed blocks and rank are separately checked. The archive A retains its original certificate. E and the plug-ins require only evaluation, so an optimization certificate is inapplicable. This diagnostic uses direct likelihood refinement, while the formal MCEM pipeline and its original certificate are preserved.

All prediction metrics use GH9, the archived subject seeds, and the same holdout size of 120. Train and held-out log likelihoods refer to the same marginal outcome objective across arms. Recovery reports both the relative error to full-rank truth and to the PCA target, with the original Frobenius normalization and projector distance. Descriptive paired intervals use the five independent datasets as units and are unadjusted. Closure of the mean A–E test ARI gap, when reported, divides the mean intervention difference by the mean A–E gap in the same complete pairs. A very small denominator or negative closure is not interpreted as a stable percentage of causal attribution.
