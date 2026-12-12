# Toeplitz coefficient covariance pilot

## Covariance design

Let q = 10, ρ = 0.8 and σ² = 3.94142136/10. For c = −ρ or +ρ, define D(c)ᵢⱼ = σ² c^|i−j|. If b₁ has variance σ² and bⱼ = c bⱼ₋₁ + εⱼ for j ≥ 2, with mutually independent Gaussian innovations of variance σ²(1−c²), induction gives Cov(bᵢ,bⱼ) = D(c)ᵢⱼ. The transformation from (b₁, ε₂, …, ε₁₀) is triangular with unit diagonal. Every innovation variance is positive, so both matrices are strictly positive definite.

For S = diag(1,−1,1,−1,…), D(−ρ) = S D(ρ) S. This orthogonal similarity preserves all eigenvalues. Each diagonal is σ² and the trace is qσ². Off-diagonal terms differ only for odd |i−j|. Thus the squared Frobenius distance is 8σ⁴ times the sum of (q−h)ρ^(2h) over positive odd h < q. The rank-four target of each matrix retains its four largest eigenvalues and corresponding eigenvectors. The principal angles are the arc cosines of the singular values of U_AᵀU_B, where each U is a 10×4 orthonormal basis. The positive fourth-to-fifth eigengap uniquely defines each leading subspace. The simulation draws full-rank Gaussian random coefficients.

## Observation model and marginal signal

The alternating signs refer to the existing coefficient order (cos₁, sin₁, …, cos₅, sin₅). On the archived visit grid the latent Gaussian covariance of the random component is ZDₖZᵀ. The sign flip on coefficients generally changes its diagonal, since at a visit with row z the variance contrast is zᵀ(D_A−D_B)z. The fixed-effect trajectory is identical between classes 1 and 2 and between classes 3 and 4. Within either fixed-effect group, the marginal response probability at visit t is the one-dimensional Gaussian integral

```text
Pr(Y_it = 1 | class k) = E_G[ logistic(x_tᵀ β_k + sqrt(z_tᵀ D_k z_t) G) ],  G ~ N(0,1).
```

A variance change can change this probability through the logistic link, and the full latent covariance also changes the joint law of the trajectory. Coefficient covariance is Toeplitz in coordinate index. The visit covariance uses the Fourier design and has its own pattern. The marginal diagnostic uses two Hermite rules on the full and truncated matrices. The main Oracle comparison uses whole trajectories and cannot identify the isolated contribution of the marginal signal.

## Fitting and scoring

The observed component likelihood integrates the product of the 50 conditional Bernoulli factors over the class random coefficients. MAP classification maximizes the class-specific integrated likelihood times its mixing proportion. Both Oracles use the true fixed effects and weights and integrate over their respective covariances. The actual fit uses the archived Adaptive PX-MCEM plus joint observed-likelihood Newton optimizer and the original endpoint certificate. It estimates the four reduced loading matrices Aₖ independently by maximizing the rank-four model likelihood, with Dₖ = AₖAₖᵀ, and estimates each class fixed-effect vector and the weights. Its initialization sees the training observations and their designs. Labels enter the post-fit permutation from training data and the assessment. That permutation is held fixed for test evaluation.

The Dense archive provides the first three training and independent test seeds, the original design and the streams for class draws, standard Gaussian coefficients and conditional Bernoulli uniforms. Each scenario applies its own Cholesky factor to the Gaussian draws. Shared seeds therefore pair the underlying random numbers, while outcomes vary by scenario. All three fits enter the paired summaries.

## Recovery and numerical interpretation

The full and rank-four error denominators are the respective Frobenius norms. For contrasts, the relative error is normalized by the Frobenius norm of the true contrast for different covariance groups. Equal-truth contrasts use the absolute norm of the fitted difference. Off-diagonal correlation uses signed upper-triangular elements, and sign accuracy assigns each element its signed truth. Diagonal RMSE uses ten diagonal elements. Subdiagonal curve RMSE averages the squared deviations of the ten lag means from the full truth. The off-diagonal RMSE, sign rate, and strictly decreasing absolute-lag diagnostic exclude lag zero. The last diagnostic counts decreasing transitions between adjacent positive lags. All fit-level means average over four aligned classes. The report distinguishes the mean of individual-fit recovery statistics from statistics on the mean aligned covariance.

Full minus PCA Oracle is a paired comparison of two oracle classifiers under the same full-rank data-generating distribution. PCA Oracle minus MLE is a comparison with the specified spectral target and includes finite-sample fitting, local optimization and potential differences between the spectral and population observed-likelihood targets. It is not a decomposition into uniquely identified causes. An endpoint certificate supports local numerical conclusions under the frozen tolerances. A single archived start per sample supplies no direct estimate of initialization sensitivity. Across different covariance designs, all changes in the data law matter to the interpretation, including changes to the spectrum, eigenspaces, joint dependency and marginal response signal.
