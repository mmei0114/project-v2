# Guarded PX-MCEM + SQUAREM

## Model and complete-data criterion

For subject $i$, let $L_{ik}(u;\beta_k,A_k)$ be the conditional observation likelihood under linear predictor $X_i\beta_k+Z_iA_ku$. The prior score law in the base model is $N_r(0,I)$, and the subject marginal is
$$
m_i(\theta)=\sum_{k=1}^K \pi_k\int L_{ik}(u;\beta_k,A_k)\phi_r(u;0,I)\,du .
$$
The fit maximizes $\ell(\theta)=\sum_i\log m_i(\theta)$ with the same design, observation families, class count and rank as the original model. Class labels and scores remain the missing data.

Expand the complete model to $u_i\mid z_i=k\sim N_r(0,\Psi_k)$, with $\Psi_k\succ0$. Its complete-data log density is
$$
\ell_c^\star(\theta,\Psi)=
\sum_{ik}1\{z_i=k\}
\left\{\log\pi_k+\log L_{ik}(u_i;\beta_k,A_k)
-\tfrac12\log|\Psi_k|-\tfrac12u_i^\top\Psi_k^{-1}u_i-\tfrac r2\log(2\pi)\right\}.
$$
For $\Psi_k=L_kL_k^\top$ and $u=L_kv$, the Gaussian density times the Jacobian becomes $\phi_r(v;0,I)$. Since $A_ku=A_kL_kv$, integrating gives exactly the base likelihood at $R(\theta,\Psi)=(\pi,\beta,(A_kL_k)_k)$. This is a change in missing-data coordinates, with the same model on observed data, the same covariance rank bound and the same dimension of integration.

## E-step, M-step and reduction

After every accepted sweep the algorithm stores a reduced parameter. Thus the next E-step starts at $\Psi_k=I$ and uses the existing Gibbs class update and posterior-informed independent Student-$t$ Metropolis corrections. Four chains start independently from the cached joint proposal and discard burn-in. The class expectation at each sampled score is computed by Rao–Blackwellization,
$$
w_{ikm}=E[1\{z_i=k\}\mid u_i^{(m)},y_i,\theta].
$$
Training and validation use disjoint random streams. The weights are held fixed in the M-step. Set $N_k=\sum_{im}w_{ikm}$ and $S_k=N_k^{-1}\sum_{im}w_{ikm}u_i^{(m)}u_i^{(m)\top}$. Then
$$
\widehat\pi_k=\frac{N_k}{\sum_h N_h},\qquad
(\widehat\beta_k,\widehat A_k)\in\arg\max_{\beta,A}
\sum_{im}w_{ikm}\log L_{ik}(u_i^{(m)};\beta,A),\qquad
\widehat\Psi_k=S_k .
$$
A weighted GLM solves the middle block. The score mean is fixed at zero, so $S_k$ is an uncentered second moment. The Gaussian covariance derivative is
$$
\frac{\partial}{\partial\Psi_k}
\left[-\frac{N_k}{2}\{\log|\Psi_k|+\operatorname{tr}(\Psi_k^{-1}S_k)\}\right]
=\frac{N_k}{2}\Psi_k^{-1}(S_k-\Psi_k)\Psi_k^{-1}.
$$
Whitening by positive-definite $S_k$ reduces the optimization to $\log x+1/x$ for each eigenvalue, minimized uniquely at one. A singular or numerically collapsed update terminates the attempt instead of adding covariance regularization. The ordinary-MCEM arm fixes $\Psi_k=I$. The expanded arm evaluates the raw expanded surrogate, including the log determinant and Gaussian quadratic term, on independent validation draws. It then stores $\widehat A_k L_k$ and starts the next sweep with $\Psi_k=I$.

For exact expectations at the same current state, the EM identity gives
$$
\ell(R(\theta^\star,\Psi^\star))-\ell(\theta_0)
=\Delta Q^\star+
 \operatorname{KL}\!\left(p_{\theta_0,I}(z,u\mid y)\,\Vert\,p_{\theta^\star,\Psi^\star}(z,u\mid y)\right).
$$
The reduction preserves $\ell$, while the right-hand side uses the original E-step coordinates. A positive $Q^\star$ difference suffices for observed ascent. A negative one can coexist with observed ascent. In MCEM independent validation matters because training may favor a noisy proposal.

## Procrustes alignment and squared extrapolation

For any orthogonal $R$, $ARR^\top A^\top=AA^\top$. Applying SQUAREM to arbitrary representatives can therefore mistake a pure basis rotation for a covariance update. For each class, align a proposed loading $B$ to anchor $A$ by minimizing
$$
\|BR-A\|_F^2=\|B\|_F^2+\|A\|_F^2-2\operatorname{tr}(R^\top B^\top A).
$$
If $B^\top A=U\Sigma V^\top$, the maximum trace is $\operatorname{tr}\Sigma$ and is attained at $R=UV^\top$. Orthogonal reflections are allowed because the score law is spherical. Class positions are maintained throughout optimization. The only label matching in recovery comparisons occurs afterwards, for scoring.

Take two successive accepted base maps $x_0\mapsto x_1\mapsto x_2$ with loadings of the latter two expressed in the chart anchored at $x_0$. Use the $K-1$ log odds $\log(\pi_k/\pi_K)$, fixed effects and aligned loading entries. Let
$$
r=x_1-x_0,\qquad v=x_2-2x_1+x_0,\qquad
s=\min\{4,\max\{1,\|r\|_2/\max(\|v\|_2,10^{-12})\}\}.
$$
For a locally linear map with Jacobian $J$, these differences approximate $(J-I)e$ and $(J-I)^2e$ for error $e$. The extrapolation $x_s=x_0+2sr+s^2v$ has local error $(I+s(J-I))^2e$. At $s=1$, it returns $x_2$ exactly in the anchored coordinates. Decode the mixture odds by softmax and test the loading rank and minimum class weight before any numerical likelihood claim. These are stochastic, chart-local secants. Deterministic SQUAREM convergence theorems do not transfer merely by substituting noisy MCEM maps.

## Likelihood safeguard and fallback

For an ordinary or expanded MCEM proposal, estimate the paired complete-data gain on four fresh validation chains. Let $\Delta_{cm}$ sum the complete-data differences over subjects at sweep $m$ of validation chain $c$, and let $\bar\Delta_c$ denote its chain mean. For batch length $b$, form $B=\lfloor M/b\rfloor$ nonoverlapping batch means within each chain, with sample variances $s^2_{c,b}$. The three MCSE estimates are
$$
\frac{\operatorname{sd}_c(\bar\Delta_c)}{\sqrt C},
\qquad
\frac1C\sqrt{\frac{\sum_c s^2_{c,b}}{B}},
\quad b\in\{\max(2,\lfloor\sqrt M/2\rfloor),\max(3,\lfloor\sqrt M\rfloor)\}.
$$
Use their maximum. At retry $j$, a one-sided normal boundary with tail $0.05/[j(j+1)]$ screens for supported $Q^\star$ ascent. An uncertain check prompts an independent observed-data rescue where enabled. An unsuccessful check doubles both training and validation draws within the fixed cap, with extra burn-in if the gain-chain R-hat indicates poor mixing. Repeated small observed rescues also increase draws even when the covariance displacement remains above the stability threshold. This prevents a small-sample noise floor from keeping the sampler at 16 draws per chain indefinitely.

For observed comparisons, re-anchor Gauss–Hermite integration at both endpoints. Orders 5 and 7 are the initial contrast, with order 9 available for an unresolved contrast or sign. With gains $h_1,h_2$ from the last two orders, require $|h_2-h_1|\le0.15$ and $\min(h_1,h_2)>2|h_2-h_1|+0.015$, in nats. Independently, use two scrambled Sobol importance estimates per order with common proposal nodes within each old/new pair. For normalized importance weights $\widetilde w_j$, the numerical ESS is $1/\sum_j \widetilde w_j^2$. Require $\min(q_1,q_2)>2|q_1-q_2|+0.015$, minimum importance ESS over subjects and classes at both ends of eight, and $|q_i-h_2|\le\max(0.15,0.15|h_2|)$ for each scramble. A failed check rejects the rescue or extrapolation. These are numerical error controls estimated by cross-rule agreement. They provide neither a deterministic integration bound nor an exact level-0.05 sequential test.

SQUAREM compares the feasible extrapolation with the *second accepted map* $x_2$. If the candidate fails, shrink $s-1$ by half and retry while $s>1.10$. If every trial fails, return $x_2$, the last accepted base state, with its likelihood unchanged. If a base proposal is unresolvable at the maximum training draw count, return the current accepted state with an unresolved-ascent stop. An iteration limit or a failed M-step is also recorded as a separate stop. On the ablation without the observed safeguard, the base step has only the $Q^\star$ gate, and a feasible SQUAREM extrapolation can advance without the observed check. Shadow numerical checks still document these decisions and cannot certify a numerically inconsistent accepted path.

## Certification and matched interpretation

Let $e_{ik}(u)=X_i\beta_k+Z_iA_ku$, let $g_{ik}(u)=\partial\log L_{ik}/\partial e_{ik}$, and let $\tau_{ik}=\Pr(z_i=k\mid y_i,\theta)$. In the Bernoulli experiment $g_{ik}=y_i-\operatorname{logit}^{-1}(e_{ik})$ at each observed visit. Fisher's identity gives the observed score blocks
$$
\begin{aligned}
G_{\lambda,k}&=\sum_i(\tau_{ik}-\pi_k),\\
G_{\beta,k}&=\sum_i\tau_{ik}X_i^\top E[g_{ik}(u)\mid y_i,z_i=k],\\
G_{A,k}&=\sum_i\tau_{ik}E[Z_i^\top g_{ik}(u)u^\top\mid y_i,z_i=k].
\end{aligned}
$$
Here $\lambda$ is the softmax logit vector, with the last logit the reference when optimizing. The code reports
$$
R_{\mathrm{score}}=\max\!\left\{
\frac{\max_k|G_{\lambda,k}|}{n},\
\frac{\max_k\|G_{\beta,k}\|_2}{\sum_i T_i},\
\frac{\max_k\|G_{A,k}\|_F}{\sum_i T_i}
\right\}.
$$
Rotating $A_k$ also rotates $G_{A,k}$ on the right, leaving its norm invariant. The exact score satisfies $\operatorname{skew}(A_k^\top G_{A,k})=0$. The separately logged horizontal component $G_{A,k}-A_k\Omega_k$ removes residual rotational error in the numerical gradient, where $\Omega_k$ is skew-symmetric and solves
$$
(A_k^\top A_k)\Omega_k+\Omega_k(A_k^\top A_k)=A_k^\top G_{A,k}-G_{A,k}^\top A_k.
$$
For the M-step, the weighted conditional score is divided by empirical component mass times average observed visits, and the maximum absolute coordinate is checked across GLM blocks. For covariance stability, the logged displacement is $\max_k\|D_k^{a+1}-D_k^a\|_F/\max(\|D_k^a\|_F,10^{-10})$. A raw loading difference can reflect a basis change that leaves this quantity exactly zero. Minimum weight, loading singular value and auxiliary covariance eigenvalues are logged separately as indications of proximity to degeneracy.

The validation uses the unchanged 0.015 covariance displacement over three accepted updates, normalized score threshold 0.005, the 0.005-per-subject gain bound with a Monte Carlo error allowance, weighted M-step residual at most $2\times10^{-6}$, and full-data gain MCSE at most 0.0005 per subject. The full-data gain and independent terminal chain diagnostics each require monitored rank-normalized split/folded $\widehat R\le1.01$ and bulk ESS at least 400. The terminal chain checks cover class probability and weighted energy, and selected subject scores and class probabilities. Their MCSEs retain the units of each statistic. End-of-fit integration separately checks higher-order re-anchored Hermite values and independent importance scrambles. The local numerical comparator polishes the returned fit using an independently computed observed objective. Its parameters never enter the stochastic fit. A credible, numerically stationary comparator and a conservative likelihood gap of at most two nats at $n=400$ support a local certificate. The optimizer and this check only explore the returned fit's basin.

Absolute likelihood, paired stochastic score precision, covariance motion and runtime answer different questions. For the matched comparisons, the nested contrast ordinary MCEM versus PX-MCEM keeps the observed safeguard on. The PX-MCEM versus guarded PX + SQUAREM contrast changes extrapolation. Guarded versus unguarded PX + SQUAREM removes the observed rescue and extrapolation checks. Counterfactual logs identify which check acted. Interactions can depend on the inclusion order. The experiment does not assume that the three differences add to a universal component effect or that a higher observed likelihood improves truth recovery.

The earlier derivation, directional missing-information checks and literature access record remain in [mcem-convergence.md](mcem-convergence.md) and [convergence-reading.md](../references/convergence-reading.md).

