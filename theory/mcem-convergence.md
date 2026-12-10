# Diagnosing and accelerating MCEM in the low-rank mixture

## Ascent and finite-sample error

Every calculation conditions on the same observed subject trajectories and designs. For proposal $\theta'$ and current value $\theta$ with common posterior support,

$$
\ell(\theta')-\ell(\theta)=\Delta Q+
\operatorname{KL}\{p_\theta(U,u\mid y)\Vert p_{\theta'}(U,u\mid y)\}.
$$

Positive $\Delta Q$ suffices for likelihood ascent. A negative $\Delta Q$ can coexist with a likelihood increase. A candidate optimized on noisy E-step draws can have a negative population $\Delta Q$ even when its training gain is positive. Longer **training** chains reduce this source of error. Longer validation chains resolve the sign more accurately.

Booth and Hobert assess Monte Carlo uncertainty in an approximate maximizer using independent rejection or importance samples. We use autocorrelation-adjusted batch means for paired gains. Caffo, Jank and Jones motivate a one-sided lower bound on the gain and increasing effort when the sign is unresolved. Training and validation streams are separate, and each retry has fresh validation chains. Within an iteration we assign $0.05/[j(j+1)]$ at look $j$ and use the larger MCSE from two batch lengths and a between-chain estimate. These normal-tail thresholds are operational with finite correlated draws and repeated fitting. Neath's coverage of EM and stable MCEM identifies additional regularity, sampling and increasing-effort assumptions. See the [reading record](../references/convergence-reading.md).

## Parameter expansion and reduction

Let the expanded parameters be $(\pi_k,\beta_k,A_k,\Psi_k)$, with $u_i\mid U_i=k\sim N_r(0,\Psi_k)$. With positive-definite $\Psi_k$, the complete-data log likelihood up to a constant is

$$
\ell_c^*=\sum_{ik}1\{U_i=k\}\left[
 \log\pi_k+\sum_j\log f(y_{ij}\mid x_{ij}^{\top}\beta_k+z_{ij}^{\top} A_k u_i)
 -\tfrac12\log|\Psi_k|-\tfrac12u_i^\top\Psi_k^{-1}u_i\right].
$$

Write $L_k L_k^\top=\Psi_k$ and substitute $u_i=L_k v_i$. The Gaussian density and Jacobian give the standard score law $v_i\sim N_r(0,I)$. The predictor becomes $x_{ij}^\top\beta_k+z_{ij}^\top A_k L_k v_i$. Thus $A_k^{\rm new}=A_k L_k,\Psi_k^{\rm new}=I$ preserves every integrated class probability and the covariance $A_k\Psi_k A_k^\top$. The expansion lives in score space, so the rank bound and integration dimension are unchanged.

Each E-step begins at $\Psi_k=I$ after reducing the preceding step. The existing categorical Gibbs and Student-$t$ independence MH moves therefore target the original conditional law. Let $w_{ikm}=P(U_i=k\mid u_i^{(m)},y_i,\theta)$ for scores from the joint chain and $N_k=\sum_{im}w_{ikm}$. Deterministic quadrature uses class-conditional nodes and weights that sum to the posterior responsibility of each subject. Both conventions give the same formulas with their corresponding total weight $\sum_k N_k$.

$$
\pi_k^{\rm raw}=\frac{N_k}{\sum_hN_h},\qquad
S_k=\frac{\sum_{im}w_{ikm}u_i^{(m)}u_i^{(m)\top}}{N_k},\qquad
\Psi_k^{\rm raw}=S_k.
$$

At fixed E-step weights the weighted GLM in $(\beta_k,A_k)$ is independent of the Gaussian update. The covariance objective is
$-N_k[\log|\Psi_k|+\mathrm{tr}(\Psi_k^{-1}S_k)]/2$.
Differentiating gives $N_k\Psi_k^{-1}(S_k-\Psi_k)\Psi_k^{-1}/2$, and whitening by $S_k$ gives the unique maximum at $S_k$ when it is strictly positive definite. The zero-centered score law calls for an uncentered second moment. Singular or numerically collapsed updates are explicit failures.

Validation compares the full expanded surrogate at the raw candidate with the surrogate at $(A_k,I)$ using fixed independent E-step draws. The expanded $Q$ difference includes both the log determinant and the quadratic Gaussian change. Reduction is applied to the candidate used for the observed-likelihood comparison. Evaluating the expanded surrogate after reduction while retaining the old score coordinates would give a different quantity. The KL identity holds before reduction, and likelihood equality holds across the reduction.

## Rotation, boundaries and label comparison

Observed likelihood is invariant under $A_k\mapsto A_k R$ for orthogonal $R$. The exact observed loading gradient satisfies $A_k^\top G_k=G_k^\top A_k$, since its derivative in direction $A_k\Omega$ for skew $\Omega$ is zero. The observed-score audit records numerical violation of this identity. Covariance stability is measured on $D_k$, and Procrustes alignment is applied to accepted loading coordinates for extrapolation. The direct optimizer uses a lower-triangular pivoted-QR chart. It checks the full score independently rather than relying on the chart's optimizer flag. Logs retain the smallest singular value of $A_k$ and the smallest mixture weight. Labels are aligned by estimated covariances and fixed effects only when comparing endpoints. Shape and likelihood differences across starts can reflect distinct basins or slow directions.

## Numerical references and safeguards

Importance quadrature freezes subject-specific Student-$t$ nodes within a direct-optimization stage. Differentiating its finite weighted sum yields its exact gradient, which we check by central differences. Optimizing long enough on a frozen bank can favor parameters that exploit the few largest importance weights. Independent refreshed quadrature at the candidate diagnoses this failure. A second direct reference re-anchors adaptive Gauss–Hermite nodes on every evaluation. It uses the quadrature approximation to Fisher's score and checks it against central differences of its moving likelihood. Independent random scrambles and increased Gauss–Hermite order measure the remaining numerical sensitivity. A higher audited likelihood is evidence of attainable improvement. A non-stationary reference leaves any small-gap certification inconclusive.

A stochastic MCEM or PX-MCEM proposal may use the observed-likelihood acceptance check when independent validation gives inconclusive or negative $Q$ gain. Two independent scrambles with common nodes within each before/after pair must agree beyond a numerical guard. Agreement and weight concentration are numerical criteria. The proposal still comes from Gibbs/MH. The optional stochastic SQUAREM trial extrapolates two accepted maps in Procrustes-aligned loading and logit coordinates, bounds the extrapolation, and retains the second point whenever the independently checked comparison fails. Deterministic PX-EM and SQUAREM theory motivates the experiment. Its hypotheses alone do not establish convergence for a noisy, capped run.

## Storage and comparable costs

The follow-up keeps a 0.015 relative covariance stability threshold, a 0.005-per-subject gain threshold on three successive accepted steps and the legacy scale of the observed residual. The gain check includes an upper Monte Carlo uncertainty allowance. It also considers weighted M-step gradients, rank-normalized split/folded R-hat, bulk ESS and targeted MCSE, independent integration accuracy, and gaps to credible numerical references. The check distinguishes local stability from agreement with the best audited endpoint across starts. An unresolved ascent, a failed M-step, a boundary, or a capped run remains a failure of an operational condition. Cost includes initializing proposals, training and validation chains, weighted GLM optimization, and numerical guards. Comparable precision requires comparing attained likelihood and stopping evidence together; runtime at unequal endpoints answers a different question.

