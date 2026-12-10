# Joint observed-likelihood refinement after adaptive PX-MCEM

The optimizer uses the same four-class longitudinal mixture and the same rank-four covariance representation \(D_k=A_kA_k^\top\). A standalone fit starts with adaptive PX-MCEM, including the posterior-informed Gibbs/MH transitions, joint class-score MH refresh, independent validation chains and PX reduction. For the continuation experiment, the six archived Guarded PX-MCEM + SQUAREM endpoints provide a common, already optimized starting state. This design pairs local continuation costs and keeps differences in start or early basin selection outside that contrast. A separate run from the original initialization checks the full algorithm path for dataset 7.

## Complete-data derivatives

Write \(\lambda\in\mathbb R^{K-1}\) for baseline-category logits with \(\lambda_K=0\), and \(z_i\) for the missing class. For \(z_i=k\), the complete joint log density is
$$
\ell_{c,i}=\log\pi_k(\lambda)+\log\phi_r(u_i;0,I)
+\sum_{t\in\mathcal O_i}\{y_{it}\eta_{itk}-\log(1+\exp\eta_{itk})\},
\qquad
\eta_{itk}=x_{it}^{\top}\beta_k+z_{it}^{\top}A_ku_i .
$$
Here \(z_{it}\) is the random-effects design row written as a column, and \(\mathcal O_i\) is the set of observed visits. The auxiliary covariance is reduced before this calculation, so \(\phi_r(u_i;0,I)\) is constant in the optimization coordinates. Let \(\mu=\operatorname{logit}^{-1}(\eta)\), \(e=y-\mu\), \(V=\operatorname{diag}(\mu(1-\mu))\), and \(B_i(u)\) have rows \((z_{it}\otimes u)^\top\) for row-major vectorization of \(A\). Use the local chart's free columns of \(B_i(u)\).

The logit score is \(1\{k=\cdot\}_{1:K-1}-\pi_{1:K-1}\). The class-\(k\) response score is \((X_i^\top e,B_i(u)^\top e)\). Other classes' response scores are zero. The negative complete-data Hessian consists of the logit block \(\operatorname{diag}(\pi_-)-\pi_-\pi_-^\top\) and the nonzero response block
$$
\begin{pmatrix}
X_i^\top V X_i & X_i^\top V B_i(u)\\
B_i(u)^\top V X_i & B_i(u)^\top V B_i(u)
\end{pmatrix}.
$$
The complete-data logit-response Hessian block is zero. Missing class information can produce nonzero observed logit-response and cross-class blocks.

## Fisher and Louis identities

For \(h=(z_i,u_i)\), differentiate \(m_i(\theta)=\int f_\theta(y_i,h)\,dh\) under the sum/integral. With \(s_i=\nabla\ell_{c,i}\), \(H_i=-\nabla^2\ell_{c,i}\), and conditional expectation taken under \(\theta\), this gives \(g_i=\nabla\log m_i=E[s_i\mid y_i]\). Differentiating the normalized conditional density gives \(\nabla\log f_\theta(h\mid y_i)=s_i-g_i\). Therefore
$$
\nabla^2\ell_i= -E[H_i\mid y_i] + E[s_is_i^\top\mid y_i]-g_i g_i^\top,\qquad
I_{\rm obs}=\sum_i\{E[H_i\mid y_i]-\operatorname{Cov}(s_i\mid y_i)\}.
$$
For the fixed-effect/loading block the expression is
$$
I_{\beta A}=\sum_i E[H_{i,\beta A}\mid y_i]-
\sum_i\big\{E[s_{i,\beta}s_{i,A}^{\top}\mid y_i]-g_{i,\beta}g_{i,A}^{\top}\big\}.
$$
Covariances are centered subject by subject. When evaluating second moments the implementation uses the class indicator instead of the centered logit score, since its constant offset has no effect on covariance. It then subtracts the offset from the gradient. Hermite nodes represent \(u_i\mid y_i,z_i=k\), and weights include the posterior class probability. A weighted node-level outer product is used for complete-score second moments. Averaging a score over classes before taking its outer product would discard the conditional variation due to the missing class.

The diagnostics record the spectrum of the full scaled observed information, the \(\beta,A\) cross-block norms, and the loading spectrum with \(\beta\) fixed versus profiled. For positive-definite \(I_{\beta\beta}\) the latter block is \(I_{AA}-I_{A\beta}I_{\beta\beta}^{-1}I_{\beta A}\). The implementation uses a symmetric pseudoinverse for this algebraic diagnostic when the block is ill conditioned. Away from a maximum, negative curvature and indefiniteness are admissible. A four-direction central difference verifies the score, information and mixed block with exactly the same frozen quadrature nodes. A second, higher-order audit distinguishes the derivative implementation from integration error.

## Damped joint Newton

For each class, pivoted QR identifies \(r\) independent rows of the current loading matrix. Rotate the loading so the selected submatrix is lower triangular with positive diagonal at the anchor and remove \(r(r-1)/2\) coordinates. The free coordinates retain \(r q-r(r-1)/2=34\) loading parameters per class. The optimizer constructs a new chart at each accepted state. Feasibility checks bound class weights and keep loading rank. Covariance movement is measured in \(D_k\). A change of chart has the same exact observed law, and finite tensor quadrature may respond slightly to a change of orientation.

Use \(S=\operatorname{diag}(\sqrt{\operatorname{diag}(I_{\rm complete})})\), with a numerical floor for its entries. Decompose \(S^{-1}I_{\rm obs}S^{-1}=U\Lambda U^\top\). Let \(d= S^{-1} U\max(\Lambda,\lambda_{\rm floor})^{-1}U^\top S^{-1}g\), where the maximum is elementwise on eigenvalues. The floor keeps \(g^\top d>0\) for a nonzero score and bounds inversion of weak or negative curvature. Cap the joint step length in the chart and try \(d, d/2,\ldots\). Logits keep the weights normalized. An independent, re-anchored GH7 evaluation screens the Armijo condition, and the original multi-order GH and two-scramble paired Sobol likelihood checks must accept the move. If the trials fail, keep the last accepted state and return to the PX validation phase. Record the Newton stop and the later stochastic stop separately. Spectral conditioning affects the proposal direction only. The fitted likelihood and assessment thresholds are unchanged.

The initial transition fires when three numerically supported PX moves have small observed gains and the invariant score is below its original tolerance, or when the bounded initial phase returns. In continuation runs archived endpoint selection supplies this trigger. The joint stage ends when a small covariance move enters the numerical target neighborhood, when no step can be verified, or when its budget ends. The numerical comparator sets the common diagnostic target. Its parameter vectors are used only for assessment.

After joint refinement, adaptive PX-MCEM attempts the original three consecutive accepted-update checks. It retains the original chain, Q-gain, M-step, score, covariance and independent reference requirements. A rejected or exhausted stochastic validation cannot become a certificate. Report attainment of the common likelihood-and-score target separately, using independent higher-order GH plus RQMC and the worst estimate for likelihood and score. This target comparison can still show a benefit when full certification remains unresolved. Runtime to the saved iterate includes all fit work up to it. Endpoint and trajectory verification time is separately recoverable.

This method is a Gibbs/MH PX-MCEM warm phase with quadrature-based damped observed-likelihood Newton and a PX verification phase. The Newton score and information are deterministic quadrature approximations. A Monte Carlo Newton–Raphson method would estimate these conditional moments with simulated draws. The use of the observed objective is motivated by ECME, whose constrained maximization and deterministic monotonicity assumptions differ from the guarded joint step here.

Sources and level of access are recorded in [the reading notes](../references/joint-refinement-reading.md).
