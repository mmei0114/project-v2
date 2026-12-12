# Shared covariance subspace under maximum likelihood

## Relation to earlier models

Franks and Hoff (2019, §§2–5) pool information about covariance directions across observed groups. Their spiked Gaussian covariance specification includes an isotropic component, learns a subspace by empirical Bayes and uses posterior inference for group covariance features. Their bias and efficiency results concern that Gaussian setting. The present GLMM has unobserved labels and a multivariate Bernoulli likelihood after integrating random effects. It uses only the covariance parameter-space restriction, so the statistical effect of pooling is evaluated empirically. [Franks and Hoff (2019)](https://jmlr.org/papers/volume20/18-484/18-484.pdf)

Baek, McLachlan and Flack (2010, §§2–3) give an EM maximum-likelihood procedure for Gaussian mixtures with common loadings. Their component means lie in a common loading space and their Gaussian covariance includes common diagonal measurement noise. Here each fixed-effect vector is unrestricted, the random-effect covariance has no diagonal addition and the latent score remains four-dimensional even when the common space is larger. The Gaussian EM updates from that paper do not apply to the Bernoulli GLMM. [Baek, McLachlan and Flack (2010)](https://people.smp.uq.edu.au/GeoffMcLachlan/bmf_pami09.pdf)

## Model and likelihood

Let \(c_{ik}=1\{U_i=k\}\), \(a_k=VB_k\), and \(\eta_{itk}(u)=x_{it}^{\mathsf T}\beta_k+z_{it}^{\mathsf T}a_k u\). The reduced latent score has \(u_i\mid U_i=k\sim N_r(0,I)\), with \(r=4\). Given \((u_i,U_i)\), visits are independent Bernoulli with success probability \(\sigma(\eta_{itk})\). With \(b(\eta)=\log(1+e^\eta)\), masking included by summing over observed visits, the joint density and log likelihood are

\[
 p(y_i,u_i,c_i)=\prod_k\{\pi_k\phi_r(u_i)\exp h_{ik}(u_i)\}^{c_{ik}},\qquad
 h_{ik}(u)=\sum_t[y_{it}\eta_{itk}(u)-b(\eta_{itk}(u))].
\]
\[
 \ell_c=\sum_{ik}c_{ik}[\log\pi_k-\tfrac r2\log(2\pi)-\tfrac12 u_i^{\mathsf T}u_i+h_{ik}(u_i)],\qquad
 \ell=\sum_i \log\sum_k\pi_k L_{ik},\quad L_{ik}=\int\phi_r(u)e^{h_{ik}(u)}\,du.
\]

The data-generating covariance remains the original strictly positive-definite \(10\times10\) matrix per class, with the original four crossed fixed-effect/covariance groups. The estimator uses \(D_k=a_ka_k^{\mathsf T}\) with the original rank restriction and independent subjects. No latent-class labels, oracle results, truth, or test data enter optimization or dimension selection.

## E-step, Q function and constrained M-step

At \(\theta_0\), let \(w_{ik}(u)=\pi_{0k}\phi_r(u)e^{h_{0,ik}(u)}/\sum_j\pi_{0j}L_{0,ij}\). This is a joint class/score posterior density. Its integral is \(\tau_{ik}\), the class responsibility. With these weights fixed,

\[
 Q(\theta\mid\theta_0) = \sum_k (\sum_i\tau_{ik})\log\pi_k+\sum_{ik}\int w_{ik}(u)h_{ik}(u;\theta)\,du+\mathrm{const}.
\]

The mixing update is \(\pi_k=\sum_i\tau_{ik}/n\). For fixed \(V\), optimizing \((\beta_k,B_k)\) uses independent weighted logistic objectives with design \((x_{it},u\otimes V^{\mathsf T}z_{it})\). The block objective is concave in unconstrained coefficients, with its usual rank/separation qualifications. For fixed coefficients let \(G_k=\partial Q/\partial a_k\). The derivative in \(B_k\) is \(V^{\mathsf T}G_k\) and the ordinary derivative in \(V\) is \(\sum_k G_kB_k^{\mathsf T}\). For orthonormal V a Stiefel gradient is obtained by subtracting \(V\operatorname{sym}(V^{\mathsf T}\sum_kG_kB_k^{\mathsf T})\). When the (B_k\) blocks are also optimized, a plane update uses the normal projection \((I-VV^{\mathsf T})\sum_kG_kB_k^{\mathsf T}\), with the within-plane change assigned to the coefficients. Optimizing the plane has no closed-form pooled-PCA solution for this likelihood. An exact E-step and an ascent step for this constrained Q would yield a generalized EM update. The pilot uses direct observed likelihood Newton and does not execute a PX update.

A compatible optional PX construction would use \(N_r(0,\Psi_k)\) and append the Q terms \(-\tfrac12\sum_k [N_k\log|\Psi_k|+\operatorname{tr}(\Psi_k^{-1}S_k)]\), with \(N_k=\sum_i\tau_{ik}\), \(S_k=\sum_i\int w_{ik}(u)uu^\mathsf Tdu\). Start from \(\Psi_k=I\). The unrestricted positive-definite CM solution is \(S_k/N_k\) when nonsingular. The logistic part still imposes \(a_k=VB_k\) in both blocks. Reduction replaces \(B_k\) by \(B_k\Psi_k^{1/2}\) and \(\Psi_k\) by \(I\); it preserves the law of \(VB_ku_i\), the common space and the rank. Right rotations used for the observed likelihood may only be applied to a Q update with the corresponding score/auxiliary transformation, since the E-step weights are frozen. The original independent PX map is not a map of this model.

## Coordinates, score and observed information

The frame transformation \((V,B_k)\mapsto(VR,R^{\mathsf T}B_k)\) for \(R\in O(s)\) and the class rotations \(B_k\mapsto B_kO_k\), \(O_k\in O(r)\), preserve the observed model. Mixture labels are discrete permutations. For a regular interior point the common plane is recovered as the column space of \([a_1\ \cdots\ a_K]\). For class rank \(r\) and joint rank \(s\) the dimension is \(s(q-s)+K[sr-r(r-1)/2]+Kp+K-1\). If the joint rank is less than \(s\), many planes yield the same covariance tuple. If a class loses rank, its loading rotation has a larger stabilizer. Empty or coinciding mixture components can introduce further degeneracy. Information is checked on the regular coordinates without eliminating negative or near-zero statistical directions. At \(s=q\), \(V=I_q\) gives precisely the independent model.

Given an anchor, let \([V_0,W_0]\) be an orthogonal basis of its plane and complement. Use a graph chart \(U(H)=V_0+W_0H\) and \(a_k=U(H)C_k\), with a pivoted triangular gauge on \(C_k\). For an orthonormal representation, factor \(U(H)=V(H)R(H)\) and set \(B_k=R(H)C_k\). The chart and QR representation give exactly the same \(a_k\). With the last mixture logit zero, let \(f(x)=(\alpha,\beta,a)\) be the ambient map and \(J=\partial f/\partial x\). The plane and coefficient directions obey \(da_k=W_0\,dH\,C_k+U\,dC_k\). Full rank of the stacked coefficients makes the graph directions injective. The triangular gauges remove independent right rotations within a chart. The chart is recentered at each Newton anchor.

For one subject with complete variables \((c_i,u_i)\), use \(e_{it}=y_{it}-\sigma(\eta_{itk})\) and \(v_{it}=\sigma(\eta_{itk})(1-\sigma(\eta_{itk}))\). Its complete score in ambient coordinates is \(c_{i,-K}-\pi_{-K}\) for logits, \(c_{ik}X_i^{\mathsf T}e_i\) for \(\beta_k\), and \(c_{ik}Z_i^{\mathsf T}e_i u_i^{\mathsf T}\) for \(a_k\). Its negative complete Hessian contains the multinomial logit information and, within a component, \(\sum_t v_{it}d_{it}d_{it}^{\mathsf T}\), \(d_{it}=(x_{it},\operatorname{vec}(z_{it}u_i^{\mathsf T}))\). The within-class \(\beta\)-loading cross block is retained. Posterior dependence generates additional cross-class and logit blocks in the missing information.

Write \(S_i\) for the complete score and \(I_{c,i}\) for the negative complete Hessian. Fisher gives \(g=\sum_i E(S_i\mid y_i)\), and Louis gives \(I=\sum_i[E(I_{c,i}\mid y_i)-\operatorname{Cov}(S_i\mid y_i)]\). In graph coordinates,

\[
 g_x=J^{\mathsf T}g,\qquad I_x=J^{\mathsf T} I J-\sum_j g_j\nabla^2 f_j.
\]

The last term consists solely of mixed \(H,C_k\) entries because \(U(H)C_k\) is bilinear. It is retained even at a constrained stationary point, where an ambient normal score can be nonzero. The implementation tests directional derivatives and information against frozen-node centered finite differences on dataset 1. Frozen nodes make the comparison a check of exact derivatives of the same numerical objective. Higher-order re-adapted and separately scrambled integrations probe the statistical integral.

## Optimization and certification

The first start uses leading eigenvectors of \(\sum_k \hat D_k\) from the archived independent estimate, equivalently left singular vectors of the concatenated loadings. It projects the original loadings and continues jointly in \((H,C,\beta,\alpha)\). A second training-derived candidate embeds the preceding smaller fit and adds \(10^{-3}\) times the projected archived loading to attain full joint rank. The higher GH9 feasible starting likelihood selects the start. These steps use training data alone. The graph chart permits the shared subspace to move. At \(s=10\) the same optimizer and certificate are applied starting from the archive, with any higher-likelihood nested candidate considered. The independent archived estimate is also retained to distinguish continuation effects from covariance constraints.

Newton proposals scale by the diagonal of expected complete information, use an eigenvalue floor for step calculation and a radius, and must pass Armijo screening followed by the existing paired Hermite and independently scrambled Sobol likelihood guard. The floor changes the search direction, not the objective or the reported curvature. The exact nesting relation applies to suprema of the models, including lower-span strata. The script checks observed fitted likelihoods with a 0.15-nat tolerance. A failed check diagnoses a numerical or optimization problem and must be shown separately.

The shared certificate uses the unfloored identifiable information from GH7 and GH9. It records the worst standardized score, a conservative minimum-eigenvalue lower estimate using the inter-order operator discrepancy, the predicted quadratic gain and covariance displacement of the local undamped step, independent absolute integration agreement at both the fit and reference, and a conservative gap to constrained L-BFGS polishing with re-adapted nodes. These are local criteria. The reference is an independently computed local numerical check, not a global bound. Cutoffs and initial choices are fixed in `configs/shared_subspace.json`. Near-zero or negative curvature, failed numerical agreement, or a missed check prevents certification. No original independent PX fixed-point criterion is applied to the shared fit.

Use \(\mathrm{BIC}=-2\ell+d_s\log n\) on training subjects only, reporting the raw minimum and a qualified minimum among certified fits. Mixture nonidentifiability and lower-rank/low-span strata can invalidate regular Laplace approximations. BIC is a descriptive selection rule here, and can prefer overly restrictive dimensions for recovery. Training truth labels are used only afterward to align classes for Assessment. The resulting mapping is held fixed on test subjects.
