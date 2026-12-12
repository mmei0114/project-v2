# Matched covariance separability with fixed Oracle parameters

## Trace-preserving factorial design

The frozen simulator specifies five paired harmonic eigenvalues. Its fourth is \(a_4=\sqrt{0.10\cdot0.05}=0.07071067811865476\). Each value belongs to both the cosine and sine coordinate of a harmonic. The original A and B covariance groups are \((1.10,0.65,0.10,a_4,0.05)\) and \((0.10,0.65,1.10,a_4,0.05)\). The strengthened first group is \((1.60,0.20,0.05,a_4,0.05)\), reassigning 0.50 from the second and third pairs to the first. In a shared-leading-plane scenario, the second group swaps pairs 1 and 3. In an orthogonal scenario its new ordering is \((a_3,a_4,a_1,a_2,a_5)\) for first-group spectrum \((a_1,\ldots,a_5)\). Thus every group has trace \(2(1.90+a_4)=3.9414213562\). C keeps the spectrum of A and D keeps that of B. All eigenvalues are positive and the fourth-to-fifth eigenvalue gaps are positive. The primary fixed effects and mixing weights are copied verbatim. The original fixed schedule and both design matrices are constructed by the original simulator.

For the frozen design \(z_{2h-1}(t)=\sqrt 2\cos(2\pi ht)\) and \(z_{2h}(t)=\sqrt 2\sin(2\pi ht)\) at harmonic \(h\). If \(s_{gh}\) is the pair eigenvalue of covariance group \(g\),

\[
 \operatorname{Cov}\{z(t)^Tb,z(t')^Tb\mid g\}
 = 2\sum_{h=1}^5 s_{gh}\cos(2\pi h(t-t')).
\]

For every visit, \(z(t)^TD_gz(t)=2\sum_hs_{gh}=\operatorname{tr}(D_g)\). Therefore at any fixed-effect level \(f\), each group has the same latent normal marginal \(N(x(t)^T\beta_f,\operatorname{tr}(D_g))\). Conditional on \(f\), all single-visit Bernoulli distributions and variances \(m_f(t)(1-m_f(t))\) agree across covariance groups and across designs. Here \(m_f(t)=E[\operatorname{logit}^{-1}(x(t)^T\beta_f+\sqrt{\operatorname{tr}(D_g)}Z)]\), \(Z\sim N(0,1)\). Changes in covariance-group classification can therefore come from the joint response distribution. Empirical sample means can still vary. For rank-four Oracle evaluation, the retained trace can differ between weak and strong scenarios because the truncation changes; within each scenario both covariance groups still have the same retained trace. The true response always uses the common full trace.

## Gaussian and time-domain comparisons

For centered Gaussian effects with true covariance groups \(P\) and \(Q\), define symmetric KL as the arithmetic mean of the two directed divergences. The formulas are

\[
 \operatorname{KL}(P\|Q)=\tfrac12\{\operatorname{tr}(Q^{-1}P)-q+\log|Q|-\log|P|\},\qquad
 \operatorname{SKL}=\tfrac14\{\operatorname{tr}(Q^{-1}P+P^{-1}Q)-2q\},
\]
\[
 B(P,Q)=\tfrac12\left\{\log\left|\tfrac{P+Q}{2}\right|-\tfrac12(\log|P|+\log|Q|)\right\}.
\]

The study also reports \(\|P-Q\|_F\), angles \(\arccos\sigma_j(V_P^TV_Q)\) for the two leading 4D planes, and the explained fraction \(\sum_{j\le4}\lambda_j/\operatorname{tr}(D_g)\). The time-domain results use differences at every distinct lag of the equally spaced schedule and an RMSE over all off-diagonal entries of \(Z(P-Q)Z^T\). The Gaussian distances concern latent effects. The logistic link, finite binary trajectory and unknown fixed-effect group change the classification problem. Measured Bernoulli-trajectory performance answers separability on the observed scale.

## Three posterior rules

1. The latent rule uses \(p(g\mid b)\propto\pi_g\phi_{10}(b;0,D_g)\) and observes the actual simulated \(b_i\). It only scores the two covariance groups. Under the frozen crossed design both group priors are one half.
2. The full rule computes \(p(k\mid y)\propto\pi_k\int \phi_{10}(u)\prod_t p(y_t\mid k,u)du\) with the true full-rank loading and remaining parameters.
3. The PCA rule uses the same observed-trajectory expression with \(u\in\mathbb R^4\) and the leading-eigenpair truncation of the true covariance.

Four-class MAP maximizes its four posteriors. Binary MAP for either crossed grouping sums the corresponding posterior probabilities before maximizing. These separate decisions need not be the groups of the four-class MAP. Confusion matrices are truth rows and MAP columns in generative order. Entropy uses natural logs and Brier is the sum over classes of squared deviations from the one-hot truth. Binary entropy and Brier have different scales from four-class entropy and Brier. The full rule is optimal in expected zero-one loss for its true model, not necessarily on any finite dataset or under ARI. The PCA rule is a misspecified reference at fixed rank.

## Pairing and numerical audit

Within each of five independent prespecified seeds, the four scenarios share labels, standard-normal effect draws and uniform Bernoulli draws. The original design and distributions are used, with a uniform-threshold Bernoulli implementation to ensure pairing. Original A is a fresh sample from the historical laws under these seeds. QMC scrambles are deterministic and independent across the repeats of a rule and across budgets, with the matching seed reused across scenarios. Comparisons use 400 trajectories per scenario and five paired differences, with descriptive unadjusted Student intervals using the dataset as unit.

Full Oracle uses two independent adaptive Student-t/Sobol rules per budget and two adjacent budgets. The reported posterior is the mean of the two highest-used posterior vectors and the reported log score is the mean of the corresponding log-score estimates. The checks retain mean and maximum posterior discrepancies, disagreement rates for all three MAP decisions, absolute log likelihood per subject, and importance ESS. The rank-four Oracle uses order 11 adaptive Hermite, order 9 as a deterministic check, and an independent adaptive Sobol rule. Probabilities within the threshold can still differ close to the decision boundary. The report retains all differences and flags any failed numerical checks. These numerical diagnostics apply to the probability evaluation only. Phase 1 does not optimize or fit any MLE.
