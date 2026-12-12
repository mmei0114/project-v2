# Oracle calibration of Bernoulli trajectory difficulty

## Fixed-effect and covariance changes

Let the two frozen fixed-effect vectors be \(\beta_+,\beta_-\), with center \(\mu_\beta=(\beta_++\beta_-)/2\) and half-difference \(\delta_\beta=(\beta_+-\beta_-)/2\). At multiplier \(\gamma\), set
\[
  \beta_{\pm}(\gamma)=\mu_\beta\pm\gamma\delta_\beta .
\]
This keeps the center and direction unchanged and changes both fixed-effect groups symmetrically. The two latent covariance variants occur within each fixed-effect group and class weights remain \(1/4\). The independent 400 subjects, 50 shared visits, dimensions \((K,p,q,r)=(4,12,10,4)\), X/Z and logistic link are the frozen primary settings.

With harmonic covariance eigenvalues \(\lambda_{gh}\) repeated twice per harmonic, the latent trajectory covariance is
\[
 C_g(t,t')=2\sum_{h=1}^{5}\lambda_{gh}\cos\{2\pi h(t-t')\}.
\]
Its diagonal is \(L=2\sum_h\lambda_{gh}\). B is loaded directly from the previous Strong Contrast protocol, which reads the original fourth harmonic eigenvalue \(\sqrt{0.10\cdot0.05}\). The balanced E/F patterns hold \(\epsilon\) in six dimensions and \(a=(L-6\epsilon)/4\) in the other four. Group A uses harmonics 1 and 2 for the leading plane, group B uses 3 and 4. Thus their principal angles are all 90 degrees. All eigenspaces are assessed for a positive fourth-to-fifth eigengap. A single visit at a fixed gamma and fixed-effect group has the same marginal distribution under all covariance designs, since it depends only on the latent mean and common variance \(L\). The four-class distributions may differ through temporal covariance. For the truncated Oracle the retained trace can differ across B/E/F, because the PCA projection discards different amounts of tail variance.

## Saturation and scores

For each subject and visit the conditional success probability is \(p(\eta)=\operatorname{logit}^{-1}(\eta)\) where \(\eta\sim N(m,L)\) given the class, \(m=x^\top\beta_{\pm}(\gamma)\). The exact conditional tail fraction at a threshold \(e\) is
\[
 \Phi\{[\operatorname{logit}(e)-m]/\sqrt L\}+
 \Phi\{[m-\operatorname{logit}(1-e)]/\sqrt L\}.
\]
The pilot averages this probability across visits and class weights, retains fixed-group averages, and checks observed tail fractions across paired simulations and both fixed-effect groups. Marginal probabilities integrate \(p(\eta)\) with one-dimensional GH48. The screening saturation criterion uses the empirical two-sided share outside 0.01–0.99. The limit of 10% was fixed as a descriptive screening guard before data generation. Report additional 0.05/0.95 and 0.10/0.90 cutoffs. The conditional tail fraction and marginal range answer different questions. Identical marginal saturation at fixed gamma does not imply identical joint classification difficulty. Test whether increasing mean separation raises fixed-group accuracy while lowering cov-group accuracy under matched designs.

Full and PCA Oracle classify original binary trajectories by their true-parameter and rank-four-parameter posteriors. Each binary grouping sums the two relevant posteriors before its MAP decision. For the latent Oracle, the true random effects themselves give Gaussian posterior probabilities over the two covariance groups. The latter is a two-class experiment. It remains comparable across covariances and is invariant to gamma at fixed covariance and fixed random draws, but four-class ARI, entropy, and Brier do not share the same scale.

## Selection and independence

In phase 1, all 12 combinations have three independent seeds and paired labels, normal draws and Bernoulli uniforms across combinations. Phase 2 reuses this pairing with five new seeds. The raw log and posterior records include each seed and a digest of the shared inputs. Scrambles are independent across quadrature repeats. Phase 1 uses rank-four Oracle only, evaluating GH11 with GH9 and independent Sobol checks. Phase 2 adds the full Oracle with paired budgets and two scrambles, plus the analytic latent Oracle. The maximum probability, MAP and average log-likelihood discrepancy thresholds are carried over from the earlier separability study. There is no parameter optimization.

The phase-1 rule locks the primary Easy candidate, Moderate anchor, and cross-covariance alternative using only training-free Oracle search summaries. The primary minimizes the total positive shortfalls in PCA ARI, fixed/covariance grouped accuracies and excess severe conditional tails. When candidates meet all screen targets, lower gamma then B/E/F breaks ties, favoring a smaller fixed-effect change and a less extreme covariance. The previously benchmarked B at gamma one is the Moderate anchor if its search PCA ARI is between 0.65 and 0.75. Otherwise the eligible alternative closest to 0.70 fills that role. The third slot uses a covariance family different from the primary and follows the same screen order. Screening also requires all of the corresponding PCA integration checks to pass. The freeze has no access to phase-2 results.

The report compares independent-phase means with the Easy targets and shows descriptive unadjusted Student intervals across the five validation datasets. These are estimates of population performance and not formal equivalence or superiority guarantees. The confirmation rule uses both Full/PCA mean ARI, both grouped accuracy means, an absolute mean Full–PCA ARI difference no greater than 0.03, and the 10% severe-tail bound. Thresholds are operational for this pilot. If a valid candidate misses any exact reference threshold, report the shortfall. Prefer a numerically eligible and simpler qualifying candidate, and leave Easy provisional if no candidate qualifies. Hard denotes the unchanged original setting, with results from the previous independent five-seed Oracle study. No historical experiment is replaced.
