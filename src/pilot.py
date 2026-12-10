"""Calibrate separations and evaluate DGP geometry before fitting."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_rand_score

from model import integrate, simulate


def describe(seed, opts):
    d, y, p = simulate(seed, **opts)
    result = integrate(d, p, 9, 601)
    pred = result["tau"].argmax(1)
    vi = ((d.z @ (p.D[0]-p.D[1]))*d.z).sum(-1)
    cov = d.z[0, d.mask[0]] @ p.D @ d.z[0, d.mask[0]].T
    x = d.x[d.mask]
    z = x[:, :d.q]
    outcomes = d.y[d.mask]
    # A positive expected log-density ratio identifies an observed-distribution
    # difference in the targeted comparison. Sample estimates include Oracle error.
    ll = result["logm"]
    ll_true = ll[np.arange(d.n), y]
    log_ratios = np.stack([ll_true-ll[np.arange(d.n), y^j] for j in (1,2)], axis=1)
    return dict(seed=seed, settings=opts, min_eigenvalue=float(np.linalg.eigvalsh(p.D).min()),
                rank_x=int(np.linalg.matrix_rank(x)), rank_z=int(np.linalg.matrix_rank(z)),
                cond_x=float(np.linalg.cond(x)), cond_z=float(np.linalg.cond(z)),
                diag_gap=float(abs(vi[d.mask]).max()), cov_gap=float(np.linalg.norm(cov[0]-cov[1])),
                y_mean=float(outcomes.mean()), y_var=float(outcomes.var()),
                zero_fraction=float(np.mean(outcomes == 0)), max_y=float(outcomes.max()),
                mean_log_ratio=log_ratios.mean(0).tolist(),
                se_log_ratio=(log_ratios.std(0,ddof=1)/np.sqrt(d.n)).tolist(),
                ess_min=float(result["ess"].min()), ari=float(adjusted_rand_score(y, pred)),
                accuracy=float(np.mean(y == pred)), fixed=float(np.mean(y//2 == pred//2)),
                covariance=float(np.mean(y%2 == pred%2)))


if __name__ == "__main__":
    specs = [(.38, {}), (.60, {}), (.85, {}), (.60, {"T":10}),
             (.60, {"irregular":True}), (.60, {"family":"poisson"}),
             (.60, {"family":"nb"}), (.60, {"scenario":"tail"}),
             (.60, {"q":20})]
    rows = [describe(2001+i, dict(delta=de, **opt)) for i, (de, opt) in enumerate(specs)]
    Path("results/pilot.json").write_text(json.dumps(rows, indent=2)+"\n")
    for r in rows:
        print(r)
