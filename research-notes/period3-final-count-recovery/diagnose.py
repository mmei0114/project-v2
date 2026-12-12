"""Read-only audit of the frozen count-response preflights."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "period3-final-extension"))
from common import read, write, source
from designs import paired
from model import logkernel, score, curvature

ARCHIVE = Path("results/period3-final-extension")
OUT = Path("results/period3-final-count-recovery")
Q = [0, .01, .05, .5, .9, .95, .99, .999, 1]
FAMILIES = ("poisson", "nb")


def describe(d, labels, effects, truth):
    eta = np.einsum("itp,ip->it", d.x, truth.beta[labels]) + np.einsum("itq,iq->it", d.z, effects)
    cond = np.exp(eta)
    expected = np.exp(d.x[0] @ truth.beta.T +
                      .5 * np.einsum("ti,kij,tj->tk", d.z[0], truth.D, d.z[0]))
    summary = {}
    for indicator, name in [(np.ones(d.n, bool), "all"), *((labels == k, str(k+1)) for k in range(4))]:
        e, m, y = eta[indicator], cond[indicator], d.y[indicator]
        z = d.mask[indicator]
        rows, visits = np.where((y >= 100) & z)
        subjects = np.flatnonzero(indicator)[rows]
        summary[name] = dict(subjects=int(indicator.sum()), eta_quantiles=np.quantile(e[z], Q).tolist(),
            conditional_mean_quantiles=np.quantile(m[z], Q).tolist(), conditional_mean=float(m[z].mean()),
            marginal_mean=float((expected @ truth.pi).mean() if name == "all" else expected[:, int(name)-1].mean()),
            mean=float(y[z].mean()), variance=float(y[z].var()), zero=float(np.mean(y[z] == 0)),
            count_quantiles=np.quantile(y[z], Q).tolist(), over_100=float(np.mean(y[z] >= 100)),
            all_zero_subjects=int(np.all(y == 0, axis=1).sum()),
            nonfinite=dict(eta=int((~np.isfinite(e)).sum()), conditional=int((~np.isfinite(m)).sum()),
                           response=int((~np.isfinite(y)).sum())),
            extremes=[dict(subject=int(i), visit=int(j), label=int(labels[i])+1, count=int(d.y[i,j]),
                          eta=float(eta[i,j])) for i,j in zip(subjects,visits)])
    return summary, eta


def derivatives(d, eta):
    rng = np.random.default_rng(971245)
    index = rng.choice(eta.size, min(eta.size, 1000), replace=False)
    e, y = eta.ravel()[index], d.y.ravel()[index]
    tails = np.array([eta.min(), -50., -25., -10., 0., 10., 20., eta.max()])
    e = np.r_[e,np.repeat(tails,4)]
    y = np.r_[y,np.tile([0,1,100,d.y.max()],len(tails))]
    h = 3e-5
    g, c = score(d,e,y), curvature(d,e,y)
    if d.family == "poisson":
        from scipy.special import gammaln
        pmf = y*e-np.exp(e)-gammaln(y+1)
        scipy = poisson.logpmf(y, np.exp(e))
    else:
        from scipy.special import expit, gammaln
        pmf = logkernel(d,e,y)+gammaln(y+d.size)-gammaln(d.size)-gammaln(y+1)
        scipy = nbinom.logpmf(y, d.size, expit(np.log(d.size)-e))
    grad = (logkernel(d,e+h,y)-logkernel(d,e-h,y))/(2*h)
    curv = -(score(d,e+h,y)-score(d,e-h,y))/(2*h)
    # SciPy's mean/size probability interface rounds to 1 at sufficiently negative eta.
    reliable = np.isfinite(scipy) & ((e >= -20) if d.family == "nb" else True)
    return dict(eta_range=[float(e.min()),float(e.max())], max_pmf_abs=float(abs(pmf[reliable]-scipy[reliable]).max()),
                max_pmf_scaled=float((abs(pmf[reliable]-scipy[reliable])/(1+abs(scipy[reliable]))).max()),
                scipy_probability_interface_excluded=int((~reliable).sum()),
                max_score_scaled=float((abs(g-grad)/(1+abs(g))).max()),
                max_curvature_scaled=float((abs(c-curv)/(1+abs(c))).max()))


def certificate_values(a):
    f = a["deterministic"]
    e, ref = a["likelihood"], a["reference"]
    info = a["information"]
    ch = a["chains"]["full"][-1]
    tq = a["chains"]["subject"][-1]
    def intervals(b):
        hh = b["hermite"]
        qq = b["rqmc"][-2:]
        return dict(trusted=b["trusted"], her_movement=abs(hh[-1]["ll"]-hh[-2]["ll"]),
                    rq_discrepancy=max(abs(v["ll"]-hh[-1]["ll"]) for v in qq),
                    score=max(v["invariant"] for v in [hh[-1],*qq]),
                    highest_hermite=hh[-1]["ll"])
    return dict(criteria=a["certificate"]["criteria"], endpoint=intervals(e), reference=intervals(ref),
        score=a["certificate"]["invariant_score"], horizontal=a["certificate"]["observed_score"],
        min_pi=e["hermite"][-1]["min_pi"], min_loading_sv=e["hermite"][-1]["min_loading_sv"],
        gap=a["certificate"]["conservative_gap"], info_lower=info["lower"], info_quadrature_error=info["quadrature_difference"],
        info_ll_gap=abs(e["hermite"][-1]["ll"]-info["orders"][-1]["ll"]),
        px_moves={k:max(m["step"][k] for m in f["maps"]) for k in ("beta","pi","covariance")},
        px_difference=f["difference"], px_q=[m["q_gain"] for m in f["maps"]],
        px_residual=max(m["residual"] for m in f["maps"]), px_auxiliary=min(m["auxiliary_min"] for m in f["maps"]),
        px_gain_upper=f["likelihood"]["upper"], px_integral=f["likelihood"],
        chains_full=ch, chains_subject=tq)


def run(family):
    folder = ARCHIVE / "tasks" / f"sensitivity-{family}-0036"
    job = read(folder / "job.json")
    saved = read(folder / "result.json")
    data, truth, target = paired(job)
    archive = np.load(folder / "data.npz")
    dist, checks = {}, {}
    for split, (d, lab, b) in data.items():
        np.testing.assert_array_equal(d.y,archive[split+"_response"])
        np.testing.assert_array_equal(lab,archive[split+"_labels"])
        np.testing.assert_allclose(b,archive[split+"_b"],atol=2e-13,rtol=0)
        dist[split], eta = describe(d,lab,b,truth)
        checks[split] = derivatives(d,eta)
    cert = certificate_values(read(folder / "certificate.json"))
    trace = [json.loads(x) for x in (folder / "iterations.jsonl").read_text().splitlines()]
    attempts = [{k:x.get(k) for k in ("iteration","look","draws_per_chain","residual","fit_iterations","class_residuals",
                    "q_gain","mcse","q_lower","route","diagnostics","train_accept","valid_accept","psi_eig")}
                for x in trace if x.get("kind") == "attempt"]
    oracle = {k:dict(passed=v["passed"], rank=10 if k.endswith("full") else 4,
                     history=v["audit"]["history"]) for k,v in saved["oracle"].items()}
    write(OUT / "diagnostics" / f"{family}.json",dict(job=job, data_seeds=read(source(36)/"seeds.json"),
        dgp=dict(model="Poisson log link" if family=="poisson" else "NB2 log link, mean–size", size=None if family=="poisson" else 3,
                 beta=truth.beta.tolist(), D=truth.D.tolist(), pi=truth.pi.tolist(), rank=4,
                 offset=read(folder/"count-validation.json")["offset"], offset_rule="Analytic marginal mean 2 on full scheduled grid",
                 train_n=data["train"][0].n,test_n=data["test"][0].n,T=data["train"][0].y.shape[1]),
        distribution=dist, derivatives=checks, terminal=saved["terminal"], certificate=cert,
        px_attempts=attempts, newton=[x for x in trace if x.get("kind","").startswith("newton_")],
        oracle=oracle, profile=saved["profile"], metrics=saved["metrics"], recovery=saved["covariance"]))


if __name__ == "__main__":
    run(sys.argv[1])
