"""Three locked Toeplitz simulations using the frozen independent estimator."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.linalg import subspace_angles, toeplitz
from threadpoolctl import threadpool_limits

from model import Params, design, loadings
from study import atomic_json
from validate_fixed_endpoint import CONFIG, digest, read

DIR=Path(__file__).resolve().parent
ROOT=Path("results/toeplitz-covariance-pilot")
SPEC=DIR/"config.json"
METHODS=("mle","full","pca")
dense_spec=spec_from_file_location("toeplitz_dense_helpers",DIR.parent/"dense-covariance-pilot"/"run.py")
dense=module_from_spec(dense_spec)
dense_spec.loader.exec_module(dense)
easy=dense.easy


def settings():
    plan=read(SPEC)
    pilot,cal,core=easy.settings()
    if digest(easy.SPEC)!=plan["easy_settings_sha256"] or digest(CONFIG)!=plan["production_sha256"]:
        raise ValueError("A frozen input changed.")
    if plan["replicates"]!=[1,2,3] or pilot["scenario"]!="F-g1.5" or plan["gamma"]!=1.5:
        raise ValueError("The preregistered design changed.")
    return plan,pilot,cal,core


def inputs(plan,pilot,cal):
    ref,_,_=easy.parameter_inputs(pilot,cal)
    q=plan["dimensions"]["q"]
    rho=plan["rho"]
    var=plan["trace"]/q
    h=np.arange(q)
    D=np.stack([toeplitz(var*np.power(coef,h)) for coef in (-rho,rho)])
    signs=(-1.)**h
    np.testing.assert_array_equal(D[0],signs[:,None]*D[1]*signs)
    eig,vec=np.linalg.eigh(D)
    np.testing.assert_allclose(eig[0],eig[1],atol=1e-13,rtol=0)
    np.testing.assert_allclose(np.trace(D,axis1=1,axis2=2),plan["trace"],atol=1e-13,rtol=0)
    np.testing.assert_array_equal(D.diagonal(axis1=1,axis2=2),np.full((2,q),var))
    assert eig.min()>0 and np.all(eig[:,-4]>eig[:,-5])
    truth=Params(ref.pi,ref.beta,np.linalg.cholesky(D)[[0,1,0,1]])
    np.testing.assert_allclose(truth.D,D[[0,1,0,1]],atol=1e-13,rtol=0)
    np.testing.assert_array_equal(ref.pi,np.full(4,.25))
    target=Params(truth.pi,truth.beta,loadings(truth.D,4))
    time=(np.arange(plan["dimensions"]["T"])+.37)/plan["dimensions"]["T"]
    X=design(time,q)
    Z=X[:,:q]
    expected=[f"{name}{h}" for h in range(1,6) for name in ("cos","sin")]
    assert expected==plan["coordinate_order"]
    expected_Z=np.column_stack([np.sqrt(2)*f(2*np.pi*h*time) for h in range(1,6) for f in (np.cos,np.sin)])
    np.testing.assert_allclose(Z,expected_Z,atol=1e-13,rtol=0)
    latent=Z@D@Z.T
    latent_pca=Z@target.D[:2]@Z.T
    visit_var=latent.diagonal(axis1=1,axis2=2)
    pca_var=latent_pca.diagonal(axis1=1,axis2=2)
    mu=ref.beta[[0,2]]@X.T
    def marginal(v,order=64):
        return easy.prior.gaussian_marginals(mu[:,None,:],v[None,:,:],order=order)
    m=marginal(visit_var)
    mp=marginal(pca_var)
    m_err=max(np.max(abs(m-marginal(visit_var,48))),np.max(abs(mp-marginal(pca_var,48))))
    audit=dict(protocol_sha256=digest(SPEC),coordinates=expected,truth=dense.as_dict(truth),target=dense.as_dict(target),
               D=D.tolist(),target_D=target.D[:2].tolist(),visit_time=time.tolist(),X=X.tolist(),Z=Z.tolist(),
               eigenvalues=eig[:,::-1].tolist(),trace=np.trace(D,axis1=1,axis2=2).tolist(),
               min_eigenvalues=eig[:,0].tolist(),rank4_gap=(eig[:,-4]-eig[:,-5]).tolist(),
               frobenius_distance=float(np.linalg.norm(D[0]-D[1])),coordinate_variances=D.diagonal(axis1=1,axis2=2).tolist(),
               leading_angles_deg=np.sort(np.degrees(subspace_angles(*vec[:,:,-4:]))).tolist(),
               cumulative_fraction=(np.cumsum(eig[:,::-1],axis=1)/eig.sum(1)[:,None]).tolist(),
               longitudinal_covariance=latent.tolist(),pca_longitudinal_covariance=latent_pca.tolist(),
               visit_variance=visit_var.tolist(),visit_variance_ab_difference=(visit_var[0]-visit_var[1]).tolist(),
               visit_variance_ab_max=float(np.max(abs(visit_var[0]-visit_var[1]))),
               marginal_probability=m.tolist(),marginal_ab_difference=(m[:,0]-m[:,1]).tolist(),
               marginal_ab_max_by_fixed=np.max(abs(m[:,0]-m[:,1]),axis=1).tolist(),
               pca_marginal_probability=mp.tolist(),pca_marginal_ab_max_by_fixed=np.max(abs(mp[:,0]-mp[:,1]),axis=1).tolist(),
               marginal_quadrature_max_diff=float(m_err),
               latent_longitudinal_difference_norm=float(np.linalg.norm(latent[0]-latent[1])))
    return truth,target,audit


def metadata(rep,plan,pilot,cal):
    old=read(Path(plan["pairs_from"])/f"rep-{rep:02d}"/"fit.json")["meta"]
    expected=dense.metadata(rep,pilot,cal)
    for key in expected.keys()-{"config_sha256"}:
        if expected[key]!=old[key]:
            raise ValueError(f"Historical pairing differs on {key}, replicate {rep}.")
    return dict(old,config_sha256=digest(SPEC),paired_dense_sha256=old["config_sha256"])


def verify(plan,pilot,cal,truth,target,audit):
    seeds=[]
    for rep in plan["replicates"]:
        meta=metadata(rep,plan,pilot,cal)
        d,y,t,z=dense.paired_data(meta,pilot,truth)
        folder=Path(plan["pairs_from"])/f"rep-{rep:02d}"
        with np.load(folder/"mle-posterior.npz") as previous:
            np.testing.assert_array_equal(y,previous["train_y"])
            np.testing.assert_array_equal(z,previous["test_y"])
        seeds.append(meta)
    first=dense.paired_data(seeds[0],pilot,truth)[0].take(slice(0,11))
    for p in (truth,target):
        actual=dense.rqmc(first,p,9,1234)
        expected=easy.prior.evaluate(first,p,1234,power=9)
        assert abs(actual["ll"]-expected["ll"])<1e-10
        assert np.max(abs(actual["tau"]-expected["tau"]))<1e-12
    atomic_json(ROOT/"design.json",dict(audit,seeds=seeds))
    lines=["# Fitting preflight","",
           "Positive-definite coefficient covariances, reflected equal spectra, equal diagonals and traces, fixed Fourier coordinates and paired labels verified.",
           "Full-precision matrices, all eigenvalues, cumulative fractions, 50 by 50 visit covariances, and visit probabilities are saved in design.json.","",
           f'Minimum eigenvalue {min(audit["min_eigenvalues"]):.9f}. Trace {audit["trace"][0]:.9f}. '
           f'Frobenius distance {audit["frobenius_distance"]:.9f}.',
           "Principal angles in degrees " + ", ".join(f"{a:.5f}" for a in audit["leading_angles_deg"])+".",
           f'Maximum visit-variance gap {audit["visit_variance_ab_max"]:.6f}. Maximum visit probability gaps by fixed group '+
           ", ".join(f"{a:.6f}" for a in audit["marginal_ab_max_by_fixed"])+".",
           "The exact basis reconstruction uses one normal stream; each covariance uses its own Cholesky transform."]
    (ROOT/"preflight.md").write_text("\n".join(lines)+"\n")
    print("Preflight complete, including all three seed pairings.",flush=True)
    print("Trace",audit["trace"],"rank-4 fractions",[x[3] for x in audit["cumulative_fraction"]],
          "variance difference",audit["visit_variance_ab_max"],"marginal difference",audit["marginal_ab_max_by_fixed"],flush=True)


def launch(stage,plan):
    def worker(rep):
        folder=ROOT/f"rep-{rep:02d}"
        folder.mkdir(exist_ok=True)
        with (folder/f"{stage}-process.log").open("a") as log:
            subprocess.run([sys.executable,__file__,stage,"--rep",str(rep)],stdout=log,stderr=log,check=True)
        output=folder/("fit.json" if stage=="fit" else "oracle.json")
        if not output.is_file() or read(output)["meta"]["config_sha256"]!=digest(SPEC):
            raise RuntimeError(f"Missing Toeplitz output: {output}")
        return rep

    with ThreadPoolExecutor(max_workers=plan[f"{stage}_workers"]) as pool:
        for future in as_completed([pool.submit(worker,rep) for rep in plan["replicates"]]):
            print(stage,future.result(),"complete",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("verify","fit","oracle"))
    ap.add_argument("--rep",type=int)
    cli=ap.parse_args()
    plan,pilot,cal,core=settings()
    truth,target,audit=inputs(plan,pilot,cal)
    dense.ROOT=ROOT
    ROOT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if cli.stage=="verify":
            verify(plan,pilot,cal,truth,target,audit)
        else:
            if read(ROOT/"design.json")["protocol_sha256"]!=digest(SPEC):
                raise ValueError("Preflight does not match the configuration.")
            if cli.rep is None:
                launch(cli.stage,plan)
            elif cli.rep in plan["replicates"]:
                meta=metadata(cli.rep,plan,pilot,cal)
                folder=ROOT/f"rep-{cli.rep:02d}"
                folder.mkdir(exist_ok=True)
                if cli.stage=="fit":
                    dense.fit_worker(meta,pilot,core,truth,target,folder)
                else:
                    dense.oracle_worker(meta,pilot,plan,truth,target,folder,False)
            else:
                raise ValueError("Replicate outside the locked cohort.")


if __name__=="__main__":
    main()
