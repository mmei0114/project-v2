"""Production Period-3 replay and formal simulations using the archived estimator."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_mcem import fitted
from study import atomic_json
from validate_fixed_endpoint import digest, read

DIR = Path(__file__).resolve().parent
ROOT = Path("results/period3-final-1000")
CONFIG = DIR/"config.json"
OLD = Path("results/period3-toeplitz-pilot")
PREVIOUS = DIR.parent/"toeplitz-pattern-comparison"
spec = spec_from_file_location("locked_period3",PREVIOUS/"run.py")
period3 = module_from_spec(spec)
spec.loader.exec_module(period3)
dense,easy = period3.dense,period3.easy
PLAN,PILOT,CAL,CORE = period3.settings()
METHODS = period3.METHODS
PHASES = ("train","test")
PLAN_FINAL = read(CONFIG)


def save_if_equal(path, data):
    if path.exists():
        if read(path)!=data:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        atomic_json(path,data)


def seeds():
    # Allocate disjoint uint32 blocks, with enough room for unchanged internal offsets.
    roles = ("data_seed","test_seed","init_seed","fit_seed","train_integration_seed","test_integration_seed")
    size = PLAN_FINAL["seed_block_size"]
    forbidden = set()
    archives = [Path("results")/name for name in (
        "period3-toeplitz-pilot","period4-toeplitz-pilot","period5-toeplitz-pilot",
        "enhanced-toeplitz-pilot","toeplitz-covariance-pilot","dense-covariance-pilot","easy-mle-pilot","difficulty-calibration")]
    for d in archives:
        for file in d.glob("rep-*/*.json"):
            if file.name not in ("fit.json","result.json","oracle.json"):
                continue
            data=read(file)
            meta=data.get("meta",data)
            forbidden.update(int(meta[k])//size for k in roles if k in meta)
    forbidden.update(int(s)//size for s in CAL["confirmation_seeds"]+CAL["search_seeds"]+PILOT["test_seeds"])
    rng = np.random.default_rng(PLAN_FINAL["seed_entropy"])
    admissible = np.array(sorted(set(range(256,2**32//size))-forbidden))
    n = PLAN_FINAL["replications"]
    blocks = rng.choice(admissible,(n,len(roles)),replace=False)
    manifest = []
    for i,b in enumerate(blocks,1):
        m = {role:int(block)*size for role,block in zip(roles,b)}
        m.update(rep=i,config_sha256=digest(CONFIG),study_scenario="period3-final-1000",
                 streams=dict(train=m["data_seed"],test=m["test_seed"],mcmc=m["fit_seed"],
                              newton=m["fit_seed"]+19871,deterministic_px=m["fit_seed"]+129,
                              endpoint=m["fit_seed"]+821,fixed_chains=m["fit_seed"]+7327,
                              local_reference=m["fit_seed"]+9179))
        manifest.append(m)
    return manifest


def prepare():
    truth,target,design = period3.inputs("period3",PLAN,PILOT,CAL,preflight=True)
    original = read(OLD/"design.json")
    for k in ("D","X","Z"):
        np.testing.assert_allclose(design[k],original[k],rtol=0,atol=1e-13)
    np.testing.assert_allclose(truth.beta,original["truth"]["beta"],rtol=0,atol=1e-13)
    save_if_equal(ROOT/"truth/design.json",design)
    save_if_equal(ROOT/"config/effective.json",dict(formal=PLAN_FINAL,prior=PLAN,easy=PILOT,calibration=CAL,estimator=CORE))
    seed_file = ROOT/"manifest/seeds.json"
    if not seed_file.exists():
        atomic_json(seed_file,seeds())
    manifest = read(seed_file)
    if len(manifest)!=PLAN_FINAL["replications"] or any(m["rep"]!=i or m["config_sha256"]!=digest(CONFIG)
          for i,m in enumerate(manifest,1)):
        raise ValueError("Seed manifest does not match the frozen config.")
    print(f"Seed manifest {digest(seed_file)}",flush=True)


def case_data(meta,pilot,truth):
    train,y=easy.simulate_easy(meta["data_seed"],pilot["train_n"],truth)
    test,yt=easy.simulate_easy(meta["test_seed"],pilot["test_n"],truth)
    return train,y,test,yt


def checksum_tree(folder):
    return {str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in ("COMPLETE.json",) and not p.name.endswith(".tmp")}


def pattern(result,D,truth):
    k = np.arange(D.shape[-1])
    upper = np.triu_indices(len(k),1)
    x,y = D[:,upper[0],upper[1]],truth[:,upper[0],upper[1]]
    result["signed_offdiag_correlation"] = [float(np.corrcoef(a,b)[0,1]) for a,b in zip(x,y)]
    result["signed_offdiag_accuracy"] = np.mean(np.sign(x)==np.sign(y),axis=1).tolist()
    diag = D.diagonal(axis1=-2,axis2=-1)-truth.diagonal(axis1=-2,axis2=-1)
    result["diagonal_rmse"] = np.sqrt(np.mean(diag**2,axis=1)).tolist()
    lags = lambda d:np.stack([np.diagonal(d,offset=h,axis1=-2,axis2=-1).mean(1) for h in k],axis=1)
    a,b = lags(D),lags(truth)
    result["subdiagonal"] = dict(curves=a.tolist(),truth=b.tolist(),
        rmse=np.sqrt(np.mean((a-b)**2,axis=1)).tolist(),
        correlation=[float(np.corrcoef(r[1:],s[1:])[0,1]) for r,s in zip(a,b)],
        sign=np.mean(np.sign(a[:,1:])==np.sign(b[:,1:]),axis=1).tolist())


def replication(meta,folder):
    start=perf_counter()
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"COMPLETE.json").exists():
        mark=dense.checked(folder/"COMPLETE.json",meta)
        if checksum_tree(folder)!=mark["sha256"]:
            raise ValueError(f"Completed artifacts changed in {folder}")
        return
    save_if_equal(folder/"seeds.json",meta)
    truth,target = period3.inputs("period3",PLAN,PILOT,CAL)
    design = read(ROOT/"truth/design.json")
    dense.paired_data = case_data
    dense.fit_worker(meta,PILOT,CORE,truth,target,folder)
    oracle_error = None
    try:
        period3.oracle_worker(meta,PILOT,PLAN,truth,target,design,folder)
    except ArithmeticError:
        # Precision failures are scientific outcomes and have archived point values and diagnostics.
        candidate=folder/"oracle.json"
        if not candidate.exists():
            raise
        oracle_error="oracle_precision"
    fit,oracle = [dense.checked(folder/f"{m}.json",meta) for m in ("fit","oracle")]
    train,y,test,yt=case_data(meta,PILOT,truth)
    if dense.data_hashes(train,y,test,yt)!=oracle["data_hashes"]:
        raise ValueError("MLE and Oracle data hashes differ.")
    aligned = fitted(fit["aligned"])
    with np.load(folder/"mle-posterior.npz") as f, np.load(folder/"oracle.npz") as o:
        arrays = {k:f[k] for k in f.files} | {k:o[k] for k in o.files}
    for p in PHASES:
        for m in METHODS+("latent",):
            arrays[f"{p}_{m}_map"]=arrays[f"{p}_{m}"].argmax(1)
    np.savez_compressed(folder/"predictions.tmp.npz",**arrays)
    (folder/"predictions.tmp.npz").replace(folder/"predictions.npz")
    parameters=fit["parameters"]|dict(beta_bias=(aligned.beta-truth.beta).tolist(),pi_bias=(aligned.pi-truth.pi).tolist())
    pattern(parameters,aligned.D,truth.D)
    results={p:{m:period3.score_with_recall(v) for m,v in
              (fit["assessment"][p]|oracle["assessment"][p]).items()} for p in PHASES}
    atomic_json(folder/"evaluation.json",dict(meta=meta,assessment=results,latent=oracle["gaussian"],
               recovery=parameters,estimated_D=aligned.D.tolist(),oracle_issue=oracle_error,
               oracle_precision={p:{m:d["passed"] for m,d in q.items()} for p,q in oracle["precision"].items()}))
    atomic_json(folder/"COMPLETE.json",dict(meta=meta,sha256=checksum_tree(folder),
               mle_certified=fit["certificate"]["certified"],oracle_issue=oracle_error,
               fit_seconds=fit["profile"]["wall_seconds"],oracle_seconds=oracle["wall_seconds"],
               elapsed_seconds=perf_counter()-start,peak_rss=max(fit["profile"]["peak_rss_bytes"],oracle["peak_rss_bytes"])))


def validate():
    from model import initialize
    i=PLAN_FINAL["historical_replication"]
    archived=OLD/f"rep-{i:02d}"
    old_fit=read(archived/"fit.json")
    old_integrals=read(archived/"oracle.json")
    metadata=old_fit["meta"]
    root=ROOT/"benchmark"/"linux-validation"
    root.mkdir(parents=True,exist_ok=True)
    if (root/"validation.json").exists():
        if not read(root/"validation.json")["passed"]:
            raise ValueError("Historical validation is blocked. See validation.json.")
        return
    truth,target=period3.inputs("period3",PLAN,PILOT,CAL)
    train,y,test,yt=case_data(metadata,PILOT,truth)
    with np.load(archived/"mle-posterior.npz") as p:
        for k,value in (("train_y",y),("test_y",yt),("train_response",train.y),("test_response",test.y)):
            np.testing.assert_array_equal(p[k],value)
    np.testing.assert_allclose(truth.D,fitted(old_fit["truth"]).D,atol=1e-13,rtol=0)
    initial=initialize(train,4,4,metadata["init_seed"],CORE["initialization"])
    old_initial=fitted(read(archived/"checkpoint-initial.json"))
    permutation=dense.alignment(dense.Precision(train,read(dense.BASE_CONFIG)).hermite(old_initial,5)["tau"].argmax(1),
                               dense.Precision(train,read(dense.BASE_CONFIG)).hermite(initial,5)["tau"])
    initial=initial.take(permutation)
    init_diffs={k:float(np.max(abs(getattr(initial,k)-getattr(old_initial,k)))) for k in ("beta","pi","D")}
    replication(metadata,root)
    fit=read(root/"fit.json")
    oracle=read(root/"oracle.json")
    limit=PLAN_FINAL["compatibility"]
    numerical={}
    for split in PHASES:
        for name in ("full","pca"):
            a,b=oracle["assessment"][split][name],old_integrals["assessment"][split][name]
            numerical[f"{split}_{name}_ll_per_subject"]=abs(a["log_per_subject"]-b["log_per_subject"])
            numerical[f"{split}_{name}_ari"]=abs(a["ari"]-b["ari"])
    numerical["mle_endpoint_ll_per_subject"]=abs(fit["likelihood"]["hermite"][-1]["ll"]-
                                                 old_fit["likelihood"]["hermite"][-1]["ll"])/train.n
    numerical["mle_heldout_ari"]=abs(fit["assessment"]["test"]["mle"]["ari"]-old_fit["assessment"]["test"]["mle"]["ari"])
    numerical["covariance_recovery"]=abs(fit["parameters"]["full_relative"]-old_fit["parameters"]["full_relative"])
    passed=(max(init_diffs.values())<1e-7 and all(v<limit["ari"] if "ari" in k else
             v<limit["covariance_error"] if k=="covariance_recovery" else v<limit["likelihood_per_subject"]
             for k,v in numerical.items()) and fit["certificate"]["certified"] and
             all(p["passed"] for q in oracle["precision"].values() for p in q.values()))
    atomic_json(root/"validation.json",dict(passed=passed,initial_differences=init_diffs,observed=numerical,
             original_certificate=old_fit["certificate"],linux_certificate=fit["certificate"],tolerances=limit))
    if not passed:
        raise ValueError("Historical compatibility check failed.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("prepare","validate","rep"))
    ap.add_argument("rep",nargs="?",type=int)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=="prepare":
            prepare()
        elif args.stage=="validate":
            validate()
        else:
            if args.rep is None or not 1<=args.rep<=PLAN_FINAL["replications"]:
                ap.error("Invalid formal replication number.")
            meta=read(ROOT/"manifest/seeds.json")[args.rep-1]
            replication(meta,ROOT/"replications"/f"replication_{args.rep:04d}")


if __name__=="__main__":
    main()
