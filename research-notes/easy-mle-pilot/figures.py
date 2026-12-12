"""Prespecified Easy pilot figures from aligned estimates and original logs."""
import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from adaptive_mcem import fitted
from report import collect
from run import ROOT
from study import atomic_json
from validate_fixed_endpoint import read

COLORS={"mle":"#983b30","full":"#16607a","pca":"#39865e"}
LABELS={"mle":"Independent PCA-MLE","full":"Full Oracle","pca":"PCA Oracle"}
REPS=["#16607a","#bd543d","#448356","#785aa6","#a06b29"]


def save(fig,name):
    dest=ROOT/"figures"
    dest.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(dest/f"{name}.{ext}",dpi=180)
    plt.close(fig)


def layers(rows,phase,metric):
    return np.array([[row["assessment"][phase][m][metric] for row in rows] for m in COLORS])


def classification(rows):
    fig,axs=plt.subplots(1,2,layout="constrained",figsize=(10,4),sharey=True)
    minimum=min(layers(rows,s,"ari").min() for s in ("train","test"))
    for ax,phase in zip(axs,("train","test")):
        val=layers(rows,phase,"ari")
        reps=np.array([r["rep"] for r in rows])
        for j,(m,c) in enumerate(COLORS.items()):
            ax.plot(reps+.04*(j-1),val[j],"-o",label=LABELS[m],color=c,lw=1.6)
        ax.set(title="Training" if phase=="train" else "Independent test set",xlabel="Replicate",
               xticks=reps,ylim=(max(0.,min(.55,minimum-.04)),1.02))
    axs[0].set_ylabel("Four-class adjusted Rand index")
    axs[1].legend(loc="lower left",fontsize=8,frameon=False)
    save(fig,"ari")
    fig,axes=plt.subplots(2,3,figsize=(10,6.5),layout="constrained")
    for ax,(s,m) in zip(axes.flat,((s,m) for s in ("train","test") for m in COLORS)):
        counts=np.sum([r["assessment"][s][m]["confusion"] for r in rows],axis=0)
        v=np.divide(counts,counts.sum(1,keepdims=True),where=counts.sum(1,keepdims=True)>0,out=np.zeros((4,4)))
        a=ax.imshow(v,vmin=0,vmax=1,cmap="Blues")
        for i,j in np.ndindex(v.shape):
            ax.text(j,i,f"{counts[i,j]}",ha="center",va="center",color="white" if v[i,j]>.57 else "#18394c",fontsize=9)
        ax.set(title=f"{s.capitalize()} · {LABELS[m]}",xticks=range(4),yticks=range(4),
               xticklabels=range(1,5),yticklabels=range(1,5))
    axes[1,1].set_xlabel("MAP class")
    axes[0,0].set_ylabel("True class")
    axes[1,0].set_ylabel("True class")
    fig.colorbar(a,ax=axes,shrink=.8,label="Share of true-class row")
    save(fig,"confusion")


def covariances(rows,pilot):
    truth=fitted(rows[0]["truth"]).D
    target=fitted(rows[0]["target"]).D
    est=np.stack([fitted(row["aligned"]).D for row in rows])
    avg=est.mean(0)
    variability=est.std(0,ddof=1) if len(rows)>1 else np.zeros_like(avg)
    fixed=est[[r["rep"] for r in rows].index(pilot["representative_rep"])]
    lim=max(float(np.max(np.abs(a))) for a in (truth,target,est,variability))
    scale=Normalize(vmin=-lim,vmax=lim)
    matrices=[("covariance-rep01",((truth,"Full truth"),(target,"PCA target"),(fixed,"Replicate 1 MLE"))),
              ("covariance-pooled",((avg,"Mean MLE covariance"),(variability,"Elementwise sample SD")))]
    for filename,blocks in matrices:
        fig,axes=plt.subplots(len(blocks),4,figsize=(11,2.3*len(blocks)),layout="constrained")
        for (ds,title),axrow in zip(blocks,axes):
            for k,(ds_k,ax) in enumerate(zip(ds,axrow)):
                a=ax.imshow(ds_k,cmap="RdBu_r",norm=scale,interpolation="nearest")
                ax.set_title(f"Class {k+1}",fontsize=10)
                ax.set(xticks=[0,4,9],yticks=[0,4,9],xticklabels=[1,5,10],yticklabels=[1,5,10])
            axrow[0].set_ylabel(title)
        fig.colorbar(a,ax=axes,label="Covariance or SD on shared scale",shrink=.85)
        save(fig,filename)
    atomic_json(ROOT/"covariance-heatmap-aggregates.json",
                dict(mean=avg.tolist(),sd=variability.tolist(),vmin=-lim,vmax=lim))
    return est,truth,target


def compare_curves(rows,filename,x,y,truth,title,xlabel,ylabel,ticks=None):
    fig,axes=plt.subplots(2,2,sharex=True,sharey=True,figsize=(10,6),layout="constrained")
    for k,ax in enumerate(axes.flat):
        for j,line in enumerate(y[:,k]):
            ax.plot(x,line,color=REPS[j],alpha=.42,lw=1.0,label="Individual replicates" if j==0 else None)
        ax.plot(x,y[:,k].mean(0),color="#983b30",lw=2,label="MLE mean")
        ax.plot(x,truth[k],color="#152d37",lw=1.8,linestyle="--",label="Full truth")
        ax.set_title(f"Class {k+1}")
        if ticks is None:
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(6))
        else:
            ax.set_xticks(ticks)
    fig.suptitle(title)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    save(fig,filename)


def optimization(rows):
    fig,axes=plt.subplots(len(rows),3,figsize=(11,2.25*len(rows)),layout="constrained",squeeze=False)
    data={}
    for i,row in enumerate(rows):
        folder=ROOT/f"rep-{row['rep']:02d}"
        events=[json.loads(s) for s in (folder/"iterations.jsonl").read_text().splitlines()]
        cuts=[j for j,r in enumerate(events) if r["kind"]=="attempt_start"]
        trace=row["run"]
        # Keep the accepted states in the checkpoint even if the audit ran in a resumed process.
        moves=[(k,x) for k,results in (("PX",trace["starting"]),("Newton",trace["joint"]))
               for x in results["trajectory"]]
        init_event=read(folder/"checkpoint-initial.json")
        terminal_audit=row["likelihood"]["hermite"][-1]["ll"]
        series={"terminal_GH":terminal_audit,"initial_pi":init_event["pi"],
                "audit_attempts":len(cuts),"accepted":[]}
        for j,(k,v) in enumerate(moves,1):
            series["accepted"].append(dict(i=j,phase=k,likelihood=v["ll"],score=v["score"]["invariant"],
                                                    cov_change=v["cov_change"],elapsed=v["elapsed"]))
        data[row["rep"]]=series
        x=np.arange(1,len(moves)+1)
        for j,(label,key) in enumerate((("Proposal-rule log likelihood","likelihood"),("Invariant score","score"),
                                       ("Max. relative covariance move","cov_change"))):
            ax=axes[i,j]
            vals=[v[key] for v in series["accepted"]]
            if j:
                vals=np.maximum(vals,1e-12)
                ax.set_yscale("log")
            ax.plot(x,vals,"-o",ms=2.5,color="#16607a",lw=1.3)
            boundary=len(trace["starting"]["trajectory"])
            if 0<boundary<len(moves):
                ax.axvline(boundary+.5,lw=1,color="#983b30",ls="--")
            if j:
                ax.axhline(.005 if j==1 else .015,color=".6",lw=.7,ls=":")
            if i==0:
                ax.set_title(label,fontsize=10)
            if j==0:
                ax.set_ylabel(f"Replicate {row['rep']}")
            if i==len(rows)-1:
                ax.set_xlabel("Accepted update")
    atomic_json(ROOT/"optimization-series.json",data)
    save(fig,"optimization")


def main():
    pilot,rows=collect()
    if len(rows)!=len(pilot["replicates"]):
        raise SystemExit("All five fits are required for the prescribed figures.")
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":9,"font.size":9})
    classification(rows)
    est,truth,_=covariances(rows,pilot)
    compare_curves(rows,"eigenvalues",np.arange(1,11),np.linalg.eigvalsh(est)[...,::-1],
                   np.linalg.eigvalsh(truth)[...,::-1],"Covariance eigenvalues","Ordered eigenvalue","Variance",np.arange(1,11))
    compare_curves(rows,"harmonics",np.arange(1,6),np.diagonal(est,axis1=-2,axis2=-1).reshape(len(rows),4,5,2).mean(-1),
                   np.diagonal(truth,axis1=-2,axis2=-1).reshape(4,5,2).mean(-1),
                   "Harmonic pair variances","Harmonic index","Average variance of sine/cosine pair",np.arange(1,6))
    par=rows[0]["parameters"]
    for name,x,y,v,title,xlabel,ylabel in (
            ("longitudinal","lag","longitudinal_lag","true_longitudinal_lag","Latent covariance across visit lags","Lag","Covariance"),
            ("fixed-trajectories","time","fixed_trajectory","true_fixed_trajectory","Fixed-effect trajectories","Visit time","Fixed linear predictor")):
        compare_curves(rows,name,np.array(par[x]),np.array([r["parameters"][y] for r in rows]),
                       np.array(par[v]),title,xlabel,ylabel)
    optimization(rows)


if __name__=="__main__":
    main()
