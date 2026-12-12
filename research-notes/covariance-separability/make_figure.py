"""Plot the latent covariance contrasts and paired trajectory ARI."""
import matplotlib.pyplot as plt
import numpy as np

from run import LABELS, ROOT, config, read


def main():
    cfg=config()
    d=read(ROOT/"design.json")["scenarios"]
    fig,(left,right)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    palette=("#22577a","#8c3d27","#2c7655","#6c579b")
    for (key,x),c in zip(d.items(),palette):
        left.plot(np.r_[0,x["lag_grid"]],np.r_[0,x["latent_lag_diff"]],label=f"{key}  {LABELS[key]}",lw=1.8,color=c)
    left.axhline(0,color=".7",lw=.7)
    left.set(xlabel="Time lag (fraction of observation window)",ylabel="Group A minus B",title="Latent trajectory covariance contrast")
    left.legend(fontsize=7.5,frameon=False,loc="upper center",ncols=2)
    left.set_ylim(top=6.1)
    scores=[]
    for i,_ in enumerate(cfg["seeds"],1):
        folder=ROOT/f"rep-{i:02d}"
        recovered=[]
        for k in LABELS:
            data=read(folder/f"{k}.json")
            path=folder/f"{k}-full-recheck.json"
            full=read(path)["full"] if path.is_file() else data["full"]
            recovered.append((full["ari"],data["pca"]["ari"]))
        scores.append(recovered)
    scores=np.array(scores)
    for j,(name,clr) in enumerate((("Full Oracle","#22577a"),("PCA Oracle","#ab5431"))):
        loc=np.arange(4)+(j-.5)*.16
        for row in scores:
            right.plot(loc,row[:,j],color=clr,alpha=.28,lw=.75)
        right.plot(loc,scores[:,:,j].mean(0),"-o",color=clr,label=name,lw=2)
    right.set(xticks=np.arange(4),xticklabels=list(LABELS),xlabel="Covariance design",ylabel="Four-class ARI",
              title="Oracle classification from binary trajectories")
    right.legend(frameon=False,fontsize=8)
    for ax in (left,right):
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(ROOT/"separability.png",dpi=180)
    fig.savefig(ROOT/"separability.pdf")


if __name__=="__main__":
    main()
