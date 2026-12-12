"""Prespecified signed covariance and classification displays."""
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from adaptive_mcem import fitted
from report import collect
from run import ROOT,read

NAMES=("Independent PCA-MLE","Full Oracle","PCA Oracle")
COLORS=("#983b30","#16607a","#39865e")


def save(fig,name):
    folder=ROOT/"figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=180)
    plt.close(fig)


def matrix_figure(truth,target,estimate,all_estimates,labels,name,units):
    limit=max(float(np.max(abs(x))) for x in (truth,target,all_estimates))
    scale=Normalize(-limit,limit)
    fig,axes=plt.subplots(3,4,figsize=(10.8,7.6),layout="constrained")
    ticks=np.linspace(0,truth.shape[-1]-1,4,dtype=int)
    for row,(title,matrices) in enumerate(zip(labels,(truth,target,estimate))):
        for k,ax in enumerate(axes[row]):
            im=ax.imshow(matrices[k],norm=scale,cmap="RdBu_r",interpolation="nearest")
            if row==0:
                ax.set_title(f"Class {k+1}")
            if k==0:
                ax.set_ylabel(title)
            ax.set(xticks=ticks,xticklabels=ticks+1,yticks=ticks,yticklabels=ticks+1)
    fig.colorbar(im,ax=axes,shrink=.85,label=units)
    save(fig,name)


def main():
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    rows,pilot=collect()
    truth=fitted(rows[0]["truth"]).D
    target=fitted(rows[0]["target"]).D
    all_fit=np.array([fitted(r["aligned"]).D for r in rows])
    index=[r["rep"] for r in rows].index(pilot["representative_rep"])
    labels=("Full truth","Rank-4 truth","MLE, replicate 1")
    matrix_figure(truth,target,all_fit[index],all_fit,labels,"covariance","Covariance (signed)")
    Z=np.array(read(ROOT/"design.json")["Z"])
    matrix_figure(Z@truth@Z.T,Z@target@Z.T,Z@all_fit[index]@Z.T,Z@all_fit@Z.T,labels,
                  "longitudinal","Latent visit covariance (signed)")

    eig=np.linalg.eigvalsh(all_fit)[...,::-1]
    spectrum=np.linalg.eigvalsh(truth)[...,::-1]
    pca=np.linalg.eigvalsh(target)[...,::-1]
    x=np.arange(1,11)
    fig,axes=plt.subplots(2,2,sharex=True,sharey=True,figsize=(8,5.8),layout="constrained")
    for k,ax in enumerate(axes.flat):
        for j,line in enumerate(eig[:,k]):
            ax.plot(x,line,color="#983b30",alpha=.24,label="Individual MLEs" if j==0 else None)
        ax.plot(x,eig[:,k].mean(0),"-o",color=COLORS[0],markersize=2.5,label="MLE mean")
        ax.plot(x,spectrum[k],ls="--",color=COLORS[1],label="Full truth")
        ax.plot(x,pca[k],ls=":",color=COLORS[2],label="Rank-4 target")
        ax.set(title=f"Class {k+1}",xticks=x)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.supxlabel("Eigenvalue index")
    fig.supylabel("Variance")
    save(fig,"eigenvalues")

    methods=("mle","full","pca")
    fig,axes=plt.subplots(2,3,figsize=(9.5,6.3),layout="constrained")
    for i,s in enumerate(("train","test")):
        for j,m in enumerate(methods):
            ax=axes[i,j]
            count=np.sum([r["assessment"][s][m]["confusion"] for r in rows],axis=0)
            value=count/count.sum(1)[:,None]
            im=ax.imshow(value,vmin=0,vmax=1,cmap="Blues")
            for k,l in np.ndindex(4,4):
                ax.text(l,k,count[k,l],ha="center",va="center",color="white" if value[k,l]>.55 else "#17394b")
            ax.set(title=f"{s.capitalize()} · {NAMES[j]}",xticks=range(4),yticks=range(4),
                   xticklabels=range(1,5),yticklabels=range(1,5))
        axes[i,0].set_ylabel("True class")
    axes[1,1].set_xlabel("MAP class")
    fig.colorbar(im,ax=axes,label="Share of true-class row",shrink=.8)
    save(fig,"confusion")


if __name__=="__main__":
    main()
