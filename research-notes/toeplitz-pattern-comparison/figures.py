"""Make aligned, shared-scale figures for the Toeplitz experiment."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

from report import LABEL, SCENARIOS, collect, old_report
from run import METHODS, OLD, ROOT, module, settings

# The original curve and marginal renderers use the same matrix and design inputs.
LABELS = LABEL
parent = module("original_toeplitz_figures", OLD/"figures.py")
cmap = LinearSegmentedColormap.from_list("signed_covariance", ["#921D36","#FFFFFF","#185589"], N=257)


def save(fig,folder,name):
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=150)
    plt.close(fig)


def heatmaps(folder,name,values,labels,columns,title,lim,grid=None):
    fig,axes = plt.subplots(len(labels),len(columns),figsize=(2.35*len(columns)+.7,2.28*len(labels)+.4),
                            squeeze=False,layout="constrained")
    q = values[0][0].shape[0]
    if grid is None:
        left,right = .5,q+.5
        ticks = [1,q]
    else:
        half = (grid[1]-grid[0])/2
        left,right = grid[0]-half,grid[-1]+half
        ticks = [grid[0],.5,grid[-1]]
    for i, (row,axes_row) in enumerate(zip(values,axes)):
        for j,(d,ax) in enumerate(zip(row,axes_row)):
            img = ax.imshow(d,cmap=cmap,norm=Normalize(-lim,lim),extent=(left,right,right,left),interpolation="nearest")
            ax.set_xticks(ticks if i == len(labels)-1 else [])
            ax.set_yticks(ticks if j == 0 else [])
            if i == 0:
                ax.set_title(columns[j],fontsize=10)
            if j == 0:
                ax.set_ylabel(labels[i],fontsize=10)
    fig.suptitle(title)
    fig.colorbar(img,ax=axes,shrink=.84,pad=.02)
    save(fig,folder,name)


def confusion(folder,rows,name,title):
    fig,axes = plt.subplots(2,4,figsize=(11.5,5.8),layout="constrained")
    for i,phase in enumerate(("train","test")):
        for j,method in enumerate(METHODS):
            ax=axes[i,j]
            n=np.sum([r["assessment"][phase][method]["confusion"] for r in rows],axis=0)
            sums=n.sum(1,keepdims=True)
            frac=np.divide(n,sums,out=np.zeros_like(n,dtype=float),where=sums>0)
            img=ax.imshow(frac,cmap="Blues",vmin=0,vmax=1)
            for (y,x),c in np.ndenumerate(n):
                ax.text(x,y,str(c),ha="center",va="center",color="white" if frac[y,x]>.55 else ".15")
            ax.set_xticks(range(4),range(1,5))
            ax.set_yticks(range(4),range(1,5))
            if j==0:
                ax.set_ylabel(f"{phase.title()} true class")
            if i==0:
                ax.set_title(LABEL[method],fontsize=9)
    fig.suptitle(title)
    fig.supxlabel("Predicted class")
    fig.colorbar(img,ax=axes,shrink=.78,label="Within-class fraction")
    save(fig,folder,name)


def contrasts(d):
    pairs=((0,1),(0,3),(2,1),(2,3),(0,2),(1,3))
    return np.stack([d[i]-d[j] for i,j in pairs])


def plot_families(studies):
    groups = [f"Class {i}" for i in range(1,5)]
    families = {
        "covariance":("Coefficient covariance",lambda d,z:d,groups),
        "correlation":("Coefficient correlation",lambda d,z:parent.correlations(d),groups),
        "difference":("Class covariance contrasts",lambda d,z:contrasts(d),["1 − 2","1 − 4","3 − 2","3 − 4","1 − 3","2 − 4"]),
        "longitudinal":("Visit covariance ZDZᵀ",lambda d,z:z@d@z.T,groups),
    }
    limits = {}
    for name,(title,trans,columns) in families.items():
        matrices={}
        for key,s in studies.items():
            indiv=np.stack([r["D"] for r in s["rows"]])
            Z=np.array(s["design"]["Z"])
            matrices[key]=[trans(d,Z) for d in [s["truth"],s["target"],indiv.mean(0),*indiv]]
        lim=1.0 if name=="correlation" else max(np.abs(x).max() for x in matrices.values())
        limits[name]=float(lim)
        for key in SCENARIOS[1:]:
            s=studies[key]
            truth,target,average,*individual=matrices[key]
            folder=s["path"]/"figures"
            grid=s["design"]["visit_time"] if name=="longitudinal" else None
            for i,d in enumerate([average,*individual]):
                fit_label="Aligned matrix mean" if i==0 else f"Fit {i}"
                if name=="correlation" and i==0:
                    fit_label="Correlation of matrix mean"
                file=name if i==0 else f"{name}-rep{i:02d}"
                heatmaps(folder,file,[truth,target,d],["Full truth","Rank-4 target",fit_label],columns,
                         f"{LABEL[key]} · {title}",lim,grid)
    return limits


def compare(studies,limit):
    path=ROOT/"figures"
    fig=plt.figure(figsize=(12,10),layout="constrained")
    grid=fig.add_gridspec(4,6,height_ratios=[1,1,1,1.25])
    for j,(key,s) in enumerate(studies.items()):
        estimate=np.stack([r["D"] for r in s["rows"]]).mean(0)
        for i,(tag,d) in enumerate((("Truth",s["truth"]),("Rank-4",s["target"]),("MLE mean",estimate))):
            for group in range(2):
                ax=fig.add_subplot(grid[i,2*j+group])
                value=(d[group]+d[group+2])/2
                im=ax.imshow(value,cmap=cmap,norm=Normalize(-limit,limit),interpolation="nearest")
                ax.set(xticks=[],yticks=[])
                if i==0:
                    ax.set_title(f"{LABEL[key]}\nCovariance {'AB'[group]}" if group==0 else "Covariance B",fontsize=10)
                if j==0 and group==0:
                    ax.set_ylabel(tag)
    heat_axes=fig.axes.copy()
    bottom=fig.add_subplot(grid[3,:])
    x=np.arange(3)
    colors=("#465F80","#D18C50","#35867D","#8F698C")
    for j,method in enumerate(METHODS):
        point=x+(j-1.5)*.16
        values=np.array([[r["assessment"]["test"][method]["ari"] for r in s["rows"]] for s in studies.values()])
        bottom.errorbar(point,values.mean(1),yerr=values.std(1,ddof=1),fmt="o",capsize=3,
                        color=colors[j],label=LABEL[method])
        bottom.scatter(point[:,None]+np.array([-.025,0,.025]),values,c=colors[j],s=15,alpha=.65)
    bottom.set(xticks=x,xticklabels=[LABEL[k] for k in studies],ylabel="Held-out ARI")
    bottom.axhline(0,color=".55",lw=.6)
    bottom.grid(axis="y",alpha=.2)
    bottom.legend(ncol=4,loc="lower center",fontsize=8)
    fig.suptitle("Toeplitz coefficient covariance and held-out classification")
    fig.colorbar(im,ax=heat_axes,shrink=.65,label="Coefficient covariance")
    save(fig,path,"comparison")


def main():
    plan,*_=settings()
    studies={s:collect(plan,s) for s in SCENARIOS}
    for s in studies.values():
        if s["path"].name != plan["original"].split("/")[-1]:
            (s["path"]/"figures").mkdir(exist_ok=True)
    (ROOT/"figures").mkdir(exist_ok=True)
    limits=plot_families(studies)
    for key in SCENARIOS[1:]:
        s=studies[key]
        folder=s["path"]/"figures"
        parent.ROOT=s["path"]
        estimates=np.stack([r["D"] for r in s["rows"]])
        common=(s["truth"],s["target"],estimates,estimates.mean(0))
        parent.diagnostic_curves(*common,"spectrum",lambda d:np.linalg.eigvalsh(d)[::-1].clip(0),"Covariance eigenvalue")
        parent.diagnostic_curves(*common,"subdiagonal",old_report.subdiags,"Mean covariance",baseline=True)
        parent.marginal_panel(s["design"])
        confusion(folder,s["rows"],"confusion",f"{LABEL[key]} · pooled counts")
        for r in s["rows"]:
            confusion(folder,[r],f"confusion-rep{r['rep']:02d}",f"{LABEL[key]} · replicate {r['rep']}")
    compare(studies,limits["covariance"])


if __name__=="__main__":
    main()
