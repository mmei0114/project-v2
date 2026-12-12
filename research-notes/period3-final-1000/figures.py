"""Visual summaries for the formal Monte Carlo archive."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

from summarize import ROOT, METHODS, PHASES, read

COLORS=("#334f74","#3b8a80","#cc792e","#906693")
CMAP=LinearSegmentedColormap.from_list("covariance",["#98183c","white","#175586"],N=257)


def save(fig,name):
    for suffix in ("png","pdf"):
        fig.savefig(ROOT/"figures"/f"{name}.{suffix}",dpi=150)
    plt.close(fig)


def panel(shape,name,chart,size=(10,6)):
    fig,axs=plt.subplots(*shape,figsize=size,layout="constrained",squeeze=False)
    chart(axs)
    save(fig,name)


def plot(rows,s):
    truth=read(ROOT/"truth/design.json")
    D0=np.asarray(truth["D"])[[0,1,0,1]]
    DP=np.asarray(truth["target_D"])[[0,1,0,1]]
    D=np.asarray([r["estimated_D"] for r in rows])
    center=D.mean(0)
    sd=D.std(0,ddof=1) if len(D)>1 else D[0]*0
    Z=np.asarray(truth["Z"])

    def get(p,m,k):
        return np.asarray([r["assessment"][p][m][k] if m not in ("full","pca") or
                           r["oracle_precision"][p][m] else np.nan for r in rows])

    def hist(ax,v,title):
        ax.hist(np.asarray(v)[np.isfinite(v)],bins=26,color=COLORS[0])
        ax.set_title(title)

    def ari(ax):
        for i,p in enumerate(PHASES):
            for j,m in enumerate(METHODS):
                hist(ax[i,j],get(p,m,"ari"),f"{p.capitalize()} · {m}")
    panel((2,4),"ari-distributions",ari,(12,6))
    test={m:get("test",m,"ari") for m in METHODS}

    def paired(ax):
        pairs=(("full","pca"),("pca","mle"))
        for j,(a,b) in enumerate(pairs):
            ax[0,j].scatter(test[a],test[b],s=6,alpha=.32,color=COLORS[j])
            ax[0,j].plot([0,1],[0,1],c=".5",lw=1)
            ax[0,j].set(xlabel=a,ylabel=b)
            hist(ax[1,j],test[a]-test[b],f"{a} minus {b}")
    panel((2,2),"oracle-paired-ari",paired)

    def recovery(ax):
        for a,k in zip(ax.flat,("full_relative","pca_relative","nonzero_contrast_error","beta_rmse","pi_rmse","projection")):
            hist(a,[r["recovery"][k] for r in rows],k)
    panel((2,3),"recovery-distributions",recovery)

    def heatmaps(blocks,name):
        fig,axs=plt.subplots(len(blocks),4,figsize=(9,2.2*len(blocks)),layout="constrained",squeeze=False)
        limit=max(np.abs(a).max() for _,a in blocks)
        norm=Normalize(-limit,limit)
        for i,(label,a) in enumerate(blocks):
            for j,mat in enumerate(a):
                ax=axs[i,j]
                im=ax.imshow(mat,cmap=CMAP,norm=norm,interpolation="nearest")
                if i==0:
                    ax.set_title(f"Class {j+1}")
                if j==0:
                    ax.set_ylabel(label)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.colorbar(im,ax=axs,shrink=.8)
        save(fig,name)

    heatmaps([("Truth",D0),("Rank-4 target",DP),("Aligned mean",center),("Bias",center-D0),("SD",sd)],"coefficient-covariances")
    heatmaps([(label,Z@a@Z.T) for label,a in (("Truth",D0),("Rank-4 target",DP),("Aligned mean",center))],"visit-covariances")
    ordered=np.argsort(test["mle"],kind="stable")
    ids=np.unique(np.round((len(rows)-1)*np.array([.05,.25,.50,.75,.95])).astype(int))
    heatmaps([(f'ARI p{100*i/max(1,len(rows)-1):.0f}, rep {rows[ordered[i]]["meta"]["rep"]}',D[ordered[i]]) for i in ids],
             "representative-fits")

    def curves(ax):
        for k in range(4):
            col=COLORS[k]
            sub=s["all"]["subdiagonal"]
            ax[0,0].plot(sub["truth"][k],"--",c=col,lw=1)
            ax[0,0].plot(sub["mean"][k],c=col,label=f"Class {k+1}")
            q=np.asarray(sub["predictive_quantiles"])
            ax[0,0].fill_between(np.arange(10),q[0,k],q[1,k],color=col,alpha=.08)
            eig=np.linalg.eigvalsh(D[:,k])[:,::-1]
            ax[0,1].plot(np.linalg.eigvalsh(D0[k])[::-1],"--",c=col,lw=1)
            ax[0,1].plot(eig.mean(0),c=col)
        ax[0,0].set(title="Subdiagonal means and 95% across-case range",xlabel="Lag")
        ax[0,0].legend()
        ax[0,1].set(title="True and mean fitted spectra",xlabel="Eigenvalue index")
    panel((1,2),"pattern-and-spectrum",curves,(10,4))

    def predictions(ax):
        for j,m in enumerate(METHODS):
            cf=np.array(s["all"]["classification"]["test"][m]["confusion"])
            z=cf/np.maximum(1,cf.sum(1,keepdims=True))
            ax[0,j].imshow(z,cmap="Blues",vmin=0,vmax=1)
            for (u,v),n in np.ndenumerate(cf):
                ax[0,j].text(v,u,str(n),ha="center",va="center",color="white" if z[u,v]>.55 else ".1")
            ax[0,j].set_title(m)
            recalls=[[r["assessment"]["test"][m]["recall"][k] for r in rows
                       if m not in ("full","pca") or r["oracle_precision"]["test"][m]] for k in range(4)]
            if recalls[0]:
                ax[1,j].boxplot(recalls)
            ax[1,j].set_ylim(0,1.03)
    panel((2,4),"confusion-and-recall",predictions,(12,6))

    def diagnosis(ax):
        ax[0,0].scatter([r["recovery"]["full_relative"] for r in rows],test["mle"],s=7,alpha=.35)
        ax[0,0].set(xlabel="Full covariance relative error",ylabel="Held-out MLE ARI")
        counts=s["certificate_failures"]
        ax[0,1].barh(["Certified",*counts],[s["certification"]["count"],*counts.values()])
        ax[0,1].set_title("Endpoint checks")
        hist(ax[1,0],[r["status"]["fit_seconds"]/60 for r in rows],"MLE minutes")
        hist(ax[1,1],[r["status"]["peak_rss"]/2**30 for r in rows],"Peak GiB")
    panel((2,2),"certification-and-cost",diagnosis)

    def cumulative(ax):
        for m,color in zip(METHODS,COLORS):
            v=test[m]
            v=v[np.isfinite(v)]
            n=np.arange(1,len(v)+1)
            if len(n):
                avg=np.cumsum(v)/n
                var=(np.cumsum(v*v)-n*avg*avg)/np.maximum(1,n-1)
                ax[0,0].plot(n,avg,label=m,color=color)
                ax[0,1].plot(n[1:],np.sqrt(np.maximum(var[1:],0)/n[1:]),color=color)
        ax[0,0].legend()
        ax[0,0].set(title="Cumulative ARI mean",xlabel="Replication order")
        ax[0,1].set(title="Cumulative MCSE",xlabel="Replication order")
    panel((1,2),"cumulative-monte-carlo",cumulative,(10,4))

    benchmark=ROOT/"benchmark/selection.json"
    if benchmark.exists():
        def through(ax):
            z=read(benchmark)["measured"]
            ax[0,0].bar([str(v["workers"]) for v in z],[v["throughput"] for v in z],color=COLORS[0])
            ax[0,0].set(xlabel="Worker count",ylabel="Complete replications/hour")
        panel((1,1),"parallel-benchmark",through,(7,4))
