"""Use the previous figure layouts and a shared scale across Period-3/4/5."""
import numpy as np

from report import LABEL, SCENARIOS, collect, old_report
from run import METHODS, OLD, PARENT, ROOT, module, settings

parent = module("previous_toeplitz_figures",PARENT/"figures.py")
parent.SCENARIOS, parent.LABEL, parent.ROOT = SCENARIOS,LABEL,ROOT


def main():
    plan,*_ = settings()
    studies = {s:collect(plan,s) for s in SCENARIOS}
    for s in SCENARIOS[1:]:
        (studies[s]["path"]/"figures").mkdir(exist_ok=True)
    (ROOT/"figures").mkdir(exist_ok=True)
    limits = parent.plot_families(studies)
    for s in SCENARIOS[1:]:
        study = studies[s]
        folder = study["path"]/"figures"
        parent.parent.ROOT = study["path"]
        fits = np.stack([r["D"] for r in study["rows"]])
        plot = parent.parent.diagnostic_curves
        args = (study["truth"],study["target"],fits,fits.mean(0))
        plot(*args,"spectrum",lambda d:np.linalg.eigvalsh(d)[::-1].clip(0),"Covariance eigenvalue")
        plot(*args,"subdiagonal",old_report.subdiags,"Mean covariance",baseline=True)
        parent.parent.marginal_panel(study["design"])
        parent.confusion(folder,study["rows"],"confusion",f"{LABEL[s]} · pooled counts")
        for row in study["rows"]:
            i = row["rep"]
            parent.confusion(folder,[row],f"confusion-rep{i:02d}",f"{LABEL[s]} · replicate {i}")
            fit = fits[i-1:i]
            rep_args = (study["truth"],study["target"],fit,fit[0])
            plot(*rep_args,f"spectrum-rep{i:02d}",lambda d:np.linalg.eigvalsh(d)[::-1].clip(0),"Covariance eigenvalue")
            plot(*rep_args,f"subdiagonal-rep{i:02d}",old_report.subdiags,"Mean covariance",baseline=True)
    parent.compare(studies,limits["covariance"])


if __name__=="__main__":
    main()
