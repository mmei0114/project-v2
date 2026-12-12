"""Fit K-means only to the archived training trajectories."""
import sys
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans

from common import CONF, npz, read, source, task_path, write
from study import alignment, class_metrics


def run(job):
    folder=task_path(job)
    start=perf_counter()
    with np.load(source(job["rep"])/"predictions.npz") as d:
        train, test=(d[f"{p}_response"] for p in ("train","test"))
        k=KMeans(n_clusters=4, n_init=read(CONF)["kmeans_n_init"], random_state=job["seeds"]["init"])
        k.fit(train)
        a,b=(np.eye(4)[k.predict(x)] for x in (train,test))
        perm=alignment(d["train_y"],a)
        metrics={s:class_metrics(d[f"{s}_y"],p,perm) for s,p in (("train",a),("test",b))}
    for m in metrics.values():
        m.pop("brier")
    npz(folder/"prediction.npz",centers=k.cluster_centers_,train=a[:,perm].argmax(1),test=b[:,perm].argmax(1))
    original=read(source(job["rep"])/"evaluation.json")["assessment"]
    write(folder/"result.json",dict(metrics=metrics,alignment=perm.tolist(),inertia=k.inertia_,
          paired_ari={p:metrics[p]["ari"]-original[p]["mle"]["ari"] for p in metrics},seconds=perf_counter()-start))


if __name__=="__main__":
    run(read(sys.argv[1]))
