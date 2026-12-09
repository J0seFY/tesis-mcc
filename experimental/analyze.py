"""Stratified configuration bootstrap for paired dataset-level associations."""
import argparse
import csv
import json
from pathlib import Path

METRICS = ("fid","ms_ssim","lpips","sdqm","sadge","olip")


def holm(p):
    import numpy as np
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1,np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p),0,-1)))
    return adjusted


def associations(values, family, ranked):
    import numpy as np
    from scipy.stats import rankdata
    residuals = np.empty_like(values)
    for label in np.unique(family):
        idx = family == label
        block = values[idx]
        # Empirical conditional PSR = (2 * midrank - n - 1) / n.
        residuals[idx] = ((2*rankdata(block,axis=0)-len(block)-1)/len(block)
                          if ranked else block-block.mean(axis=0))
    x,y = residuals[:,:-1], residuals[:,-1]
    return (x.T @ y) / np.sqrt((x*x).sum(axis=0) * (y@y))


def analyze(rows, outcome, directions, seed, aggregate=False):
    import numpy as np
    rng = np.random.default_rng(seed)
    clusters = {}
    for row in rows:
        vector = [float(row[k])*directions[k] for k in METRICS] + [float(row[outcome])]
        if not np.isfinite(vector).all():
            raise ValueError("Medida no finita")
        clusters.setdefault(row["configuration"],[]).append(vector)
    names = sorted(clusters)
    blocks = [np.array(clusters[k]) for k in names]
    if aggregate:
        blocks = [b.mean(axis=0,keepdims=True) for b in blocks]
    families = np.array([k.split("-")[0] for k in names])
    def estimate(indices):
        data = np.concatenate([blocks[i] for i in indices])
        groups = np.repeat(families[indices],[len(blocks[i]) for i in indices])
        spearman = associations(data,groups,True)
        pearson = associations(data,groups,False)
        deltas = (spearman[:3,None]-spearman[None,3:]).ravel()
        return np.concatenate([spearman,pearson,deltas])
    point = estimate(np.arange(len(blocks)))
    strata = [np.flatnonzero(families == f) for f in np.unique(families)]
    reps = np.stack([estimate(np.concatenate([rng.choice(s,len(s)) for s in strata])) for _ in range(9999)])
    if not np.isfinite(reps).all() or not np.isfinite(point).all():
        raise ValueError("Correlación indefinida por varianza nula; revisar antes de inferir")
    limits = np.quantile(reps,[.025,.975],axis=0)
    p = (1+(np.abs(reps-point)>=np.abs(point)).sum(axis=0))/(1+len(reps))
    adj = np.concatenate([holm(p[:6]),holm(p[6:12]),holm(p[12:])])
    keys = [f"{m}.{k}" for m in ("spearman","pearson") for k in METRICS]
    keys += [f"{a}-{b}" for a in METRICS[:3] for b in METRICS[3:]]
    return {k:dict(estimate=float(point[i]),ci95=limits[:,i].tolist(),p=float(p[i]),
                   p_holm=float(adj[i])) for i,k in enumerate(keys)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign","table","policy","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--seed",type=int,required=True)
    args = parser.parse_args()
    campaign = {r["dataset_id"]:r for r in json.loads(args.campaign.read_text()) if r["stage"]=="definitive"}
    with args.table.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=42 or {r["dataset_id"] for r in rows}!=set(campaign):
        raise ValueError("Se requieren las 42 unidades definitivas")
    for r in rows:
        r["configuration"]=campaign[r["dataset_id"]]["configuration"]
    policy=json.loads(args.policy.read_text())
    signs=policy["directions"]
    if set(signs)!=set(METRICS) or not all(v in (-1,1) for v in signs.values()):
        raise ValueError("Orientaciones incompletas")
    kept=[r for r in rows if r["consistency"] not in policy["exclude_states"]]
    report={}
    for name,subset,outcome,avg in [("principal",rows,"map50_95",False),("configurations",rows,"map50_95",True),
                                     ("consistency",kept,"map50_95",False),("secondary",rows,"map50",False)]:
        report[name]=analyze(subset,outcome,signs,args.seed,avg)
    report["applicable"]={m:report["principal"]["spearman."+m]["estimate"]>=.5
        and report["principal"]["spearman."+m]["p_holm"]<.05 for m in METRICS}
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
