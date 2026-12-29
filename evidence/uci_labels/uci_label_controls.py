"""Exploratory UCI label controls. Run with --repo pointing to xiaoland/essay."""
from pathlib import Path
from itertools import product
from importlib.metadata import version
import argparse
import csv
import hashlib
import json
import platform
import sys

import numpy as np
from sklearn.metrics import average_precision_score

SHA = "5939c39677bd063851120ccf0afcd5341f384454"
RESAMPLES = 1000
SEED = 42

def partitions(k):
    # Restricted growth strings enumerate each unordered partition once.
    for s in product(range(1,k+1),repeat=4):
        if max(s)==k and all(v<=1+max(s[:j],default=0) for j,v in enumerate(s)):
            yield s

def recode(y, current, mode):
    relation = ((y-current) % 4)+1
    if mode == "cyclic":
        code = np.where(y==0,0,relation)
        decoded = np.where(code==0,0,1+((current+code-2)%4))
        assert np.array_equal(decoded,y)
        return code
    if mode == "stay_switch":
        return np.where(y==0,0,np.where(y==current,1,2))
    return np.array([0,*mode],dtype=int)[y]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path("uci_label_outputs"))
    args = ap.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from scripts import formal_uci as fit, pilot_uci as uci, pilot_rees46 as cluster
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    csvfile = uci.download_data()
    data, check = uci.load_data(csvfile)
    data, exclusions = uci.exclude_cross_month_sessions(data)
    features = uci.prefix_features(data)
    audit = uci.audit_prefixes(data,features)
    splits, counts = uci.split_data(data,features,uci.next_category(data))
    x,y = splits["train"]
    xt,yt = splits["test"]
    y0 = yt==0
    sessions,groups = np.unique(data.loc[xt.index,"session_id"],return_inverse=True)
    n = len(sessions)
    assert n==6995 and y0.sum()==n and len(yt)==49379 and len(y)==83853
    scores = {}
    binary = fit.fit_model(x,(y==0).astype(int),None)
    scores["independent"] = binary.predict_proba(xt)[:,1]
    def score(v):
        return float(average_precision_score(y0,v))
    records = []
    bins = {}
    for k in (2,3,4):
        bins[k]=[]
        for mode in partitions(k):
            key = "".join(map(str,mode))
            bins[k].append(key)
    assert [len(bins[k]) for k in (2,3,4)]==[7,6,1]
    modes = [tuple(map(int,key)) for k in (4,3,2) for key in bins[k]]+["cyclic","stay_switch"]
    for mode in modes:
        key = mode if isinstance(mode,str) else "".join(map(str,mode))
        target = recode(y,x.category.to_numpy(),mode)
        assert np.array_equal(target==0,y==0)
        model = fit.fit_model(x,target,None)
        assert model.classes_[0]==0
        scores[key] = model.predict_proba(xt)[:,0]
        desc = key if isinstance(mode,str) else "|".join(
            "".join(str(j+1) for j,t in enumerate(mode) if t==g) for g in range(1,max(mode)+1))
        records.append(dict(key=key,groups=desc,total_classes=len(model.classes_),
            unified_AP=score(scores[key]),binary_AP=score(scores["independent"])))
        print(key,records[-1]["unified_AP"],"AP gap (pp)",100*(score(scores["independent"])-score(scores[key])),flush=True)
    prepared = {key:cluster.grouped_ap_inputs(y0,vec,groups) for key,vec in scores.items()}
    # First value is the estimate, followed by 1000 shared session draws.
    est = {key:np.empty(RESAMPLES+1) for key in scores}
    for key in scores:
        est[key][0]=score(scores[key])
        assert np.isclose(est[key][0],cluster.weighted_ap(prepared[key],np.ones(n,dtype=int)))
    rng=np.random.default_rng(SEED)
    for i in range(1,RESAMPLES+1):
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        for key in scores:
            est[key][i]=cluster.weighted_ap(prepared[key],w)
    def summary(vec):
        lo,hi=np.percentile(vec[1:],[2.5,97.5])
        return dict(delta_pp=float(vec[0]),low_pp=float(lo),high_pp=float(hi))
    gaps = {key:100*(est["independent"]-est[key]) for key in est if key!="independent"}
    for row in records:
        row.update(summary(gaps[row["key"]]))
    avg = {k:np.mean([gaps[key] for key in bins[k]],axis=0) for k in bins}
    contrast = {f"mean_gap_k{k}_vs_k{j}":summary(avg[k]-avg[j]) for k,j in ((4,3),(3,2),(4,2))}
    contrast.update({"cyclic_gap_minus_original_gap":summary(gaps["cyclic"]-gaps["1234"]),
                     "stay_switch_gap_minus_k2_mean_gap":summary(gaps["stay_switch"]-avg[2])})
    meta = dict(source_commit=SHA, dataset=uci.UCI_URL,
        csv_sha256=hashlib.sha256(csvfile.read_bytes()).hexdigest(),
        python=platform.python_version(),packages={k:version(k) for k in ["lightgbm","numpy","pandas","scikit-learn","scipy","pyarrow"]},
        train_params={**uci.MODEL_PARAMS,"class_weight":None}, features=uci.FEATURES, counts=check,
        exclusions=exclusions, audit=audit, splits=counts, resamples=RESAMPLES,seed=SEED,
        average_gap_by_k={k:summary(v) for k,v in avg.items()},contrasts=contrast,results=records)
    (out/"results.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    with (out/"scores.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        w=csv.DictWriter(stream,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    print(meta["average_gap_by_k"],contrast)

if __name__=="__main__":
    main()

