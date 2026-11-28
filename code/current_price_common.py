"""Evaluate stored current-price models on the original factorial test cohort.

The models' original training sets and richer feature specifications differ from
those of the six-cell fixed-price comparison. Only the evaluation quarters and
monthly retention budgets are matched here. No estimator is fitted.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SEED=1192026
DRAWS=12000

def read(root,name):
    frame=pd.read_csv(root/'data'/(name+'.csv.gz'),float_precision='round_trip')
    frame['quarter']=pd.to_datetime(frame.quarter,utc=True)
    if not frame.quarter.is_unique:
        raise ValueError('Duplicate quarters: '+name)
    return frame.set_index('quarter').sort_index()

def run(root,out):
    scores=read(root,'relative_timing')
    scores=scores.loc[scores.index.year==2026]
    panel=read(root,'quarters').loc[scores.index]
    richer=read(root,'d10_i10_f10').loc[scores.index]
    if len(scores)!=28204 or scores.index.max()>=pd.Timestamp('2026-11-01',tz='UTC'):
        raise ValueError('Unexpected evaluation cohort')
    loss=(panel.price10-panel.final_price).abs()
    if loss.isna().any():raise ValueError('Unavailable current price or outcome')
    np.testing.assert_allclose(loss,richer.loss,rtol=0,atol=1e-10)
    masks={};rows=[]
    for model in ['path_all','path0','path1']:
        keep=pd.Series(False,index=scores.index)
        for month,keys in scores.groupby('month').groups.items():
            risk=richer.loc[keys,model]
            if risk.isna().any():raise ValueError('Unavailable risk score')
            ordered=risk.sort_index(ascending=False).sort_values(kind='stable')
            keep.loc[ordered.index[:round(.7*len(keys))]]=True
        if int(keep.sum())!=19743:raise ValueError('Unexpected retained count')
        masks[model]=keep
        rows.append(dict(model=model,n=len(scores),retained=int(keep.sum()),coverage=float(keep.mean()),mae=float(loss[keep].mean()),tail100=int(loss[keep].gt(100).sum())))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'current_price_common_cohort.csv',index=False)
    local=masks['path0'];augmented=masks['path1']
    daily=pd.DataFrame({'local_num':loss*local,'local_den':local.astype(int),'augmented_num':loss*augmented,'augmented_den':augmented.astype(int)}).resample('D').sum()
    ar=daily.to_numpy();n=len(ar);rng=np.random.default_rng(SEED);samples=[]
    for offset in range(0,DRAWS,1000):
        count=min(1000,DRAWS-offset)
        starts=rng.integers(n,size=(count,(n+6)//7))
        ix=((starts[:,:,None]+np.arange(7))%n).reshape(count,-1)[:,:n]
        sums=ar[ix].sum(axis=1)
        samples.append(sums[:,0]/sums[:,1]-sums[:,2]/sums[:,3])
    lo,hi=np.quantile(np.concatenate(samples),[.025,.975])
    point=float(loss[local].mean()-loss[augmented].mean())
    result=dict(contrast='matched_augmentation',n=len(scores),retained_local=int(local.sum()),retained_augmented=int(augmented.sum()),gain=point,lo=float(lo),hi=float(hi),reps=DRAWS,seed=SEED)
    pd.DataFrame([result]).to_csv(out/'current_price_contrasts.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame([result]).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.root,args.output or args.root/'results')
