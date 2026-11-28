"""Evaluate stored physical probability predictions and price selections."""
from pathlib import Path
import numpy as np
import pandas as pd
from exchanges import blocks
root=Path(__file__).resolve().parents[1]
P=pd.read_csv(root/'data/physical_scores.csv.gz',parse_dates=['quarter']).set_index('quarter')
summ=[];strata=[]
for (year,h),g in P.groupby([P.index.year,'deadline']):
    for method in ['level','trajectory','official','joint','p_raw']:
        a=(g.trajectory-g.short)**2;b=(g[method]-g.short)**2
        lo,hi=blocks(pd.DataFrame({'d':a-b,'n':1},index=g.index),reps=1600)
        k=g['keep_'+method]
        delta=(g.keep_trajectory.astype(int)-k.astype(int))*g.loss
        l2,h2=blocks(pd.DataFrame({'d':delta,'n':g.keep_trajectory},index=g.index),reps=1600)
        summ.append(dict(year=year,deadline=h,method=method,n=len(g),brier=b.mean(),gain_vs_path=(a-b).mean(),lo=lo,hi=hi,accepted=k.sum(),accepted_mae=g.loss[k].mean(),selection_gain=delta.sum()/k.sum(),selection_lo=l2,selection_hi=h2))
    # Disagreement between forecast-only and telemetry-only probability uses only current features.
    for label,cond in [('agreement',(g.trajectory>=.5)==(g.official>=.5)),('disagreement',(g.trajectory>=.5)!=(g.official>=.5))]:
        s=g[cond];err0=(s.trajectory-s.short)**2;err1=(s.joint-s.short)**2
        strata.append(dict(year=year,deadline=h,group=label,n=len(s),base_brier=err0.mean(),joint_brier=err1.mean(),physical_gain=(err0-err1).mean(),mean_loss=s.loss.mean()))
pd.DataFrame(summ).to_csv(root/'results/physical_scores.csv',index=False)
pd.DataFrame(strata).to_csv(root/'results/physical_disagreement.csv',index=False)
