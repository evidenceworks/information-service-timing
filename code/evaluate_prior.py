"""Evaluate both earlier-threshold variants from the recorded scores and thresholds."""
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from exchanges import mask
root=Path(__file__).resolve().parents[1]
tags=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']

@lru_cache(maxsize=4)
def bootstrap_weights(n):
    # The seed, block length and draw count are shared by all paired contrasts.
    rng=np.random.default_rng(74151)
    starts=rng.integers(0,n,(12000,(n+6)//7))
    ix=((starts[...,None]+np.arange(7))%n).reshape(12000,-1)[:,:n]
    w=np.zeros((12000,n),dtype=np.int16)
    np.add.at(w,(np.arange(12000)[:,None],ix),1)
    w.flags.writeable=False
    return w

for variant in ('default','roundtrip'):
    S=pd.read_csv(root/f'data/prior_{variant}_predictions.csv.gz',float_precision='round_trip',parse_dates=['quarter']).set_index('quarter')
    original=pd.read_csv(root/'data/relative_timing.csv.gz',float_precision='round_trip',parse_dates=['quarter']).set_index('quarter').loc[S.index]
    windows=pd.read_csv(root/f'reference/prior_{variant}_monthly.csv',float_precision='round_trip')
    assert len(S)==28204 and S.index.is_unique and np.allclose(S.loss,original.loss,atol=1e-9)
    rows=[];stats=[];out=root/'results';out.mkdir(exist_ok=True)
    for row in windows.itertuples(index=False):
        g=S[S.month==row.month];t=row.tag;v=g['r_'+t];p=v<=row.threshold;k=mask(g,'r_'+t,.7)
        assert np.array_equal(p,g['prior_'+t]) and np.array_equal(k,g['rank_'+t]),(variant,row.month,t)
        assert pd.Timestamp(row.train_end)<pd.Timestamp(row.cal_end)<g.index.min()
        rows.append(dict(month=row.month,tag=t,test_n=len(g),threshold=row.threshold,prior_kept=int(p.sum()),prior_mae=g.loss[p].mean(),prior_tail100=int((g.loss[p]>100).sum()),prior_cost15=np.where(p,g.loss,15).mean(),rank_kept=int(k.sum()),rank_mae=g.loss[k].mean(),rank_mask_disagreements=int((k!=original.loc[g.index,'k_'+t]).sum()),risk_max_abs_diff=np.max(abs(v-original.loc[g.index,'r_'+t])),prob_max_abs_diff=np.max(abs(g['p_'+t]-original.loc[g.index,'p_'+t]))))
    pd.DataFrame(rows).to_csv(out/f'prior_{variant}_monthly.csv',index=False)
    for t in tags:
        for policy in ['prior','rank','cost15']:
            keep=S[f'{policy}_{t}'].to_numpy() if policy!='cost15' else S[f'r_{t}'].to_numpy()<=15
            stats.append(dict(tag=t,policy=policy,n=len(S),kept=int(keep.sum()),coverage=keep.mean(),mae=S.loss[keep].mean(),tail100=int((S.loss[keep]>100).sum()),cost15=np.where(keep,S.loss,15).mean()))
    a=pd.DataFrame(stats);a.to_csv(out/f'prior_{variant}_levels.csv',index=False)
    # Paired exact denominator inference for calibrated policy. Coverage is not matched on test data.
    outrows=[]
    for policy in ['prior','rank','cost15']:
        for metric in ['retained_mae','cost15','coverage']:
            nums=[];dens=[]
            for t in tags:
                keep=S[f'{policy}_{t}'].to_numpy() if policy!='cost15' else S[f'r_{t}'].to_numpy()<=15
                if metric=='retained_mae':num=keep*S.loss;den=keep
                elif metric=='cost15':num=np.where(keep,S.loss,15);den=np.ones(len(S))
                else:num=keep;den=np.ones(len(S))
                nums.append(num);dens.append(den)
            frame=pd.DataFrame(np.column_stack(nums+dens),index=S.index)
            ar=frame.resample('D').sum().to_numpy()
            w=bootstrap_weights(len(ar))
            def get(a):
                A,B,C,D,E,F=np.moveaxis(a[...,:6]/a[...,6:],-1,0);return {'add_stale':A-C,'add_fresh':D-F,'interaction':A-C-D+F,'update_interaction':B-C-E+F,'local_refresh_vs_forecast':C-D}
            p=get(ar.sum(0));q=get(w@ar)
            for c,x in p.items():lo,hi=np.quantile(q[c],[.025,.975]);outrows.append(dict(policy=policy,metric=metric,contrast=c,point=x,lo7=lo,hi7=hi,reps=12000))
    pd.DataFrame(outrows).to_csv(out/f'prior_{variant}_contrasts.csv',index=False)
