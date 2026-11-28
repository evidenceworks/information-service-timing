"""Independent model regeneration and paired evaluation of the matched price tasks.

Reads only the supplied panel, predictions and calibration thresholds. Does not
import the source fitting or evaluation modules. Writes to a separate directory.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=Path(sys.argv[1]);OUT=Path(sys.argv[2]);OUT.mkdir(parents=True,exist_ok=True)
TAGS=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
CONTRASTS={'add_old':[1,0,-1,0,0,0],'add_current':[0,0,0,1,0,-1],
'interaction':[1,0,-1,-1,0,1],'update_old':[0,1,-1,0,0,0],
'update_current':[0,0,0,0,1,-1],'update_interaction':[0,1,-1,0,-1,1],
'refresh_alone':[1,0,0,-1,0,0],'refresh_vs_augmentation':[0,0,1,-1,0,0]}
EXT=ROOT/'extensions/current_reference'
archive=pd.read_csv(EXT/'data/matched_target_predictions_2026.csv.gz',float_precision='round_trip',parse_dates=['quarter']).set_index('quarter')
thresholds=pd.read_csv(EXT/'data/thresholds.csv',float_precision='round_trip')
DAYS=pd.date_range('2026-01-01','2026-10-31',tz='UTC',freq='D')


def fit(parser):
    readargs={} if parser=='default' else {'float_precision':'round_trip'}
    d=pd.read_csv(ROOT/'data/quarters.csv.gz',**readargs)
    d['quarter']=pd.to_datetime(d.quarter,utc=True);d=d.set_index('quarter').sort_index()
    for t in (8,10):
        d[f'loss{t}']=(d[f'price{t}']-d.final_price).abs()
        d[f'abs{t}']=d[f'price{t}'].abs()
        for c in ('si','ace','momentum'): d[f'X{c}{t}']=np.arcsinh(d[f'{c}{t}']/50.)
        p=np.clip(d[f'short{t}'],.001,.999);d[f'logit{t}']=np.log(p/(1-p))
    needed=['final_si','loss8','loss10','abs8','abs10','gap8','range8','gap10','range10']+[f'X{c}{t}' for t in (8,10) for c in ('si','momentum','ace')]+['logit8','logit10']
    d=d.loc[np.isfinite(d[needed]).all(axis=1)].copy()
    assert d.index.is_unique and d.state8.eq('valid').all() and d.state10.eq('valid').all()
    assert d.final_status.eq('validated').all()
    counts=[];pieces=[];throws=[];scorechecks=[]
    for month in pd.date_range('2026-01-01','2026-10-01',freq='MS',tz='UTC'):
        m=month.strftime('%Y-%m');cut=month-pd.DateOffset(months=1)
        tr=d.loc[(d.index>=cut-pd.Timedelta(days=180))&(d.index<cut-pd.Timedelta(days=30))]
        ca=d.loc[(d.index>=cut-pd.Timedelta(days=30))&(d.index<cut)]
        te=d.loc[(d.index>=month)&(d.index<month+pd.DateOffset(months=1))]
        assert max(tr.index)<min(ca.index) and max(ca.index)<cut and min(te.index)>=month
        counts.append(dict(month=m,train_n=len(tr),cal_n=len(ca),test_n=len(te),train_keys_sha256=hashlib.sha256(tr.index.asi8.tobytes()).hexdigest(),cal_keys_sha256=hashlib.sha256(ca.index.asi8.tobytes()).hexdigest(),maturity_days=float((min(te.index)-max(ca.index)).total_seconds()/86400)))
        p=te[['loss8','loss10']].copy();p['month']=m
        for t in (8,10):
            for tag in TAGS:
                h,k=map(int,tag[1:].split('f'))
                names=[f'X{c}{h}' for c in ('si','momentum','ace')]
                if k: names.append(f'logit{k}')
                names.extend([f'gap{t}',f'range{t}',f'abs{t}'])
                est=HistGradientBoostingRegressor(learning_rate=.06,max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,early_stopping=False,random_state=2511)
                est.fit(tr[names],tr[f'loss{t}'])
                pred=est.predict(te[names]);calpred=est.predict(ca[names]);threshold=float(np.quantile(calpred,.7))
                p[f'r{t}_{tag}']=pred
                ordering=pd.DataFrame({'risk':pred,'quarter':te.index}).sort_values(['risk','quarter'],ascending=[True,False],kind='stable').index.to_numpy()
                keep=np.zeros(len(te),dtype=bool);keep[ordering[:round(.7*len(te))]]=True
                p[f'rank{t}_{tag}']=keep;p[f'prior{t}_{tag}']=pred<=threshold;p[f'risk15{t}_{tag}']=pred<=15
                throws.append(dict(month=m,target=t,tag=tag,prior_threshold=threshold))
                a=archive.loc[te.index,f'r{t}_{tag}'].to_numpy()
                oldth=thresholds.loc[(thresholds.month==m)&(thresholds.target==t)&(thresholds.tag==tag),'prior_threshold'].iloc[0]
                scorechecks.append(dict(parser=parser,month=m,target=t,tag=tag,max_score_difference=float(abs(pred-a).max()),max_threshold_difference=abs(threshold-oldth),rank_mask_differences=int((keep!=archive.loc[te.index,f'rank{t}_{tag}'].to_numpy()).sum()),prior_mask_differences=int(((pred<=threshold)!=archive.loc[te.index,f'prior{t}_{tag}'].to_numpy()).sum()),risk15_mask_differences=int(((pred<=15)!=archive.loc[te.index,f'risk15{t}_{tag}'].to_numpy()).sum())))
        pieces.append(p)
    allp=pd.concat(pieces).sort_index();assert allp.index.equals(archive.index)
    assert len(allp)==28202
    pd.DataFrame(counts).to_csv(OUT/f'{parser}_training_windows.csv',index=False)
    pd.DataFrame(throws).to_csv(OUT/f'{parser}_thresholds.csv',index=False)
    pd.DataFrame(scorechecks).to_csv(OUT/f'{parser}_individual_score_comparison.csv',index=False)
    allp.to_csv(OUT/f'{parser}_matched_predictions.csv.gz',compression={'method':'gzip','mtime':0})
    return allp,pd.DataFrame(scorechecks),pd.DataFrame(counts)


def summarize(p,parser):
    levels=[];records=[];monthly=[]
    for policy in ('rank','prior','risk15'):
        for t in (8,10):
            loss=p[f'loss{t}'].to_numpy()
            for tag in TAGS:
                keep=p[f'{policy}{t}_{tag}'].to_numpy()
                levels.append(dict(parser=parser,target=t,policy=policy,tag=tag,n=len(p),retained=int(keep.sum()),coverage=float(keep.mean()),mae=float(loss[keep].mean()),cost15=float(np.where(keep,loss,15).mean()),tail100=int((loss[keep]>100).sum())))
    # Independent direct sampled-day summation. Reuse draws across every cell.
    for kind,block,seed in [('7day',7,260112),('14day',14,260114),('month',None,260110)]:
        rng=np.random.default_rng(seed)
        if block:
            ix=(rng.integers(0,len(DAYS),(12000,(len(DAYS)+block-1)//block))[:,:,None]+np.arange(block)[None,None,:])%len(DAYS)
            ix=ix.reshape(12000,-1)[:,:len(DAYS)]
        else:ix=rng.integers(0,10,(12000,10))
        for policy in ('rank','prior','risk15'):
            for metric in ('mae','cost15','coverage'):
                pts={};bs={}
                for t in (8,10):
                    cells=[];loss=p[f'loss{t}'].to_numpy()
                    for tag in TAGS:
                        keep=p[f'{policy}{t}_{tag}'].to_numpy()
                        num=np.where(keep,loss,0) if metric=='mae' else (np.where(keep,loss,15) if metric=='cost15' else keep.astype(float))
                        den=keep.astype(int) if metric=='mae' else np.ones(len(p))
                        pair=pd.DataFrame({'n':num,'d':den},index=p.index).groupby(p.index.normalize()).sum().reindex(DAYS,fill_value=0)
                        if block is None:pair=pair.groupby(pair.index.month).sum()
                        cells.append(pair.to_numpy())
                    data=np.stack(cells,axis=1);tot=data.sum(axis=0);pts[t]=tot[:,0]/tot[:,1]
                    allbs=[]
                    for start in range(0,12000,250):
                        q=data[ix[start:start+250]].sum(axis=1);assert (q[:,:,1]>0).all();allbs.append(q[:,:,0]/q[:,:,1])
                    bs[t]=np.vstack(allbs)
                    for name,coeff in CONTRASTS.items():
                        lo,hi=np.quantile(bs[t]@coeff,[.025,.975]);records.append(dict(parser=parser,target=str(t),policy=policy,metric=metric,contrast=name,resampling=kind,estimate=float(pts[t]@coeff),lo=lo,hi=hi,draws=12000,seed=seed))
                for name,coeff in CONTRASTS.items():
                    lo,hi=np.quantile((bs[10]-bs[8])@coeff,[.025,.975]);records.append(dict(parser=parser,target='10_minus_8',policy=policy,metric=metric,contrast=name,resampling=kind,estimate=float((pts[10]-pts[8])@coeff),lo=lo,hi=hi,draws=12000,seed=seed))
    lev=pd.DataFrame(levels);rec=pd.DataFrame(records)
    lev.to_csv(OUT/f'{parser}_pooled_levels.csv',index=False);rec.to_csv(OUT/f'{parser}_paired_contrasts.csv',index=False)
    for month,g in p.groupby('month'):
        for policy in ('rank','prior','risk15'):
            for t in (8,10):
                for metric in ('mae','cost15','coverage'):
                    points=[]
                    for tag in TAGS:
                        keep=g[f'{policy}{t}_{tag}'].to_numpy();loss=g[f'loss{t}'].to_numpy()
                        points.append(float(loss[keep].mean()) if metric=='mae' else (float(np.where(keep,loss,15).mean()) if metric=='cost15' else float(keep.mean())))
                    for name,coeff in CONTRASTS.items(): monthly.append(dict(parser=parser,month=month,target=t,policy=policy,metric=metric,contrast=name,estimate=float(np.dot(points,coeff))))
    pd.DataFrame(monthly).to_csv(OUT/f'{parser}_monthly_contrasts.csv',index=False)
    return lev,rec

start=time.time();summary={'versions':dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__),'source_panel_sha256':hashlib.sha256((ROOT/'data/quarters.csv.gz').read_bytes()).hexdigest(),'source_predictions_sha256':hashlib.sha256((EXT/'data/matched_target_predictions_2026.csv.gz').read_bytes()).hexdigest(),'implementational_independence':'No source fit/evaluation imports; independently expressed feature construction, masks, estimators and direct sampled-day sums.'}
for parser in ('default','round_trip'):
    p,checks,windows=fit(parser)
    print(parser,'120 fits complete',round(time.time()-start,1),'sec',flush=True)
    levels,contrasts=summarize(p,parser)
    summary[parser]={'fits':len(checks),'max_individual_score_difference':float(checks.max_score_difference.max()),'max_threshold_difference':float(checks.max_threshold_difference.max()),'rank_mask_differences':int(checks.rank_mask_differences.sum()),'prior_mask_differences':int(checks.prior_mask_differences.sum()),'risk15_mask_differences':int(checks.risk15_mask_differences.sum()),'n':len(p),'rank_retained':int(p.rank8_t8f0.sum()),'minimum_maturity_days':float(windows.maturity_days.min())}
    if parser=='default':
        assert checks.max_score_difference.max()<1e-10 and checks.max_threshold_difference.max()<1e-10
        assert checks[['rank_mask_differences','prior_mask_differences','risk15_mask_differences']].to_numpy().sum()==0
        ref=pd.read_csv(EXT/'reference/paired_contrasts.csv',float_precision='round_trip');keys=['target','policy','metric','contrast'];a=contrasts.query('resampling=="7day"').set_index(keys).sort_index();b=ref.set_index(keys).sort_index();assert a.index.equals(b.index)
        err=float(abs(a[['estimate','lo','hi']].to_numpy()-b[['estimate','lo','hi']].to_numpy()).max());assert err<1e-10;summary[parser]['max_contrast_difference']=err
        w=pd.read_csv(EXT/'provenance/training_windows.csv');assert list(w.train_keys_sha256)==list(windows.train_keys_sha256) and list(w.cal_keys_sha256)==list(windows.cal_keys_sha256)
    print(contrasts.query('target=="10" and ((policy=="rank" and metric=="mae") or (policy in ["prior","risk15"] and metric=="cost15")) and contrast in ["interaction","refresh_vs_augmentation"]').to_string(index=False),flush=True)
summary['seconds']=time.time()-start
(OUT/'independent_refit_verification.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
