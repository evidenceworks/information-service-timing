"""Same-design P8/P10 factorial; see specifications/matched_price_tasks.md and its historical hash lineage.

Only archived data through October 2026. No original file is modified.
"""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[_key]='1'
from pathlib import Path
import argparse,hashlib,json,sys,platform,time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

TAGS=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
CONTRASTS={
 'add_old':{'t8f0':1,'t8f10':-1},
 'add_current':{'t10f0':1,'t10f10':-1},
 'interaction':{'t8f0':1,'t8f10':-1,'t10f0':-1,'t10f10':1},
 'update_old':{'t8f8':1,'t8f10':-1},
 'update_current':{'t10f8':1,'t10f10':-1},
 'update_interaction':{'t8f8':1,'t8f10':-1,'t10f8':-1,'t10f10':1},
 'refresh_alone':{'t8f0':1,'t10f0':-1},
 'refresh_vs_augmentation':{'t8f10':1,'t10f0':-1},
}
REPS=12000;SEED=260112;BLOCK=7

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    d=pd.read_csv(p)
    d['quarter']=pd.to_datetime(d.quarter,utc=True)
    d=d.set_index('quarter').sort_index()
    assert d.index.is_unique
    return d

def rank(r,idx):
    keep=np.zeros(len(r),bool)
    keep[np.lexsort((-idx.asi8,r))[:round(.7*len(r))]]=True
    return keep

def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    src=root/'data/quarters.csv.gz';d=read(src)
    source=read(root/'data/relative_timing.csv.gz')
    assert d.index.max()<pd.Timestamp('2026-11-01',tz='UTC')
    d['y']=(d.final_si<=0).astype(float).where(d.final_si.notna())
    for h in [8,10]:
        d[f'loss{h}']=(d[f'price{h}']-d.final_price).abs()
        d[f'absprice{h}']=d[f'price{h}'].abs()
        for c in ['si','momentum','ace']:
            d[f'x_{c}{h}']=np.arcsinh(d[f'{c}{h}']/50)
        p=d[f'short{h}'].clip(.001,.999)
        d[f'logodds{h}']=np.log(p/(1-p))
    old_needed=['y','loss8','absprice8','range8','gap8']+[f'x_{c}{h}' for h in [8,10] for c in ['si','momentum','ace']]+['logodds8','logodds10']
    old=d.dropna(subset=old_needed)
    extra=['loss10','absprice10','range10','gap10']
    d=old.dropna(subset=extra)
    assert d.state8.eq('valid').all() and d.state10.eq('valid').all()
    excluded=old.index.difference(d.index)
    old.loc[excluded,extra].to_csv(out/'excluded_extra_complete_cases.csv')
    test=source.loc[source.index.year==2026]
    expected=test.index.intersection(d.index)
    assert len(test)==28204 and len(expected)==28202
    all_scores=[];monthly=[];training=[]
    start=time.time()
    for m in pd.period_range('2026-01','2026-10',freq='M').astype(str):
        T=pd.Timestamp(m+'-01',tz='UTC');C=T-pd.DateOffset(months=1)
        tr=d.loc[(d.index>=C-pd.Timedelta(days=180))&(d.index<C-pd.Timedelta(days=30))]
        cal=d.loc[(d.index>=C-pd.Timedelta(days=30))&(d.index<C)]
        te=d.loc[(d.index>=T)&(d.index<T+pd.DateOffset(months=1))]
        assert tr.index.max()<cal.index.min()<cal.index.max()<te.index.min()
        assert te.index.equals(expected[(expected>=T)&(expected<T+pd.DateOffset(months=1))])
        training.append(dict(month=m,train_start=tr.index.min().isoformat(),train_end=tr.index.max().isoformat(),cal_start=cal.index.min().isoformat(),cal_end=cal.index.max().isoformat(),test_start=te.index.min().isoformat(),test_end=te.index.max().isoformat(),train_n=len(tr),cal_n=len(cal),test_n=len(te),train_keys_sha256=hashlib.sha256(tr.index.asi8.tobytes()).hexdigest(),cal_keys_sha256=hashlib.sha256(cal.index.asi8.tobytes()).hexdigest()))
        scores=te[['loss8','loss10']].copy();scores['month']=m
        for target in [8,10]:
            for h in [8,10]:
                for k in [0,8,10]:
                    tag=f't{h}f{k}'
                    cols=[f'x_{c}{h}' for c in ['si','momentum','ace']]+([f'logodds{k}'] if k else [])+[f'gap{target}',f'range{target}',f'absprice{target}']
                    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511)
                    model.fit(tr[cols],tr[f'loss{target}'])
                    r=model.predict(te[cols]);threshold=float(np.quantile(model.predict(cal[cols]),.7))
                    scores[f'r{target}_{tag}']=r
                    for policy,keep in [('rank',rank(r,te.index)),('prior',r<=threshold),('risk15',r<=15)]:
                        scores[f'{policy}{target}_{tag}']=keep
                        losses=te[f'loss{target}'].to_numpy()
                        monthly.append(dict(month=m,target=target,tag=tag,policy=policy,n=len(te),retained=int(keep.sum()),coverage=float(keep.mean()),mae=float(losses[keep].mean()),tail100=int((losses[keep]>100).sum()),cost15=float(np.where(keep,losses,15).mean()),prior_threshold=threshold))
        all_scores.append(scores)
        print(m,'n=',len(te),'seconds=',round(time.time()-start,1),flush=True)
    s=pd.concat(all_scores).sort_index()
    assert s.index.equals(expected)
    s.to_csv(out/'matched_target_predictions_2026.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5})
    pd.DataFrame(training).to_csv(out/'training_windows.csv',index=False)
    monthly_frame=pd.DataFrame(monthly)
    monthly_frame.to_csv(out/'monthly_levels.csv',index=False)
    monthly_frame[['month','target','tag','prior_threshold']].drop_duplicates().to_csv(out/'thresholds.csv',index=False)
    # One paired calendar-day resample matrix is reused across all cells/tasks/policies.
    days=pd.date_range('2026-01-01','2026-10-31',tz='UTC',freq='D');N=len(days)
    rng=np.random.default_rng(SEED)
    starts=rng.integers(0,N,(REPS,(N+BLOCK-1)//BLOCK))
    indices=((starts[...,None]+np.arange(BLOCK))%N).reshape(REPS,-1)[:,:N]
    weights=np.zeros((REPS,N),dtype=np.int16)
    np.add.at(weights,(np.arange(REPS)[:,None],indices),1)
    levels=[];contrasts=[];monthly_contrasts=[];dailies=[]
    for policy in ['rank','prior','risk15']:
        for metric in ['mae','cost15','coverage']:
            means={};bs={}
            for target in [8,10]:
                means[target]={};bs[target]={}
                loss=s[f'loss{target}'].to_numpy()
                for tag in TAGS:
                    keep=s[f'{policy}{target}_{tag}'].to_numpy()
                    if metric=='mae':num=loss*keep;den=keep.astype(int)
                    elif metric=='cost15':num=np.where(keep,loss,15);den=np.ones(len(s))
                    else:num=keep.astype(int);den=np.ones(len(s))
                    daily=pd.DataFrame({'num':num,'den':den},index=s.index).resample('D').sum().reindex(days,fill_value=0)
                    sums=weights@daily.to_numpy()
                    assert (sums[:,1]>0).all()
                    means[target][tag]=float(num.sum()/den.sum())
                    bs[target][tag]=sums[:,0]/sums[:,1]
                    if metric=='mae':
                        levels.append(dict(target=target,policy=policy,tag=tag,n=len(s),retained=int(keep.sum()),coverage=float(keep.mean()),mae=means[target][tag],cost15=float(np.where(keep,loss,15).mean()),tail100=int((loss[keep]>100).sum())))
                    daily['target']=target;daily['policy']=policy;daily['metric']=metric;daily['tag']=tag
                    dailies.append(daily.rename_axis('day').reset_index())
                for name,cs in CONTRASTS.items():
                    estimate=sum(c*means[target][tag] for tag,c in cs.items())
                    draw=sum(c*bs[target][tag] for tag,c in cs.items())
                    lo,hi=np.quantile(draw,[.025,.975])
                    contrasts.append(dict(target=str(target),policy=policy,metric=metric,contrast=name,estimate=estimate,lo=lo,hi=hi,draws=REPS,seed=SEED,block=BLOCK))
                for month,g in s.groupby('month'):
                    mm={}
                    for tag in TAGS:
                        keep=g[f'{policy}{target}_{tag}'].to_numpy();lossm=g[f'loss{target}'].to_numpy()
                        mm[tag]=float(lossm[keep].mean()) if metric=='mae' else (float(np.where(keep,lossm,15).mean()) if metric=='cost15' else float(keep.mean()))
                    for name,cs in CONTRASTS.items():
                        monthly_contrasts.append(dict(target=target,policy=policy,metric=metric,month=month,contrast=name,estimate=sum(c*mm[tag] for tag,c in cs.items())))
            for name,cs in CONTRASTS.items():
                estimate=sum(c*(means[10][tag]-means[8][tag]) for tag,c in cs.items())
                draw=sum(c*(bs[10][tag]-bs[8][tag]) for tag,c in cs.items())
                lo,hi=np.quantile(draw,[.025,.975])
                contrasts.append(dict(target='10_minus_8',policy=policy,metric=metric,contrast=name,estimate=estimate,lo=lo,hi=hi,draws=REPS,seed=SEED,block=BLOCK))
    pd.DataFrame(levels).to_csv(out/'pooled_levels.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_contrasts.csv',index=False)
    pd.DataFrame(monthly_contrasts).to_csv(out/'monthly_contrasts.csv',index=False)
    pd.concat(dailies,ignore_index=True).to_csv(out/'daily_contributions.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':5})
    metadata=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,platform=platform.platform(),parser='pandas default',source_sha256=sha(src),code_sha256=sha(Path(__file__)),plan_sha256=sha(root/'specifications/matched_price_tasks.md'),n=len(s),retained_rank=int(s.rank8_t8f0.sum()),source_n_2026=len(test),dropped_2026=2,earliest_test=str(s.index.min()),latest_test=str(s.index.max()),seed=SEED,draws=REPS,scope='Post-discovery target-specific matched refit; fixed learner, prior splits, no later outcomes; conditional paired pointwise intervals')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(pd.DataFrame(contrasts).query('metric=="mae" and policy=="rank"').to_string(index=False))
    print(pd.DataFrame(contrasts).query('metric=="cost15" and policy=="prior"').to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.source,a.output)
