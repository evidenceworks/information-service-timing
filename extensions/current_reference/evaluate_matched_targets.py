"""Offline evaluation of the matched target-specific extension.

Usage: python evaluate_matched_targets.py PREDICTION_DIR OUTPUT_DIR --verify --reference REFERENCE_DIR --panel QUARTER_PANEL
Requires only NumPy and pandas. Does not import scikit-learn or fit a model.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd

TAGS=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
C={
 'add_old':[1,0,-1,0,0,0],
 'add_current':[0,0,0,1,0,-1],
 'interaction':[1,0,-1,-1,0,1],
 'update_old':[0,1,-1,0,0,0],
 'update_current':[0,0,0,0,1,-1],
 'update_interaction':[0,1,-1,0,-1,1],
 'refresh_alone':[1,0,0,-1,0,0],
 'refresh_vs_augmentation':[0,0,1,-1,0,0],
}
SEED=260112;DRAWS=12000

def compare_result_table(actual,expected,keys):
    """Require identical scientific schema, unique key sets and every value."""
    a=actual.copy();b=expected.copy()
    if list(a.columns)!=list(b.columns):raise ValueError('Result columns or order differ')
    if a.duplicated(keys).any() or b.duplicated(keys).any():raise ValueError('Duplicate result keys')
    for key in keys:a[key]=a[key].astype(str);b[key]=b[key].astype(str)
    a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
    if not a.index.equals(b.index):raise ValueError('Result key set differs')
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_column_type=False,rtol=1e-11,atol=1e-10)
    cols=a.select_dtypes(include='number').columns
    maximum=float(np.max(np.abs(a[cols].to_numpy()-b[cols].to_numpy()))) if len(cols) else 0.0
    return dict(rows=len(a),maximum_absolute_difference=maximum)

def evaluate(source,out,verify=False,reference=None,panel=None):
    out.mkdir(parents=True,exist_ok=True)
    p=source/'matched_target_predictions_2026.csv.gz'
    s=pd.read_csv(p,float_precision='round_trip')
    expected_columns=['quarter','loss8','loss10','month']
    for target in [8,10]:
        for tag in TAGS:
            expected_columns.extend([f'r{target}_{tag}',f'rank{target}_{tag}',f'prior{target}_{tag}',f'risk15{target}_{tag}'])
    if list(s.columns)!=expected_columns:
        raise ValueError('Individual prediction columns or order differ from the declared schema')
    s['quarter']=pd.to_datetime(s.quarter,utc=True)
    s=s.set_index('quarter').sort_index()
    thresholds=pd.read_csv(source/'thresholds.csv',float_precision='round_trip')
    if list(thresholds.columns)!=['month','target','tag','prior_threshold']:
        raise ValueError('Threshold columns or order differ from the declared schema')
    threshold_keys=['month','target','tag']
    if thresholds.duplicated(threshold_keys).any():
        raise ValueError('Duplicate threshold keys')
    expected_keys={(m,target,tag) for m in pd.period_range('2026-01','2026-10',freq='M').astype(str) for target in [8,10] for tag in TAGS}
    if set(thresholds[threshold_keys].itertuples(index=False,name=None))!=expected_keys:
        raise ValueError('Threshold key set differs from the ten-month twelve-cell design')
    if not np.isfinite(thresholds.prior_threshold).all():
        raise ValueError('Nonfinite calibration threshold')
    assert s.index.is_unique and len(s)==28202
    assert s.index.min()>=pd.Timestamp('2026-01-01',tz='UTC') and s.index.max()<pd.Timestamp('2026-11-01',tz='UTC')
    assert (s[['loss8','loss10']]>=0).all().all()
    assert np.array_equal(s.month,s.index.strftime('%Y-%m'))
    panel_verified=False
    if panel is not None:
        original=pd.read_csv(panel,float_precision='round_trip')
        original['quarter']=pd.to_datetime(original.quarter,utc=True)
        if original.quarter.duplicated().any():raise ValueError('Duplicate source quarter')
        original=original.set_index('quarter').sort_index()
        need=['price8','price10','gap8','gap10','range8','range10','final_price','final_si']+[f'{field}{h}' for h in [8,10] for field in ['si','momentum','ace','short']]
        eligible=original[need].notna().all(axis=1)&original.index.to_series().between(pd.Timestamp('2026-01-01',tz='UTC'),pd.Timestamp('2026-10-31 23:45',tz='UTC')).to_numpy()
        if not original.index[eligible].equals(s.index):raise ValueError('Prediction keys differ from reconstructed common eligibility')
        q=original.loc[s.index]
        for target in [8,10]:
            np.testing.assert_allclose(s[f'loss{target}'],(q[f'price{target}']-q.final_price).abs(),atol=1e-10,rtol=1e-12)
        if not q.final_status.eq('validated').all():raise ValueError('Unvalidated settlement label')
        panel_verified=True
    checks=[]
    for target in [8,10]:
        for tag in TAGS:
            risk=s[f'r{target}_{tag}']
            assert np.isfinite(risk).all()
            ranked=pd.Series(False,index=s.index)
            prior=pd.Series(False,index=s.index)
            for month,g in s.groupby('month'):
                ordered=pd.DataFrame({'risk':risk.loc[g.index],'time':g.index},index=g.index).sort_values(['risk','time'],ascending=[True,False],kind='stable')
                ranked.loc[ordered.index[:round(.7*len(g))]] = True
                th=thresholds.loc[(thresholds.month==month)&(thresholds.target==target)&(thresholds.tag==tag),'prior_threshold']
                assert len(th)==1
                prior.loc[g.index]=risk.loc[g.index].le(th.iloc[0])
            for policy,actual in [('rank',ranked),('prior',prior),('risk15',risk.le(15))]:
                mismatch=int((actual!=s[f'{policy}{target}_{tag}']).sum())
                assert mismatch==0
                checks.append(dict(target=target,tag=tag,policy=policy,mismatch=mismatch,retained=int(actual.sum())))
    pd.DataFrame(checks).to_csv(out/'mask_checks.csv',index=False)
    # Calendar-day blocks; same draw sequence as the declared fit evaluation.
    day_index=pd.date_range('2026-01-01','2026-10-31',tz='UTC',freq='D')
    nday=len(day_index)
    rng=np.random.default_rng(SEED)
    block_starts=rng.integers(0,nday,(DRAWS,(nday+6)//7))
    indices=((block_starts[...,None]+np.arange(7))%nday).reshape(DRAWS,-1)[:,:nday]
    levels=[];contrasts=[];monthly=[];boundaries=[];monthly_levels=[]
    for policy in ['rank','prior','risk15']:
        for target in [8,10]:
            losses=s[f'loss{target}'].to_numpy()
            for tag in TAGS:
                keep=s[f'{policy}{target}_{tag}'].to_numpy()
                levels.append(dict(target=target,policy=policy,tag=tag,n=len(s),retained=int(keep.sum()),coverage=float(keep.mean()),mae=float(losses[keep].mean()),cost15=float(np.where(keep,losses,15).mean()),tail100=int((losses[keep]>100).sum())))
                for month,g in s.groupby('month'):
                    mkeep=g[f'{policy}{target}_{tag}'].to_numpy();mloss=g[f'loss{target}'].to_numpy()
                    th=float(thresholds.loc[(thresholds.month==month)&(thresholds.target==target)&(thresholds.tag==tag),'prior_threshold'].iloc[0])
                    monthly_levels.append(dict(month=month,target=target,tag=tag,policy=policy,n=len(g),retained=int(mkeep.sum()),coverage=float(mkeep.mean()),mae=float(mloss[mkeep].mean()),tail100=int((mloss[mkeep]>100).sum()),cost15=float(np.where(mkeep,mloss,15).mean()),prior_threshold=th))
            if policy=='prior':
                augmented=s[f'prior{target}_t8f10'].to_numpy();fresh=s[f'prior{target}_t10f0'].to_numpy()
                alpha=float((losses[augmented].sum()-losses[fresh].sum())/len(s))
                beta=float((fresh.sum()-augmented.sum())/len(s))
                boundaries.append(dict(target=target,alpha=alpha,beta=beta,crossing=(-alpha/beta if beta else np.nan),cost15_advantage=alpha+15*beta,scope='Fixed prior-quantile actions; empirical affine contrast, not optimized or simultaneous inference'))
        for metric in ['mae','cost15','coverage']:
            point={};boot={}
            for target in [8,10]:
                loss=s[f'loss{target}'].to_numpy()
                arrays=[]
                for tag in TAGS:
                    k=s[f'{policy}{target}_{tag}'].to_numpy()
                    if metric=='mae':num=k*loss;den=k.astype(int)
                    elif metric=='cost15':num=np.where(k,loss,15);den=np.ones(len(s))
                    else:num=k.astype(int);den=np.ones(len(s))
                    daily=pd.DataFrame({'n':num,'d':den},index=s.index).groupby(s.index.normalize()).sum().reindex(day_index,fill_value=0).to_numpy()
                    arrays.append(daily)
                a=np.stack(arrays,axis=1)
                total=a.sum(axis=0)
                point[target]=total[:,0]/total[:,1]
                b=[]
                for pos in range(0,DRAWS,500):
                    sums=a[indices[pos:pos+500]].sum(axis=1)
                    b.append(sums[:,:,0]/sums[:,:,1])
                boot[target]=np.concatenate(b)
                for name,v in C.items():
                    v=np.array(v);estimate=float(v@point[target]);lo,hi=np.quantile(boot[target]@v,[.025,.975])
                    contrasts.append(dict(target=str(target),policy=policy,metric=metric,contrast=name,estimate=estimate,lo=lo,hi=hi,draws=DRAWS,seed=SEED,block=7))
                for m,g in s.groupby('month'):
                    loss_m=g[f'loss{target}'].to_numpy();cell=[]
                    for tag in TAGS:
                        keep=g[f'{policy}{target}_{tag}'].to_numpy()
                        cell.append(float(loss_m[keep].mean()) if metric=='mae' else (float(np.where(keep,loss_m,15).mean()) if metric=='cost15' else float(keep.mean())))
                    for name,v in C.items():monthly.append(dict(target=target,policy=policy,metric=metric,month=m,contrast=name,estimate=float(np.array(v)@cell)))
            for name,v in C.items():
                v=np.array(v);estimate=float(v@(point[10]-point[8]));lo,hi=np.quantile((boot[10]-boot[8])@v,[.025,.975])
                contrasts.append(dict(target='10_minus_8',policy=policy,metric=metric,contrast=name,estimate=estimate,lo=lo,hi=hi,draws=DRAWS,seed=SEED,block=7))
    frames={'pooled_levels':pd.DataFrame(levels),'paired_contrasts':pd.DataFrame(contrasts),'monthly_contrasts':pd.DataFrame(monthly),'monthly_levels':pd.DataFrame(monthly_levels),'prior_penalty_boundaries':pd.DataFrame(boundaries)}
    for name,f in frames.items():f.to_csv(out/f'{name}.csv',index=False)
    diffs={}
    if verify:
        reference=source if reference is None else reference
        for name,key in [('pooled_levels',['target','policy','tag']),('paired_contrasts',['target','policy','metric','contrast']),('monthly_contrasts',['target','policy','metric','month','contrast']),('monthly_levels',['month','target','tag','policy']),('prior_penalty_boundaries',['target'])]:
            b=pd.read_csv(reference/f'{name}.csv',float_precision='round_trip')
            diffs[name]=compare_result_table(frames[name],b,key)
    meta=dict(predictions_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mask_checks=len(checks),panel_eligibility_and_labels_verified=panel_verified,numeric_comparisons=diffs,draws=DRAWS,seed=SEED,evaluation_only=True,source_data_unmodified=True,strict_column_key_and_value_contract=True)
    (out/'verification.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--verify',action='store_true');p.add_argument('--reference',type=Path);p.add_argument('--panel',type=Path);a=p.parse_args();evaluate(a.source,a.output,a.verify,a.reference,a.panel)
