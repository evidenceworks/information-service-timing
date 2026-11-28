"""Evaluate numerical-parser sensitivity from stored paired-task predictions.

No fitting or network. The fitted default-parser experiment remains unchanged.
Usage: python evaluate_parser_sensitivity.py REPOSITORY OUTPUT --verify
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
TAGS=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
CONTRASTS={'add_old':[1,0,-1,0,0,0],'add_current':[0,0,0,1,0,-1],
'interaction':[1,0,-1,-1,0,1],'update_old':[0,1,-1,0,0,0],
'update_current':[0,0,0,0,1,-1],'update_interaction':[0,1,-1,0,-1,1],
'refresh_alone':[1,0,0,-1,0,0],'refresh_vs_augmentation':[0,0,1,-1,0,0]}
DAYS=pd.date_range('2026-01-01','2026-10-31',tz='UTC',freq='D')
def summarize(p,parser,out):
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
    for month,g in p.groupby('month'):
        for policy in ('rank','prior','risk15'):
            for t in (8,10):
                for metric in ('mae','cost15','coverage'):
                    points=[]
                    for tag in TAGS:
                        keep=g[f'{policy}{t}_{tag}'].to_numpy();loss=g[f'loss{t}'].to_numpy()
                        points.append(float(loss[keep].mean()) if metric=='mae' else (float(np.where(keep,loss,15).mean()) if metric=='cost15' else float(keep.mean())))
                    for name,coeff in CONTRASTS.items(): monthly.append(dict(parser=parser,month=month,target=t,policy=policy,metric=metric,contrast=name,estimate=float(np.dot(points,coeff))))
    return lev,rec,pd.DataFrame(monthly)


def compare(actual,expected,keys):
    if list(actual.columns)!=list(expected.columns): raise ValueError('Scientific result schema differs')
    if actual.duplicated(keys).any() or expected.duplicated(keys).any(): raise ValueError('Duplicate result keys')
    actual=actual.copy();expected=expected.copy()
    for k in keys: actual[k]=actual[k].astype(str);expected[k]=expected[k].astype(str)
    a=actual.set_index(keys).sort_index();b=expected.set_index(keys).sort_index()
    if not a.index.equals(b.index):raise ValueError('Scientific result keys differ')
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_column_type=False,atol=1e-10,rtol=1e-11)
    cols=a.select_dtypes(include='number').columns
    return dict(rows=len(a),maximum_absolute_difference=float(abs(a[cols].to_numpy()-b[cols].to_numpy()).max()) if len(cols) else 0.0)

def evaluate(root,out,verify=False):
    out.mkdir(parents=True,exist_ok=True)
    extension=root/'extensions/parser_sensitivity';original=root/'extensions/current_reference'
    paths={'default':(original/'data/matched_target_predictions_2026.csv.gz',original/'data/thresholds.csv'),
           'round_trip':(extension/'data/round_trip_predictions_2026.csv.gz',extension/'data/round_trip_thresholds.csv')}
    panel=pd.read_csv(root/'data/quarters.csv.gz',float_precision='round_trip',parse_dates=['quarter']).set_index('quarter').sort_index()
    need=['final_si','final_price']+[f'{c}{t}' for t in (8,10) for c in ['price','gap','range','si','momentum','ace','short']]
    expected=panel.index[panel[need].notna().all(axis=1)&(panel.index>=DAYS[0])&(panel.index<DAYS[-1]+pd.Timedelta(days=1))]
    if len(expected)!=28202 or not expected.is_unique: raise ValueError('Unexpected shared cohort')
    alllevels=[];allcontrasts=[];allmonthly=[];mask_checks=[];boundaries=[];predictions={};metadata={}
    for parser,(path,thresholdpath) in paths.items():
        p=pd.read_csv(path,float_precision='round_trip',parse_dates=['quarter']).set_index('quarter').sort_index()
        expected_columns=['loss8','loss10','month']+[f'{prefix}{t}_{tag}' for t in (8,10) for tag in TAGS for prefix in ['r','rank','prior','risk15']]
        if list(p.columns)!=expected_columns or not p.index.equals(expected):raise ValueError('Prediction schema or cohort mismatch')
        if not np.array_equal(p.month,p.index.strftime('%Y-%m')):raise ValueError('Month labels differ from timestamps')
        threshold=pd.read_csv(thresholdpath,float_precision='round_trip')
        keys=['month','target','tag']
        if list(threshold.columns)!=keys+['prior_threshold'] or threshold.duplicated(keys).any():raise ValueError('Threshold schema or key duplication')
        fullkeys={(m,t,tag) for m in pd.period_range('2026-01','2026-10',freq='M').astype(str) for t in (8,10) for tag in TAGS}
        if set(threshold[keys].itertuples(index=False,name=None))!=fullkeys or not np.isfinite(threshold.prior_threshold).all():raise ValueError('Threshold keys or values invalid')
        q=panel.loc[p.index]
        if not q.final_status.eq('validated').all() or not q.state8.eq('valid').all() or not q.state10.eq('valid').all():raise ValueError('Target or forecast validity differs')
        for target in (8,10):
            np.testing.assert_allclose(p[f'loss{target}'],(q[f'price{target}']-q.final_price).abs(),atol=1e-10,rtol=1e-12)
            for tag in TAGS:
                risks=p[f'r{target}_{tag}'];rank=pd.Series(False,index=p.index);prior=pd.Series(False,index=p.index)
                if not np.isfinite(risks).all():raise ValueError('Nonfinite score')
                for month,g in p.groupby('month'):
                    order=pd.DataFrame({'risk':risks.loc[g.index],'time_key':g.index},index=g.index).sort_values(['risk','time_key'],ascending=[True,False],kind='stable')
                    rank.loc[order.index[:round(.7*len(g))]]=True
                    th=threshold.loc[(threshold.month==month)&(threshold.target==target)&(threshold.tag==tag),'prior_threshold'].iloc[0]
                    prior.loc[g.index]=risks.loc[g.index]<=th
                for policy,calculated in [('rank',rank),('prior',prior),('risk15',risks<=15)]:
                    saved=p[f'{policy}{target}_{tag}']
                    if saved.dtype!=bool:raise ValueError('Action flags are not boolean')
                    mismatches=int((saved!=calculated).sum())
                    if mismatches:raise ValueError('Saved actions differ from reconstructed actions')
                    mask_checks.append(dict(parser=parser,target=target,tag=tag,policy=policy,n=len(p),retained=int(saved.sum()),mismatches=mismatches))
            A=p[f'prior{target}_t8f10'].to_numpy();R=p[f'prior{target}_t10f0'].to_numpy();loss=p[f'loss{target}'].to_numpy()
            alpha=float((loss[A].sum()-loss[R].sum())/len(p));beta=float((R.sum()-A.sum())/len(p))
            boundaries.append(dict(parser=parser,target=target,augmentation_retained=int(A.sum()),refresh_retained=int(R.sum()),intercept=alpha,penalty_coefficient=beta,crossing=-alpha/beta if beta else np.nan,cost15_advantage=alpha+15*beta))
        lev,con,mon=summarize(p,parser,out);alllevels.append(lev);allcontrasts.append(con);allmonthly.append(mon);predictions[parser]=p
        metadata[parser]=dict(predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),thresholds_sha256=hashlib.sha256(thresholdpath.read_bytes()).hexdigest())
    comparison=[]
    for month,group in predictions['default'].groupby('month'):
        other=predictions['round_trip'].loc[group.index]
        for t in (8,10):
            for tag in TAGS:
                comparison.append(dict(month=month,target=t,tag=tag,n=len(group),maximum_score_difference=float(abs(group[f'r{t}_{tag}']-other[f'r{t}_{tag}']).max()),rank_differences=int((group[f'rank{t}_{tag}']!=other[f'rank{t}_{tag}']).sum()),prior_differences=int((group[f'prior{t}_{tag}']!=other[f'prior{t}_{tag}']).sum()),risk15_differences=int((group[f'risk15{t}_{tag}']!=other[f'risk15{t}_{tag}']).sum())))
    levels=pd.concat(alllevels,ignore_index=True);contrasts=pd.concat(allcontrasts,ignore_index=True);monthly=pd.concat(allmonthly,ignore_index=True)
    selections=[('Refresh advantage, ranked MAE','10','rank','mae','refresh_vs_augmentation'),('Addition interaction, ranked MAE','10','rank','mae','interaction'),('Paired task difference in interaction','10_minus_8','rank','mae','interaction'),('Refresh advantage, earlier threshold at penalty 15','10','prior','cost15','refresh_vs_augmentation'),('Refresh advantage, direct risk threshold 15','10','risk15','cost15','refresh_vs_augmentation')]
    table=[]
    for label,target,policy,metric,contrast in selections:
        row={'contrast':label}
        for parser in paths:
            x=contrasts.loc[(contrasts.parser==parser)&(contrasts.target==target)&(contrasts.policy==policy)&(contrasts.metric==metric)&(contrasts.contrast==contrast)&(contrasts.resampling=='7day')].iloc[0]
            row.update({parser+'_'+k:float(x[k]) for k in ['estimate','lo','hi']})
        table.append(row)
    frames={'parser_levels':levels,'parser_contrasts':contrasts,'parser_monthly_contrasts':monthly,'parser_penalty_boundaries':pd.DataFrame(boundaries),'parser_score_comparison':pd.DataFrame(comparison),'Table_S36_Parser_Sensitivity':pd.DataFrame(table)}
    schemas={'parser_levels':['parser','target','policy','tag'],'parser_contrasts':['parser','target','policy','metric','contrast','resampling'],'parser_monthly_contrasts':['parser','month','target','policy','metric','contrast'],'parser_penalty_boundaries':['parser','target'],'parser_score_comparison':['month','target','tag'],'Table_S36_Parser_Sensitivity':['contrast']}
    checks={}
    for name,f in frames.items():
        f.to_csv(out/(name+'.csv'),index=False)
        if verify:checks[name]=compare(f,pd.read_csv(extension/'reference'/(name+'.csv'),float_precision='round_trip'),schemas[name])
    pd.DataFrame(mask_checks).to_csv(out/'mask_checks.csv',index=False)
    summary=dict(individual_files=metadata,n=28202,rank_retained=19741,mask_checks=len(mask_checks),all_mask_mismatches=0,reference_tables=len(checks),numeric_comparisons=checks,evaluation_only=True,scope='Post-result numerical parser sensitivity; original/default results retained; fixed-score paired percentile intervals')
    (out/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('repository',type=Path);p.add_argument('output',type=Path);p.add_argument('--verify',action='store_true');a=p.parse_args();evaluate(a.repository.resolve(),a.output.resolve(),a.verify)
