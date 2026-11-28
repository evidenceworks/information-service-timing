"""Concentration checks for the current-price refresh comparison.

The published fitted scores and monthly 70% actions remain fixed. Every
comparison uses exactly the same eligible quarters in both configurations.
This exploratory extension follows the earlier fixed-reference diagnostics;
it does not produce an independent validation sample.
"""
from pathlib import Path
import argparse,json,hashlib,os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd

DAYS=pd.date_range('2026-01-01','2026-10-31',freq='D',tz='UTC')
REPS=12000
RESAMPLING=(('7day',7,260112),('14day',14,260114),('month',None,260110))


def run(repository,output,verify=False,reference=None):
    output.mkdir(parents=True,exist_ok=True)
    sources={'default':repository/'extensions/current_reference/data/matched_target_predictions_2026.csv.gz',
             'round_trip':repository/'extensions/parser_sensitivity/data/round_trip_predictions_2026.csv.gz'}
    # The primary experiment's paired draws are reused across all diagnostics.
    indices={}
    for kind,block,seed in RESAMPLING:
        rng=np.random.default_rng(seed)
        if block is None:
            indices[kind]=rng.integers(0,10,size=(REPS,10))
        else:
            starts=rng.integers(0,len(DAYS),size=(REPS,(len(DAYS)+block-1)//block))
            indices[kind]=((starts[:,:,None]+np.arange(block))%len(DAYS)).reshape(REPS,-1)[:,:len(DAYS)]
    points=[];periods=[];influence=[];deleted=[]
    for parser,src in sources.items():
        d=pd.read_csv(src,float_precision='round_trip',parse_dates=['quarter']).set_index('quarter').sort_index()
        assert len(d)==28202 and d.index.is_unique
        aug=d['rank10_t8f10'].to_numpy(dtype=bool);refresh=d['rank10_t10f0'].to_numpy(dtype=bool)
        err=d.loss10.to_numpy();date=d.index.normalize()
        assert aug.sum()==refresh.sum()==19741
        def estimate(mask,values=err):
            aa=aug&mask;rr=refresh&mask
            return float(values[aa].mean()-values[rr].mean()),int(aa.sum()),int(rr.sum())
        def bootstrap(values,kind):
            # Sum sampled daily numerator/count arrays directly, avoiding source evaluator imports.
            daily=pd.DataFrame({'aug_num':values*aug,'aug_den':aug.astype(int),
                'refresh_num':values*refresh,'refresh_den':refresh.astype(int)},index=date).groupby(level=0).sum().reindex(DAYS,fill_value=0)
            if kind=='month':
                daily=daily.groupby(daily.index.month).sum()
            data=daily.to_numpy();ix=indices[kind]
            bs=[]
            for start in range(0,REPS,250):
                sums=data[ix[start:start+250]].sum(axis=1)
                assert (sums[:,[1,3]]>0).all()
                bs.append(sums[:,0]/sums[:,1]-sums[:,2]/sums[:,3])
            return np.quantile(np.concatenate(bs),[.025,.975])
        for label,values in [('original',err),('capped_100',np.minimum(err,100)),('extreme_rate_100',(err>100).astype(float))]:
            est,na,nr=estimate(np.ones(len(d),dtype=bool),values)
            for kind,block,seed in RESAMPLING:
                lo,hi=bootstrap(values,kind)
                points.append(dict(parser=parser,diagnostic=label,resampling=kind,n=len(d),augmentation_retained=na,refresh_retained=nr,
                    augmentation_value=float(values[aug].mean()),refresh_value=float(values[refresh].mean()),
                    refresh_advantage=est,lo=float(lo),hi=float(hi),draws=REPS,seed=seed))
        for month in range(1,11):
            retain=d.index.month!=month
            est,na,nr=estimate(retain)
            periods.append(dict(parser=parser,omitted_month=f'2026-{month:02d}',n=int(retain.sum()),augmentation_retained=na,
                refresh_retained=nr,refresh_advantage=est))
        ra=err[aug].mean();rr=err[refresh].mean();K=aug.sum()
        # Linear influence of each UTC day on the difference of retained means.
        # Centering each cell by its own retained mean accounts for unequal daily counts.
        infl=pd.Series((aug*(err-ra)-refresh*(err-rr))/K,index=date).groupby(level=0).sum().reindex(DAYS,fill_value=0)
        ranked=infl.abs().sort_values(ascending=False,kind='stable')
        for order,day in enumerate(ranked.index,1):
            influence.append(dict(parser=parser,rank=order,day=day.strftime('%Y-%m-%d'),signed_influence=float(infl.loc[day]),absolute_influence=float(ranked.loc[day])))
        for number in (1,3,10):
            drop=ranked.index[:number];retain=~date.isin(drop)
            est,na,nr=estimate(retain)
            deleted.append(dict(parser=parser,excluded_days=number,n=int(retain.sum()),augmentation_retained=na,refresh_retained=nr,
                refresh_advantage=est,days=';'.join(drop.strftime('%Y-%m-%d'))))
    tables={'concentration_intervals.csv':pd.DataFrame(points),'leave_month_out.csv':pd.DataFrame(periods),
        'day_influence.csv':pd.DataFrame(influence),'influential_day_exclusions.csv':pd.DataFrame(deleted)}
    for name,t in tables.items():t.to_csv(output/name,index=False)
    comparisons={}
    if verify:
        if reference is None:
            raise ValueError('A reference directory is required for verification')
        for name,actual in tables.items():
            expected=pd.read_csv(reference/name,float_precision='round_trip')
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=1e-10,atol=1e-10)
            numeric=actual.select_dtypes(include='number').columns
            comparisons[name]={'rows':len(actual),'maximum_absolute_difference':float(np.max(abs(actual[numeric].to_numpy()-expected[numeric].to_numpy())))}
    info={'n':28202,'rank_retained':19741,'source_sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in sources.items()},
          'draws':REPS,'resampling':[{'kind':k,'block_days':b,'seed':s} for k,b,s in RESAMPLING],
          'versions':{'numpy':np.__version__,'pandas':pd.__version__},'reference_tables':len(comparisons),'numeric_comparisons':comparisons,
          'scope':'Exploratory post-discovery concentration checks, conditional on the published fitted scores and fixed monthly 70% actions. Intervals are pointwise. Capping changes evaluation loss only. Omitted months/days are excluded from both configurations and retained denominators are recalculated separately. Extremes are discrepancies greater than 100 EUR/MWh. Influence ranks use centered first-order daily contributions to the difference of retained means.'}
    (output/'verification.json').write_text(json.dumps(info,indent=2)+'\n')
    print(tables['concentration_intervals.csv'].to_string(index=False))
    print(tables['leave_month_out.csv'].to_string(index=False))
    print(tables['influential_day_exclusions.csv'].to_string(index=False))
    return info

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,default=here.parents[1])
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--reference',type=Path,default=here/'reference')
    a=p.parse_args();run(a.repository.resolve(),a.output_dir.resolve(),a.verify,a.reference.resolve())
