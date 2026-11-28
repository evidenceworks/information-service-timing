"""Evaluate current-price refresh and augmentation at five retention budgets.

Uses preserved fitted scores and no network access. When installed under
extensions/retention_sensitivity, the repository is located automatically.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

BUDGETS=(.5,.6,.7,.8,.9)
REPS=12000
SEED=260112
BLOCK=7
DAYS=pd.date_range('2026-01-01','2026-10-31',tz='UTC',freq='D')

def run(repository, output, verify=False, reference=None):
    sources={
        'default': repository/'extensions/current_reference/data/matched_target_predictions_2026.csv.gz',
        'round_trip': repository/'extensions/parser_sensitivity/data/round_trip_predictions_2026.csv.gz'
    }
    output.mkdir(parents=True, exist_ok=True)
    rng=np.random.default_rng(SEED)
    starts=rng.integers(0,len(DAYS),(REPS,(len(DAYS)+BLOCK-1)//BLOCK))
    indices=((starts[...,None]+np.arange(BLOCK))%len(DAYS)).reshape(REPS,-1)[:,:len(DAYS)]
    weights=np.zeros((REPS,len(DAYS)),dtype=np.int16)
    np.add.at(weights,(np.arange(REPS)[:,None],indices),1)
    records=[]; monthly=[]; draws=[]; baseline=None; mask_checks=[]
    for parser,path in sources.items():
        p=pd.read_csv(path,float_precision='round_trip',parse_dates=['quarter']).set_index('quarter').sort_index()
        if len(p)!=28202 or not p.index.is_unique:
            raise ValueError('Unexpected current-price cohort')
        if p.index.min()<DAYS.min() or p.index.max()>=DAYS.max()+pd.Timedelta(days=1):
            raise ValueError('Prediction dates lie outside the evaluation period')
        if baseline is None:
            baseline=p[['loss10']].copy()
        else:
            if not p.index.equals(baseline.index) or np.max(abs(p.loss10-baseline.loss10))>=1e-10:
                raise ValueError('The numerical variants have different evaluation observations or losses')
        errors=p.loss10.to_numpy(); months=p.index.strftime('%Y-%m')
        for budget in BUDGETS:
            stats={}; samples={}; masks={}
            for tag in ('t8f10','t10f0'):
                risk=p[f'r10_{tag}'].to_numpy(); keep=np.zeros(len(p),dtype=bool)
                for month in sorted(set(months)):
                    take=np.flatnonzero(months==month)
                    order=np.lexsort((-p.index.asi8[take],risk[take]))
                    keep[take[order[:round(budget*len(take))]]]=True
                    monthly.append(dict(parser=parser,budget=budget,month=month,tag=tag,n=len(take),retained=int(keep[take].sum()),mae=float(errors[take][keep[take]].mean())))
                if budget==.7:
                    mismatch=int(np.sum(keep!=p[f'rank10_{tag}'].to_numpy()))
                    mask_checks.append(dict(parser=parser,tag=tag,mismatches=mismatch))
                    if mismatch:
                        raise ValueError('The reconstructed 70% action differs from its preserved action')
                masks[tag]=keep
                stats[tag]=float(errors[keep].mean())
                daily=pd.DataFrame({'num':np.where(keep,errors,0.),'den':keep.astype(int)},index=p.index).groupby(p.index.normalize()).sum().reindex(DAYS,fill_value=0)
                totals=weights@daily.to_numpy()
                if not np.all(totals[:,1]>0):
                    raise ValueError('Empty retained population in a bootstrap draw')
                samples[tag]=totals[:,0]/totals[:,1]
            if masks['t8f10'].sum()!=masks['t10f0'].sum():
                raise ValueError('The paired policies have different retention budgets')
            estimate=stats['t8f10']-stats['t10f0']
            boot=samples['t8f10']-samples['t10f0']
            lo,hi=np.quantile(boot,[.025,.975])
            records.append(dict(parser=parser,target=10,budget=budget,n=len(p),retained=int(masks['t8f10'].sum()),augmentation_mae=stats['t8f10'],refresh_mae=stats['t10f0'],refresh_advantage=estimate,pointwise_lo=float(lo),pointwise_hi=float(hi),relative_reduction_pct=100*estimate/stats['t8f10'],bootstrap_sd=float(boot.std(ddof=1)),draws=REPS,seed=SEED,block_days=BLOCK))
            draws.append(boot)
    table=pd.DataFrame(records)
    # Joint family: all five budgets in both numerical variants (10 contrasts).
    # Bootstrap deviations are centered at the observed estimate and scaled
    # by the bootstrap standard deviation for each member of that family.
    boot=np.column_stack(draws)
    center=table.refresh_advantage.to_numpy()
    sd=table.bootstrap_sd.to_numpy()
    if np.any(sd<=0):
        raise ValueError('Degenerate bootstrap standard deviation')
    critical=float(np.quantile(np.max(abs((boot-center)/sd),axis=1),.95))
    table['joint_critical_10']=critical
    table['joint_lo_10']=center-critical*sd
    table['joint_hi_10']=center+critical*sd
    outputs={'budget_levels.csv':table,'budget_monthly.csv':pd.DataFrame(monthly)}
    for name,frame in outputs.items():
        frame.to_csv(output/name,index=False)
    verification={}
    if verify:
        if reference is None:
            raise ValueError('A reference directory is required for verification')
        for name,actual in outputs.items():
            expected=pd.read_csv(reference/name,float_precision='round_trip')
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=1e-10,atol=1e-10)
            numeric=actual.select_dtypes(include='number').columns
            difference=float(np.max(abs(actual[numeric].to_numpy()-expected[numeric].to_numpy())))
            verification[name]={'rows':len(actual),'maximum_absolute_difference':difference}
    summary=dict(budgets=list(BUDGETS),variants=list(sources),source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources.items()},n=28202,resample_days=len(DAYS),draws=REPS,seed=SEED,block_days=BLOCK,mask_checks_at_70pct=mask_checks,joint_family_comparisons=10,joint_band_method='Maximum absolute centered SD-standardized bootstrap deviation over all ten parser-budget comparisons',joint_critical_10=critical,reference_tables=len(verification),numeric_comparisons=verification,scope='Exploratory comparison conditional on preserved fitted scores and actions. Each monthly budget reranks scores; the bootstrap keeps those actions fixed and recalculates each retained denominator. No model re-estimation or prospective evaluation.')
    (output/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(table[['parser','budget','retained','refresh_advantage','pointwise_lo','pointwise_hi','joint_lo_10','joint_hi_10']].to_string(index=False))
    return summary

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--repository',type=Path,default=here.parents[1])
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--reference',type=Path,default=here/'reference')
    args=parser.parse_args()
    run(args.repository.resolve(),args.output.resolve(),args.verify,args.reference.resolve())
