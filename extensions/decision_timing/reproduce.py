"""Independent alert reconstruction, timing sensitivity and missing-history bounds.

Inputs are historical ODS133 bodies and the preserved analytical panel. No
post-October outcomes or fitted-model choices enter the new calculations.
Run from any working directory; paths default to this repository:
python extensions/decision_timing/reproduce.py --output /path/to/new/results
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse, hashlib, json, lzma
import numpy as np
import pandas as pd

THRESHOLDS = (0, 100, 150, 200, 300, 500, 1000)
ARMS = ('price_only', 't8f0', 't8f10', 't8full', 't10f0', 't10f10', 't10full')
GRID = pd.date_range('2026-01-01', '2026-11-01', freq='15min', inclusive='left', tz='UTC')
DAYS = pd.date_range('2026-01-01', '2026-10-31', freq='D', tz='UTC')
ROOT = Path(__file__).resolve().parents[2]

def historical_prices(repo):
    records = []
    identities = []
    for month in ['2025-12'] + [f'2026-{m:02d}' for m in range(1, 11)]:
        path = repo / 'source_snapshots' / f'ods133_{month}.json.xz'
        body = path.read_bytes()
        values = json.loads(lzma.decompress(body))
        identities.append(dict(file=str(path.relative_to(repo)), compressed_sha256=hashlib.sha256(body).hexdigest(), records=len(values)))
        for row in values:
            q, t = pd.Timestamp(row['quarterhour']), pd.Timestamp(row['datetime'])
            minute = int((t-q).total_seconds()/60)+1
            assert 1 <= minute <= 15
            records.append((q, minute, row['imbalanceprice']))
    r = pd.DataFrame(records, columns=['quarter','minute','price'])
    assert not r.duplicated(['quarter','minute']).any()
    return r.pivot(index='quarter', columns='minute', values='price'), identities

def first_events(values, predecessor, threshold):
    # A negative-threshold event is a downward crossing through zero.
    target = values < 0 if threshold == 0 else values > threshold
    before_target = predecessor < 0 if threshold == 0 else predecessor > threshold
    before = np.column_stack([before_target, target[:, :-1]])
    crossing = ~before & target
    return np.where(crossing.any(axis=1), crossing.argmax(axis=1)+1, 0)

def possible_first_bins(prices, predecessor, threshold):
    # Missing archive records reveal neither side of the threshold. Enumerate
    # all first-crossing times consistent with the retained binary observations.
    def states(v):
        if not np.isfinite(v):
            return (0,1)
        return (int(v < 0 if threshold == 0 else v > threshold),)
    possibilities = {(p,0) for p in states(predecessor)}
    for minute, value in enumerate(prices,1):
        choices = states(value)
        possibilities = {(new, first or (minute if old == 0 and new == 1 else 0))
                         for old,first in possibilities for new in choices}
    return {first for _,first in possibilities}

def bootstrap_weights(block, draws=12000):
    rng = np.random.default_rng(26112641+block)
    n = len(DAYS)
    starts = rng.integers(n, size=(draws, (n+block-1)//block))
    ids = ((starts[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
    w = np.zeros((draws,n), np.float64)
    np.add.at(w,(np.arange(draws)[:,None],ids),1)
    return w

def daily_counts(index, mask):
    day = (index.normalize()-DAYS[0]).days.to_numpy()
    return np.bincount(day, weights=mask.astype(int), minlength=len(DAYS))

def main(repo,out):
    out.mkdir(parents=True, exist_ok=True)
    source, identities = historical_prices(repo)
    p = source.reindex(GRID).reindex(columns=range(1,16))
    d = pd.read_csv(repo/'data/quarters.csv.gz', parse_dates=['quarter']).set_index('quarter').reindex(GRID)
    pred = {v:pd.read_csv(repo/f'extensions/additional_comparators/product/{v}_predictions.csv.gz',parse_dates=['quarter']).set_index('quarter') for v in ('default','round_trip')}
    valid = d.final_status.eq('validated').to_numpy() & np.isfinite(d.final_price.to_numpy())
    matched = GRID.isin(pred['default'].index)
    weights = {b:bootstrap_weights(b) for b in (7,14)}
    calendar_months = GRID.strftime('%Y-%m')
    cohorts, curves, monthly, fixed, fixed_intervals, bounds, first_records, exclusions = [],[],[],[],[],[],[],[]
    for lag in (0,1):
        last = 14-lag
        values = p.loc[:,1:last].to_numpy(float)
        predecessor = p[last].shift().to_numpy(float)
        predecessor_pre = predecessor.copy()
        predecessor_pre[0] = source.at[GRID[0]-pd.Timedelta(minutes=15),last]
        complete = np.isfinite(values).all(axis=1)&np.isfinite(predecessor)
        complete_pre = np.isfinite(values).all(axis=1)&np.isfinite(predecessor_pre)
        exclusions.append(dict(lag=lag, calendar_n=len(GRID), validated_n=int(valid.sum()), invalid_outcomes=int((~valid).sum()), complete_n=int(complete.sum()), broad_n=int((valid&complete).sum()), incomplete_validated=int((valid&~complete).sum()), missing_first_predecessor=int(not np.isfinite(predecessor[0])), broad_with_december_predecessor=int((valid&complete_pre).sum()), incomplete_validated_with_predecessor=int((valid&~complete_pre).sum()), matched_with_predecessor=int((valid&complete_pre&matched).sum())))
        for threshold in THRESHOLDS:
            persistent = (d.final_price.to_numpy()<0 if threshold==0 else d.final_price.to_numpy()>threshold)
            for cohort, select, pre in [('matched',valid&complete&matched,predecessor),('full_validated',valid&complete,predecessor),('matched_predecessor',valid&complete_pre&matched,predecessor_pre),('full_validated_predecessor',valid&complete_pre,predecessor_pre)]:
                ix = GRID[select]
                first = first_events(values[select],pre[select],threshold)
                observed = first>0
                trans = observed & ~persistent[select]
                late = trans & (first>=10)
                n,nt = len(ix),int(trans.sum())
                if threshold == 100:
                    transient_days = daily_counts(ix, trans)
                    transient_denominators = {b:w@transient_days for b,w in weights.items()}
                if cohort == 'matched':
                    eligible_days = daily_counts(ix, np.ones(n,bool))
                    eligible_denominators = {b:w@eligible_days for b,w in weights.items()}
                cohorts.append(dict(lag=lag,cohort=cohort,threshold=threshold,n=n,events=int(observed.sum()),transient=nt,persistent=int((observed&~trans).sum()),transient_at10=int((trans&(first==10)).sum()),transient_open_ge10=int(late.sum()),transient_open_gt10=int((trans&(first>10)).sum())))
                first_records.append(pd.DataFrame(dict(quarter=ix,lag=lag,cohort=cohort,threshold=threshold,first_bin=first,persistent=(observed&~trans).astype(int))).loc[observed])
                months = calendar_months[select]
                for mo in sorted(set(months)):
                    use=months==mo
                    monthly.append(dict(lag=lag,cohort=cohort,threshold=threshold,month=mo,n=int(use.sum()),events=int((use&observed).sum()),transient=int((use&trans).sum()),open_ge10=int((use&trans&(first>=10)).sum()),open_gt10=int((use&trans&(first>10)).sum())))
                for order in ('score_first','event_first'):
                    for minute in range(1,last+2):
                        mask=trans&((first>=minute) if order=='score_first' else (first>minute))
                        numerator=int(mask.sum())
                        row=dict(lag=lag,cohort=cohort,threshold=threshold,ordering=order,score_bin=minute,score_available_minute=minute+lag,n=n,events=int(observed.sum()),transient=nt,remaining_transient=numerator,remaining_share=numerator/nt if nt else np.nan)
                        # Pointwise calendar-block uncertainty, conditional on archived histories.
                        if threshold==100:
                            for block,w in weights.items():
                                den=transient_denominators[block]
                                num=w@daily_counts(ix,mask)
                                draws=num/den
                                lo,hi=np.quantile(draws,[.025,.975])
                                row[f'lo_block{block}']=lo;row[f'hi_block{block}']=hi
                        curves.append(row)
                    if cohort=='matched':
                        open_mask=(first>=10) if order=='score_first' else (first>10)
                        for variant,prediction in pred.items():
                            all_loss={}
                            for arm in ('raw',)+ARMS:
                                allow=np.ones(n,bool) if arm=='raw' else prediction.loc[ix,'prior10_'+arm].to_numpy(bool)
                                blocked=observed&open_mask&~allow
                                bt=blocked&trans;bp=blocked&~trans
                                loss=trans.astype(int)-bt.astype(int)+bp.astype(int)
                                all_loss[arm]=loss
                                fixed.append(dict(lag=lag,cohort=cohort,threshold=threshold,ordering=order,variant=variant,arm=arm,n=n,events=int(observed.sum()),transient=nt,blocked_transient=int(bt.sum()),blocked_persistent=int(bp.sum()),delivered_transient=int(trans.sum()-bt.sum()),incremental_equal_weight_loss=int(bp.sum()-bt.sum()),break_even_F_over_M=(bp.sum()/bt.sum()) if bt.sum() else np.nan,loss_per1000=1000*loss.sum()/n))
                            for comparator in ('raw','t8f10','t8full'):
                                delta=all_loss[comparator]-all_loss['t10f0']
                                row=dict(lag=lag,threshold=threshold,ordering=order,variant=variant,comparator=comparator,n=n,estimate_per1000=1000*delta.mean())
                                for block,w in weights.items():
                                    den=eligible_denominators[block]
                                    draws=1000*(w@np.bincount((ix.normalize()-DAYS[0]).days.to_numpy(),weights=delta,minlength=len(DAYS)))/den
                                    lo,hi=np.quantile(draws,[.025,.975]);row[f'lo_block{block}']=lo;row[f'hi_block{block}']=hi
                                fixed_intervals.append(row)
            # Marginal feasible first-event sets yield valid (potentially conservative)
            # full-calendar bounds. No imputation, interpolation, model or MAR assumption.
            # A complete history has one first crossing. Enumerate alternative
            # sign paths only where at least one required reading is missing.
            known_first = first_events(values, predecessor_pre, threshold)
            possibilities = [{int(first)} for first in known_first]
            for j in np.flatnonzero(~complete_pre):
                possibilities[j] = possible_first_bins(values[j], predecessor_pre[j], threshold)
            for order in ('score_first','event_first'):
                for minute in (2,5,8,10,11,14):
                    early_possible=late_possible=late_required=early_required=0
                    for j,allowed in enumerate(possibilities):
                        if valid[j] and persistent[j]:
                            continue
                        is_late=lambda t:t>0 and (t>=minute if order=='score_first' else t>minute)
                        late_any=any(is_late(t) for t in allowed)
                        early_any=any(t>0 and not is_late(t) for t in allowed)
                        # Unknown final outcomes can always be persistent or transient.
                        event_required=(0 not in allowed) and valid[j]
                        late_possible+=late_any;early_possible+=early_any
                        late_required+=event_required and late_any and not early_any
                        early_required+=event_required and early_any and not late_any
                    den_min=late_required+early_possible
                    den_max=late_possible+early_required
                    bounds.append(dict(lag=lag,threshold=threshold,ordering=order,score_bin=minute,calendar_n=len(GRID),early_possible=early_possible,late_possible=late_possible,late_required=late_required,early_required=early_required,lower_share=late_required/den_min if den_min else np.nan,upper_share=late_possible/den_max if den_max else np.nan))
    frames={'cohorts':pd.DataFrame(cohorts),'deadline_curve':pd.DataFrame(curves),'monthly':pd.DataFrame(monthly),'fixed_gates':pd.DataFrame(fixed),'fixed_gate_intervals':pd.DataFrame(fixed_intervals),'calendar_bounds':pd.DataFrame(bounds),'cohort_exclusions':pd.DataFrame(exclusions)}
    for name,frame in frames.items():frame.to_csv(out/f'{name}.csv',index=False)
    events=pd.concat(first_records,ignore_index=True)
    events.to_csv(out/'first_events.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    official=pd.read_csv(repo/'extensions/scene_timing/results/first_events.csv.gz',parse_dates=['quarter'])
    cols=['quarter','lag','threshold','first_bin','persistent']
    a=events.query('cohort=="matched"')[cols].sort_values(['lag','threshold','quarter']).reset_index(drop=True)
    b=official[cols].sort_values(['lag','threshold','quarter']).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    original=pd.read_csv(repo/'extensions/scene_timing/results/levels.csv')
    test=frames['fixed_gates'].query('ordering=="score_first"')
    cols2=['lag','threshold','variant','arm']
    original=original.set_index(cols2,verify_integrity=True)
    for key,x in test.set_index(cols2).iterrows():
        y=original.loc[key]
        for field in ('n','events','persistent','blocked_persistent','blocked_transient','delivered_transient'):
            expected=int(x.events-x.transient) if field=='persistent' else int(x[field])
            assert expected==y[field],(key,field,expected,y[field])
    verification=dict(raw_2026_rows=sum(x['records'] for x in identities if '2026' in x['file']),raw_sources=identities,matched_events_exact=len(a),original_level_rows_exact=len(test),pointwise_bootstrap_draws=12000,bootstrap_seeds={'7':26112648,'14':26112655},missing_bounds='Valid marginal outer bounds conditional on known threshold signs and validated outcomes; no assumption that missing prices match observed paths. Adjacent missing quarter endpoints are relaxed separately, so endpoints are not claimed jointly sharp.',analysis='first_event_timing')
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(frames['cohorts'].query('lag==0 and threshold==100').to_string(index=False))
    print(frames['calendar_bounds'].query('lag==0 and threshold==100 and score_bin==10').to_string(index=False))
    print(frames['fixed_gates'].query('lag==0 and threshold==100 and variant=="default" and arm in ["raw","t8f10","t8full","t10f0"]').to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',type=Path,default=ROOT,
                        help='Repository root; defaults to the script location.')
    parser.add_argument('--output',type=Path,
                        help='Output directory; defaults to REPOSITORY/outputs/decision_timing.')
    args=parser.parse_args()
    repo=args.repository.resolve()
    out=(args.output or repo/'outputs/decision_timing').resolve()
    if out.is_relative_to(repo) and (out==repo or out.relative_to(repo).parts[0]!='outputs'):
        parser.error('Outputs inside the repository must be below outputs/.')
    main(repo,out)
