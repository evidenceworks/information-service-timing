"""Reconstruct selected months from authenticated historical source bodies.

Reconstruct the analytical fields from the archived provider responses.
Required --months and --output-dir keep generated files separate from input
records. No source file is modified and no live data are retrieved.
"""
from pathlib import Path
import argparse,hashlib,json,lzma,sys
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--source-dir',type=Path)
p.add_argument('--ledger',type=Path)
p.add_argument('--compare-panel',type=Path)
p.add_argument('--months',required=True,help='Inclusive month range YYYY-MM:YYYY-MM, or comma-separated YYYY-MM values')
p.add_argument('--output-dir',type=Path,required=True)
a=p.parse_args()
ROOT=a.repository.resolve()
SOURCE=(a.source_dir or ROOT/'source_snapshots').resolve()
LEDGER=(a.ledger or ROOT/'provenance/source_snapshots.csv').resolve()
COMPARE=(a.compare_panel or ROOT/'data/quarters.csv.gz').resolve()
OUT=a.output_dir.resolve()
if OUT==SOURCE or OUT.is_relative_to(SOURCE):
    raise ValueError('The output directory must be separate from source snapshots')
OUT.mkdir(parents=True,exist_ok=True)
if ':' in a.months:
    first,last=a.months.split(':',1)
    MONTHS=list(pd.period_range(first,last,freq='M').astype(str))
else:
    MONTHS=sorted(set(str(pd.Period(x.strip(),freq='M')) for x in a.months.split(',')))
if not MONTHS:
    raise ValueError('No months selected')
ledger=pd.read_csv(LEDGER,dtype={'dataset':str,'month':str})
if ledger.duplicated(['dataset','month']).any():
    raise ValueError('Duplicate source ledger key')
ledger=ledger.set_index(['dataset','month'])
missing=[]
for month in MONTHS:
    for ds in ('ods133','ods134','ods136'):
        if (ds,month) not in ledger.index or not (SOURCE/f'{ds}_{month}.json.xz').is_file():
            missing.append(f'{ds}_{month}')
if missing:
    raise FileNotFoundError('Required authenticated snapshots are unavailable: '+', '.join(missing))
sources=[]
def read(ds,m):
    path=SOURCE/f'{ds}_{m}.json.xz'
    body=lzma.decompress(path.read_bytes())
    entry=ledger.loc[(ds,m)]
    digest=hashlib.sha256(body).hexdigest()
    if digest!=entry.body_sha256:
        raise ValueError('Historical response digest mismatch: '+path.name)
    data=pd.DataFrame(json.loads(body))
    if len(data)!=int(entry.rows):
        raise ValueError('Historical record count mismatch: '+path.name)
    sources.append(dict(dataset=ds,month=m,file=path.name,rows=len(data),body_sha256=digest,compressed_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return data

bins=['predictions_categoricalsiprediction_from_'+s for s in ['minus_inf_to_minus_400','minus_400_to_minus_200','minus_200_to_0','0_to_200','200_to_400','400_to_inf']]
def utc(s):
    return pd.to_datetime(s,utc=True,format='mixed').astype('datetime64[ns, UTC]')
def clean(x):
    return x.fillna('').str.replace('[^a-zA-Z]','',regex=True).str.lower()
def monthly(m):
    a,q,f=(read(ds,m) for ds in ['ods133','ods134','ods136'])
    start='2024-05-23' if m=='2024-05' else m+'-01'
    ix=pd.date_range(start,str(pd.Period(m,'M')+1)+'-01',freq='15min',inclusive='left',tz='UTC',name='quarter').as_unit('ns')
    d=pd.DataFrame(index=ix)
    a['time']=utc(a.datetime)
    a['quarter']=utc(a.quarterhour)
    assert not a.time.duplicated().any() and a.time.dt.floor('15min').equals(a.quarter)
    a=a.sort_values('time')
    a['minute']=((a.time-a.quarter).dt.total_seconds()/60+1).astype(int)
    q.index=utc(q.datetime)
    assert q.index.is_unique
    d['final_status']=clean(q.qualitystatus)
    d['final_price']=q.imbalanceprice.where(d.final_status=='validated')
    d['final_si']=q.systemimbalance.where(d.final_status=='validated')
    d['end_si']=a[a.minute==15].set_index('quarter').systemimbalance
    for h in [5,8,10,14]:
        def cut(k):
            return a[a.minute==k].set_index('quarter').reindex(ix)
        v,prev,prev2=cut(h),cut(h-1),cut(h-2)
        p=v.imbalanceprice
        d[f'status{h}']=clean(v.qualitystatus)
        d[f'price{h}']=p
        d[f'si{h}']=v.systemimbalance
        d[f'gap{h}']=(v.marginalincrementalprice-v.marginaldecrementalprice).abs()
        prices=pd.concat([p,prev.imbalanceprice,prev2.imbalanceprice],axis=1)
        d[f'range{h}']=prices.max(axis=1,skipna=False)-prices.min(axis=1,skipna=False)
        # Reconstruct mean SI over the last two minutes from cumulative means.
        d[f'momentum{h}']=(h-2)*(v.systemimbalance-prev2.systemimbalance)/2
        d[f'delta{h}']=v.systemimbalance-prev.systemimbalance
        d[f'ace{h}']=v.ace
        d[f'gapmove{h}']=d[f'gap{h}']-(prev2.marginalincrementalprice-prev2.marginaldecrementalprice).abs()
    f=f.drop_duplicates().copy()
    f['quarter']=utc(f.predictions_forecastedtimeutc)
    f['made']=utc(f.predictiontimeutc)
    f['conflict']=f.duplicated(['quarter','made'],keep=False)
    f=f.drop_duplicates(['quarter','made']).sort_values('made')
    probs=f[bins].to_numpy(float)
    bounded=np.isfinite(probs).all(1)&(probs>=0).all(1)&(probs<=1).all(1)
    dev=abs(probs.sum(1)-1)
    grid=(abs(probs-np.round(probs,3))<=1e-12).all(1)
    short=probs[:,:3].sum(1)
    f['state']=np.select([f.conflict,~bounded,~((dev<=1e-6)|(grid&(dev<=.003+1e-12))),~((short>=0)&(short<=1))],['conflict','invalid_cell','invalid_sum','invalid_half'],default='valid')
    f['short']=short
    f['deep_short']=probs[:,0]
    f['deep_long']=probs[:,5]
    for j in range(6):
        f[f'bin{j}']=probs[:,j]
    f['point_si']=pd.to_numeric(f.predictions_silinearregressionforecast,errors='coerce').replace([np.inf,-np.inf],np.nan)
    for k in [3,5,8,10,14]:
        left=pd.DataFrame({'quarter':ix,'limit':ix+pd.Timedelta(minutes=k)})
        extra=[f'bin{j}' for j in range(6)]+['point_si'] if k==10 else []
        r=pd.merge_asof(left,f[['quarter','made','state','short','deep_short','deep_long']+extra],by='quarter',left_on='limit',right_on='made',allow_exact_matches=False,direction='backward').set_index('quarter')
        assert (r.made.dropna()<r.limit[r.made.notna()]).all()
        d[f'state{k}']=r.state.fillna('missing')
        d[f'age{k}']=(r.limit-r.made).dt.total_seconds()
        for col in ['short','deep_short','deep_long']:
            d[f'{col}{k}']=r[col].where(r.state=='valid')
        for col in extra:
            d[col]=r[col].where(r.state=='valid')
    return d

frames=[]
for month in MONTHS:
    frames.append(monthly(month))
    print(month,len(frames[-1]),flush=True)
panel=pd.concat(frames)
assert panel.index.is_unique
output=OUT/'quarters_reconstructed.csv.gz'
panel.to_csv(output,compression={'method':'gzip','mtime':0,'compresslevel':5})
pd.DataFrame(sources).to_csv(OUT/'raw_sources_checked.csv',index=False)
# Compare after identical CSV serialization and round-trip parsing. This tests
# exactly the panel representation consumed by the published fitting routines.
def read_panel(path):
    x=pd.read_csv(path,float_precision='round_trip',parse_dates=['quarter']).set_index('quarter').sort_index()
    assert x.index.is_unique
    return x
expected=read_panel(COMPARE)
expected=expected.loc[expected.index.strftime('%Y-%m').isin(MONTHS)]
actual=read_panel(output)
assert actual.index.equals(expected.index)
assert list(actual.columns)==list(expected.columns)
comparisons=[]
for col in actual:
    x=actual[col];y=expected[col]
    missing_count=int((x.isna()!=y.isna()).sum())
    both=x.notna()&y.notna()
    numeric=pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
    if numeric:
        delta=abs(x[both].to_numpy()-y[both].to_numpy())
        maxdiff=float(delta.max()) if len(delta) else 0.
        n_different=int(np.sum(delta!=0))
    else:
        n_different=int((x[both]!=y[both]).sum());maxdiff=None
    comparisons.append(dict(field=col,n=len(x),numeric=numeric,missingness_mismatches=missing_count,
        unequal_observed_values=n_different,max_absolute_difference=maxdiff))
checks=pd.DataFrame(comparisons)
checks.to_csv(OUT/'panel_comparison_columns.csv',index=False)
# Eligibility and label verification for the matched P8/P10 experiment.
def eligible(d):
    d=d.copy()
    for t in (8,10):
        d[f'loss{t}']=(d[f'price{t}']-d.final_price).abs()
        d[f'abs{t}']=d[f'price{t}'].abs()
        for c in ('si','ace','momentum'):d[f'X{c}{t}']=np.arcsinh(d[f'{c}{t}']/50.)
        q=d[f'short{t}'].clip(.001,.999);d[f'logit{t}']=np.log(q/(1-q))
    fields=['final_si','loss8','loss10','abs8','abs10','gap8','range8','gap10','range10']+[f'X{c}{t}' for t in (8,10) for c in ('si','momentum','ace')]+['logit8','logit10']
    mask=np.isfinite(d[fields]).all(axis=1)
    return d.loc[mask]
ae=eligible(actual);ee=eligible(expected)
assert ae.index.equals(ee.index)
labels={c:float(np.max(abs(ae[c].to_numpy()-ee[c].to_numpy()))) for c in ('loss8','loss10')}
assert max(labels.values())==0.
windowchecks=[]
windows=ROOT/'extensions/current_reference/provenance/training_windows.csv'
if windows.is_file():
    published=pd.read_csv(windows)
    for row in published.itertuples():
        T=pd.Timestamp(row.month+'-01',tz='UTC');C=T-pd.DateOffset(months=1)
        train_start=C-pd.Timedelta(days=180)
        if actual.index.min()>train_start or actual.index.max()<T+pd.DateOffset(months=1)-pd.Timedelta(minutes=15):
            continue
        tr=ae.loc[(ae.index>=train_start)&(ae.index<C-pd.Timedelta(days=30))]
        ca=ae.loc[(ae.index>=C-pd.Timedelta(days=30))&(ae.index<C)]
        te=ae.loc[(ae.index>=T)&(ae.index<T+pd.DateOffset(months=1))]
        train_digest=hashlib.sha256(tr.index.asi8.tobytes()).hexdigest()
        cal_digest=hashlib.sha256(ca.index.asi8.tobytes()).hexdigest()
        match=(train_digest==row.train_keys_sha256 and cal_digest==row.cal_keys_sha256 and len(te)==row.test_n)
        assert match
        windowchecks.append(dict(month=row.month,train_n=len(tr),cal_n=len(ca),test_n=len(te),train_keys_sha256=train_digest,cal_keys_sha256=cal_digest,published_window_match=match))
pd.DataFrame(windowchecks).to_csv(OUT/'reconstructed_training_windows.csv',index=False)
info=dict(months=MONTHS,source_bodies=len(sources),raw_records=sum(x['rows'] for x in sources),quarter_rows=len(actual),columns=len(actual.columns),
    source_panel_sha256=hashlib.sha256(COMPARE.read_bytes()).hexdigest(),ledger_sha256=hashlib.sha256(LEDGER.read_bytes()).hexdigest(),
    reconstructed_panel_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),all_source_hashes_and_record_counts_match=True,
    keys_identical=bool(actual.index.equals(expected.index)),column_order_identical=bool(list(actual.columns)==list(expected.columns)),
    missingness_mismatches=int(checks.missingness_mismatches.sum()),unequal_observed_values=int(checks.unequal_observed_values.sum()),
    maximum_numeric_absolute_difference=float(checks.max_absolute_difference.max()),matched_task_eligibility_identical=bool(ae.index.equals(ee.index)),
    matched_task_test_2026_rows=int((ae.index.year==2026).sum()),task_label_differences=labels,published_fitting_windows_verified=len(windowchecks),
    pandas=pd.__version__,numpy=np.__version__,scope='Selected historical snapshot bodies authenticated against the original uncompressed-body digests. No current-source substitution. Other months are outside this reconstruction.')
(OUT/'raw_reconstruction_verification.json').write_text(json.dumps(info,indent=2)+'\n')
print(json.dumps(info,indent=2),flush=True)
if info['missingness_mismatches'] or info['unequal_observed_values']:
    raise ValueError('Reconstructed values differ from the published panel; inspect column report')
