"""Reconstruct complete first-event histories for earlier-event model fitting.

Keeps every quarter January 2025 through October 2026, with a December 2024
predecessor.  Missing paths get first_bin=-1, while complete paths with no
crossing get zero.  The original matched population is flagged separately.
Source retrieval and saved model scores are untouched.
"""
from pathlib import Path
import argparse
import hashlib
import json
import lzma
import numpy as np
import pandas as pd

THRESHOLDS=(0,100,150,200,300,500,1000)

def build(repo,out):
    out.mkdir(parents=True,exist_ok=True)
    months=pd.period_range('2024-12','2026-10',freq='M').astype(str)
    pieces=[]; sources=[]
    for mo in months:
        path=repo/'source_snapshots'/f'ods133_{mo}.json.xz'
        raw=path.read_bytes()
        rows=pd.DataFrame(json.loads(lzma.decompress(raw)))
        t=pd.to_datetime(rows.datetime,utc=True); q=pd.to_datetime(rows.quarterhour,utc=True)
        assert not t.duplicated().any()
        assert t.dt.floor('15min').equals(q)
        pieces.append(pd.DataFrame({'quarter':q,'bin':t.dt.minute%15+1,'price':rows.imbalanceprice}))
        sources.append({'file':str(path.relative_to(repo)),'sha256':hashlib.sha256(raw).hexdigest(),'rows':len(rows)})
    minute=pd.concat(pieces).pivot(index='quarter',columns='bin',values='price')
    grid=pd.date_range('2025-01-01','2026-11-01',freq='15min',inclusive='left',tz='UTC')
    completegrid=pd.date_range('2024-12-01','2026-11-01',freq='15min',inclusive='left',tz='UTC')
    minute=minute.reindex(completegrid).reindex(columns=range(1,16))
    panel=pd.read_csv(repo/'data/quarters.csv.gz',parse_dates=['quarter']).set_index('quarter').reindex(grid)
    pred=pd.read_csv(repo/'extensions/additional_comparators/product/default_predictions.csv.gz',usecols=['quarter'],parse_dates=['quarter'])
    reference=pd.read_csv(repo/'extensions/decision_timing/reference/first_events.csv.gz',parse_dates=['quarter']).query('cohort=="matched"')
    outs=[];counts=[];verified=0
    for lag in (0,1):
        last=14-lag
        vals=minute.loc[grid,1:last].to_numpy(float)
        prev=minute[last].shift().reindex(grid).to_numpy(float)
        complete=np.isfinite(vals).all(axis=1)&np.isfinite(prev)
        valid=panel.final_status.eq('validated').to_numpy()&np.isfinite(panel.final_price.to_numpy())
        match=complete&valid&grid.isin(pred.quarter)&(grid!=pd.Timestamp('2026-01-01',tz='UTC'))
        frame=pd.DataFrame({'quarter':grid,'lag':lag,'complete_history':complete,
            'validated_outcome':valid,'original_matched':match,
            'predecessor_price':prev,'price10':minute.loc[grid,10].to_numpy(float),
            'final_price':panel.final_price.to_numpy(float)})
        for threshold in THRESHOLDS:
            side=vals<0 if threshold==0 else vals>threshold
            side0=prev<0 if threshold==0 else prev>threshold
            before=np.column_stack([side0,side[:,:-1]])
            cross=side&~before
            first=np.where(cross.any(axis=1),cross.argmax(axis=1)+1,0)
            first=np.where(complete,first,-1)
            persistent=panel.final_price.to_numpy()<0 if threshold==0 else panel.final_price.to_numpy()>threshold
            frame[f'first_bin_{threshold}']=first
            frame[f'persistent_{threshold}']=np.where(valid,persistent.astype(int),-1)
            ix=match&(first>0)
            actual=pd.DataFrame({'quarter':grid[ix],'lag':lag,'threshold':threshold,'first_bin':first[ix],
                                'persistent':persistent[ix].astype(int)})
            expected=reference.loc[reference.lag.eq(lag)&reference.threshold.eq(threshold),actual.columns]
            pd.testing.assert_frame_equal(actual.reset_index(drop=True),expected.sort_values('quarter').reset_index(drop=True),check_dtype=False)
            verified+=len(actual)
            for year in (2025,2026):
                use=(grid.year==year)&complete&valid
                counts.append({'year':year,'lag':lag,'threshold':threshold,'complete_validated':int(use.sum()),
                    'events':int((use&(first>0)).sum()),'late_events':int((use&(first>=10)).sum()),
                    'late_transient':int((use&(first>=10)&~persistent).sum()),
                    'late_persistent':int((use&(first>=10)&persistent).sum()),
                    'original_matched':int((use&match).sum())})
        outs.append(frame)
    result=pd.concat(outs,ignore_index=True)
    result.to_csv(out/'event_histories_2025_2026.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(counts).to_csv(out/'event_history_cohorts.csv',index=False)
    receipt=dict(status='PASS',quarters_per_clock=len(grid),rows=len(result),original_matched_event_rows_exact=verified,
        sources=sources,scope='Historical full paths with archived final labels; first_bin=-1 means incomplete, zero means no event. original_matched reproduces the earlier matched cohort without the first 2026 predecessor. Neither fitted scores nor later outcomes enter reconstruction.')
    (out/'event_history_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(pd.DataFrame(counts).query('threshold==100').to_string(index=False))
    print('Verified original event rows:',verified)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repository',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();build(a.repository.resolve(),a.output.resolve())
