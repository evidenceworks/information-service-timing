"""Counterfactual crossing-alert replay. See PROTOCOL.md for clocks and populations."""
import argparse
import json
import lzma
import os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARMS = ['raw','price_only','t8f0','t8f10','t8full','t10f0','t10f10','t10full']
THRESHOLDS = [0,100,150,200,300,500,1000]

def source_prices():
    pieces = []
    for month in range(1,11):
        src = REPO / 'source_snapshots' / f'ods133_2026-{month:02d}.json.xz'
        with lzma.open(src) as stream:
            data = pd.DataFrame(json.load(stream))
        t = pd.to_datetime(data.datetime, utc=True)
        q = pd.to_datetime(data.quarterhour, utc=True)
        assert t.is_unique and t.dt.floor('15min').equals(q)
        pieces.append(pd.DataFrame(dict(q=q, minute=t.dt.minute % 15 + 1,
                                        price=data.imbalanceprice)))
    grid = pd.date_range('2026-01-01','2026-11-01',inclusive='left',freq='15min',tz='UTC')
    return pd.concat(pieces).pivot(index='q',columns='minute',values='price').reindex(grid)

def block_weights():
    rng = np.random.default_rng(2611264)
    starts = rng.integers(304,size=(12000,44))
    days = ((starts[:,:,None]+np.arange(7))%304).reshape(12000,-1)[:,:304]
    weights = np.zeros((12000,304),float)
    np.add.at(weights,(np.arange(12000)[:,None],days),1)
    return weights

def replay(out):
    out.mkdir(parents=True,exist_ok=True)
    minute = source_prices()
    panel = pd.read_csv(REPO/'data/quarters.csv.gz',index_col='quarter',parse_dates=True)
    preds = {v: pd.read_csv(REPO/'extensions/additional_comparators/product'/f'{v}_predictions.csv.gz',
                            index_col='quarter',parse_dates=True) for v in ['default','round_trip']}
    matched = preds['default'].index
    assert len(matched)==28202 and matched.equals(preds['round_trip'].index)
    np.testing.assert_allclose(minute.loc[matched,10],panel.loc[matched,'price10'])
    levels,intervals,months,events = [],[],[],[]
    weights = block_weights()
    for lag in (0,1):
        last = 14-lag
        readings = minute.loc[:,1:last]
        previous = readings.shift(1,axis=1)
        previous[1] = readings[last].shift()
        complete = readings.notna().all(axis=1) & previous[1].notna()
        ix = matched[complete.loc[matched]]
        n = len(ix)
        outcome = panel.loc[ix,'final_price'].to_numpy()
        assert np.isfinite(outcome).all()
        day = ix.dayofyear.to_numpy()-1
        den = weights @ np.bincount(day,minlength=304).astype(float)
        for threshold in THRESHOLDS:
            above = threshold > 0
            crossing = ((previous<=threshold)&(readings>threshold) if above else
                        (previous>=0)&(readings<0)).loc[ix].to_numpy()
            first = np.where(crossing.any(axis=1),crossing.argmax(axis=1)+1,0)
            active = first>0
            persistent = (outcome>threshold if above else outcome<0) & active
            eligible_gate = first>=10
            events.append(pd.DataFrame(dict(quarter=ix,lag=lag,threshold=threshold,
                              first_bin=first,persistent=persistent.astype(int))).loc[active])
            for variant,d in preds.items():
                losses = {}
                for arm in ARMS:
                    allow = np.ones(n,bool) if arm=='raw' else d.loc[ix,'prior10_'+arm].to_numpy(bool)
                    blocked = eligible_gate & ~allow
                    bp = blocked & persistent
                    bt = blocked & ~persistent
                    transient = active & ~persistent & ~blocked
                    losses[arm] = (transient.astype(int)+bp)
                    matrix = pd.DataFrame(dict(n=np.ones(n,int),events=active,before=(first>0)&(first<10),
                        at_gate=first==10,after=first>10,persistent=persistent,
                        blocked_persistent=bp,blocked_transient=bt,delivered_transient=transient),index=ix)
                    key=dict(lag=lag,threshold=threshold,variant=variant,arm=arm)
                    levels.append(dict(**key,**matrix.sum().astype(int).to_dict()))
                    months.append(matrix.groupby(ix.strftime('%Y-%m')).sum().rename_axis('month')
                                  .reset_index().assign(**key))
                for arm in ['raw','price_only','t8f10','t8full']:
                    delta = losses[arm]-losses['t10f0']
                    daily = np.bincount(day,weights=delta,minlength=304)
                    draws = 1000*(weights@daily)/den
                    lo,hi = np.quantile(draws,[.025,.975])
                    intervals.append(dict(lag=lag,variant=variant,threshold=threshold,comparator=arm,
                       n=n,per1000=1000*delta.mean(),lo=lo,hi=hi))
    for name,frame in [('levels',pd.DataFrame(levels)),('paired',pd.DataFrame(intervals)),
                       ('monthly',pd.concat(months)),('first_events',pd.concat(events))]:
        frame.to_csv(out/(name+('.csv.gz' if name=='first_events' else '.csv')),index=False,
            compression={'method':'gzip','mtime':0} if name=='first_events' else None)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    replay(cli.parse_args().output)
