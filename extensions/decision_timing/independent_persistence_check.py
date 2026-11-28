"""Independent source-to-fit and probability-to-action checks for new gates."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARMS=['price_only','t8f0','t8f10','t8full','t10f0','t10f10','t10full']
RATIOS=[1,4,10,14,16,20,25,50]

def run(repo,histories,prediction,out):
    begin=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    hist=pd.read_csv(histories,parse_dates=['quarter']).set_index(['quarter','lag'])
    h0=hist.xs(0,level='lag')
    scores=pd.read_csv(prediction/'persistence_predictions.csv.gz',parse_dates=['quarter'],float_precision='round_trip')
    members=pd.read_csv(prediction/'persistence_training_events.csv.gz',parse_dates=['quarter'])
    windows=pd.read_csv(prediction/'persistence_fit_windows.csv')
    level=pd.read_csv(prediction/'persistence_action_counts.csv')
    assert not scores.duplicated(['quarter','variant','learner']).any()
    comparisons=[];actionchecks=0;refits=0;membershipchecks=0;maxdiff=0.0
    train_history=h0.index[h0.complete_history&h0.validated_outcome&(h0.first_bin_100>=10)]
    for variant in ('default','round_trip'):
        panel=pd.read_csv(repo/'data/quarters.csv.gz',parse_dates=['quarter'],
            float_precision='round_trip' if variant=='round_trip' else None).set_index('quarter').sort_index()
        base=pd.DataFrame(index=panel.index)
        base['price10']=panel.price10
        base['absprice10']=panel.price10.abs()
        base['gap10']=panel.gap10
        base['range10']=panel.range10
        base['distance100']=abs(panel.price10-100)
        for cut in (8,10):
            for v in ('si','momentum','ace'):
                base[f'{v}{cut}']=np.arcsinh(panel[f'{v}{cut}']/50)
        for cut in (8,10):
            probability=panel[f'short{cut}'].clip(.001,.999)
            base[f'logodds{cut}']=np.log(probability/(1-probability))
        for c in [f'bin{i}' for i in range(6)]+['point_si']:base[c]=panel[c]
        # Independently form the original common eligibility requirements.
        extra=panel[['final_si','final_price','price8','range8','gap8']]
        common=np.isfinite(base).all(axis=1)&np.isfinite(extra).all(axis=1)
        eligible=base.index[common]
        saved2026=pd.DatetimeIndex(scores.query('variant==@variant and learner=="boost"').quarter)
        assert eligible[(eligible.year==2026)].equals(saved2026)
        for month in pd.period_range('2026-01','2026-10',freq='M').astype(str):
            teststart=pd.Timestamp(month+'-01',tz='UTC')
            maturity=teststart-pd.DateOffset(months=1)
            start=maturity-pd.Timedelta(days=180);end=maturity-pd.Timedelta(days=30)
            training=eligible.intersection(train_history)
            training=training[(training>=start)&(training<end)]
            supplied=members.query('variant==@variant and test_month==@month').quarter
            assert training.equals(pd.DatetimeIndex(supplied))
            target=panel.loc[training,'final_price'].gt(100).astype(int)
            assert np.array_equal(target,h0.loc[training,'persistent_100'])
            freq=float(target.mean());membershipchecks+=1
            test=saved2026[saved2026.strftime('%Y-%m')==month]
            for learner in ('boost','logit'):
                sc=scores.query('variant==@variant and learner==@learner').set_index('quarter').loc[test]
                np.testing.assert_array_equal(sc.p_history,np.repeat(freq,len(test)))
                for arm in ARMS:
                    cols=['price10','absprice10','gap10','range10','distance100']
                    if arm!='price_only':
                        cut=8 if arm.startswith('t8') else 10
                        cols += [f'{v}{cut}' for v in ('si','momentum','ace')]
                        if arm.endswith(('f10','full')):cols+=['logodds10']
                        if arm.endswith('full'):cols += [f'bin{i}' for i in range(6)]+['point_si']
                    if target.nunique()==1:pred=np.repeat(freq,len(test))
                    else:
                        if learner=='boost':
                            model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,
                                min_samples_leaf=50,l2_regularization=1,learning_rate=.06,
                                early_stopping=False,random_state=2511)
                        else:model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
                        model.fit(base.loc[training,cols],target)
                        pred=model.predict_proba(base.loc[test,cols])[:,1]
                    difference=float(np.max(np.abs(pred-sc['p_'+arm].to_numpy())))
                    assert difference<=1e-14,(variant,learner,month,arm,difference)
                    maxdiff=max(maxdiff,difference);refits+=1
                    row=windows.query('variant==@variant and learner==@learner and month==@month and arm==@arm').iloc[0]
                    assert row.train_events==len(training) and row.train_transient==(1-target).sum()
                    comparisons.append(dict(variant=variant,learner=learner,month=month,arm=arm,
                        train_events=len(training),train_transient=int((1-target).sum()),test_n=len(test),
                        max_probability_difference=difference,latest_train=str(training.max()),test_start=str(test.min())))
        for lag in (0,1):
            hh=hist.xs(lag,level='lag')
            hh=hh.loc[hh.original_matched]
            for order in ('score_first','event_first'):
                ee=hh.loc[hh.first_bin_100>=(10 if order=='score_first' else 11)]
                y=ee.persistent_100.to_numpy(bool)
                for learner in ('boost','logit'):
                    ss=scores.query('variant==@variant and learner==@learner').set_index('quarter').loc[ee.index]
                    for ratio in RATIOS:
                        for arm in ['raw','timing_only','history']+ARMS:
                            block=np.zeros(len(ee),bool) if arm=='raw' else np.ones(len(ee),bool) if arm=='timing_only' else ss['p_'+arm].to_numpy()<ratio/(ratio+1)
                            transient=int((block&~y).sum());persistent=int((block&y).sum())
                            net=ratio*transient-persistent
                            row=level.query('lag==@lag and ordering==@order and variant==@variant and learner==@learner and ratio==@ratio and arm==@arm').iloc[0]
                            assert transient==row.blocked_transient and persistent==row.blocked_persistent
                            assert net==row.net_gain_over_forwarding
                            assert len(hh)==row.n and len(ee)==row.open_events
                            assert row.gain_over_better_constant==net-max(0,ratio*(~y).sum()-y.sum())
                            actionchecks+=1
    pd.DataFrame(comparisons).to_csv(out/'independent_refit_comparisons.csv',index=False)
    result=dict(status='PASS',independent_refits=refits,source_training_membership_checks=membershipchecks,
        independent_action_rows=actionchecks,maximum_probability_difference=maxdiff,
        seconds=round(time.monotonic()-begin,3),source='Independent feature assembly, chronological event membership, model fits and rule evaluation; no import of persistence_check.py.',
        prediction_sha256=hashlib.sha256((prediction/'persistence_predictions.csv.gz').read_bytes()).hexdigest())
    (out/'independent_persistence_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repository',type=Path,required=True);cli.add_argument('--histories',type=Path,required=True)
    cli.add_argument('--predictions',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();run(a.repository.resolve(),a.histories.resolve(),a.predictions.resolve(),a.output.resolve())
