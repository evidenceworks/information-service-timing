"""Exploratory persistence-specific gate check. See specifications/persistence.md.

Training and test outcomes end in October 2026. The evaluator holds saved
probabilities fixed and retains every declared learner, parser and cost ratio.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ARMS = ('price_only', 't8f0', 't8f10', 't8full', 't10f0', 't10f10', 't10full')
RATIOS = (1, 4, 10, 14, 16, 20, 25, 50)
VARIANTS = ('default', 'round_trip')
LEARNERS = ('boost', 'logit')
FULL = [f'bin{i}' for i in range(6)] + ['point_si']
BASE = ['price10', 'absprice10', 'gap10', 'range10', 'distance100']
DAYS = pd.date_range('2026-01-01', '2026-10-31', tz='UTC')

def sha(path):
    with Path(path).open('rb') as s:
        return hashlib.file_digest(s, 'sha256').hexdigest()

def save(frame, path):
    frame.to_csv(path, index=False, compression={'method':'gzip', 'mtime':0} if str(path).endswith('.gz') else None)

def features(arm):
    if arm == 'price_only':
        return BASE
    h = 8 if arm.startswith('t8') else 10
    return BASE + [f'x_{c}{h}' for c in ('si', 'momentum', 'ace')] + (['logodds10'] if arm.endswith(('f10', 'full')) else []) + (FULL if arm.endswith('full') else [])

def prepare(repo, variant):
    d = pd.read_csv(repo/'data/quarters.csv.gz', parse_dates=['quarter'],
                    float_precision='round_trip' if variant == 'round_trip' else None).set_index('quarter').sort_index()
    for h in (8, 10):
        d[f'absprice{h}'] = d[f'price{h}'].abs()
        d[f'loss{h}'] = (d[f'price{h}'] - d.final_price).abs()
        for c in ('si', 'momentum', 'ace'):
            d[f'x_{c}{h}'] = np.arcsinh(d[f'{c}{h}']/50)
        p = d[f'short{h}'].clip(.001, .999)
        d[f'logodds{h}'] = np.log(p/(1-p))
    d['distance100'] = abs(d.price10 - 100)
    d['month'] = d.index.strftime('%Y-%m')
    need = ['final_si', 'loss8', 'loss10', 'absprice8', 'absprice10', 'range8', 'range10', 'gap8', 'gap10'] + [f'x_{c}{h}' for h in (8, 10) for c in ('si', 'momentum', 'ace')] + ['logodds8', 'logodds10'] + FULL
    common = d.loc[np.isfinite(d[need]).all(axis=1)].copy()
    assert common.state8.eq('valid').all() and common.state10.eq('valid').all()
    saved = pd.read_csv(repo/f'extensions/additional_comparators/product/{variant}_predictions.csv.gz', usecols=['quarter'], parse_dates=['quarter'])
    test_index = pd.DatetimeIndex(saved.quarter)
    assert common.loc['2026'].index.equals(test_index) and len(test_index) == 28202
    return common, test_index

def fit(repo, events_path, out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import sklearn
    histories = pd.read_csv(events_path, parse_dates=['quarter'])
    histories = histories.loc[histories.lag.eq(0)].set_index('quarter')
    eligible = histories.complete_history.astype(bool) & histories.validated_outcome.astype(bool) & histories.first_bin_100.ge(10)
    train_event_keys = histories.index[eligible]
    predictions, windows, memberships = [], [], []
    begin = time.monotonic()
    for variant in VARIANTS:
        common, test_keys = prepare(repo, variant)
        trainable = common.loc[common.index.intersection(train_event_keys)].copy()
        assert (trainable.final_price.gt(100).astype(int).to_numpy() == histories.loc[trainable.index, 'persistent_100'].astype(int).to_numpy()).all()
        for learner in LEARNERS:
            result = pd.DataFrame({'quarter':test_keys, 'variant':variant, 'learner':learner})
            result = result.set_index('quarter')
            for month in sorted(common.loc[test_keys, 'month'].unique()):
                T = pd.Timestamp(month + '-01', tz='UTC')
                C = T - pd.DateOffset(months=1)
                tr = trainable.loc[(trainable.index >= C-pd.Timedelta(days=180)) & (trainable.index < C-pd.Timedelta(days=30))]
                te = common.loc[test_keys].loc[lambda x:x.month.eq(month)]
                assert len(tr) > 0 and tr.index.max() < C-pd.Timedelta(days=30) < C < T
                y = tr.final_price.gt(100).astype(int)
                frequency = float(y.mean())
                result.loc[te.index, 'p_history'] = frequency
                result.loc[te.index, 'train_events'] = len(tr)
                result.loc[te.index, 'train_transient'] = int((1-y).sum())
                if learner == LEARNERS[0]:
                    memberships.append(pd.DataFrame({'quarter':tr.index, 'variant':variant, 'test_month':month, 'persistent':y.to_numpy()}))
                membership_sha = hashlib.sha256(('\n'.join(tr.index.astype(str))+'\n').encode()).hexdigest()
                for arm in ARMS:
                    columns = features(arm)
                    assert np.isfinite(tr[columns]).all().all() and np.isfinite(te[columns]).all().all()
                    single_class = y.nunique() < 2
                    if single_class:
                        prob = np.full(len(te), frequency)
                    else:
                        if learner == 'boost':
                            model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=12,
                                min_samples_leaf=50, l2_regularization=1, learning_rate=.06,
                                early_stopping=False, random_state=2511)
                        else:
                            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
                        model.fit(tr[columns], y)
                        assert np.array_equal(model.classes_, [0, 1])
                        prob = model.predict_proba(te[columns])[:,1]
                    assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
                    result.loc[te.index, 'p_'+arm] = prob
                    windows.append(dict(variant=variant, learner=learner, month=month, arm=arm,
                        train_events=len(tr), train_persistent=int(y.sum()), train_transient=int((1-y).sum()),
                        training_start=str(tr.index.min()), training_end=str(tr.index.max()),
                        planned_start=str(C-pd.Timedelta(days=180)), planned_end_exclusive=str(C-pd.Timedelta(days=30)),
                        maturity_boundary=str(C), test_start=str(te.index.min()), test_end=str(te.index.max()),
                        test_n=len(te), single_class_fallback=single_class, history_probability=frequency,
                        membership_sha256=membership_sha))
                print('fit', variant, learner, month, 'training events', len(tr), 'transient', int((1-y).sum()), flush=True)
            predictions.append(result.reset_index())
    save(pd.concat(predictions, ignore_index=True), out/'persistence_predictions.csv.gz')
    save(pd.DataFrame(windows), out/'persistence_fit_windows.csv')
    save(pd.concat(memberships, ignore_index=True), out/'persistence_training_events.csv.gz')
    receipt = dict(fits=len(windows), source_panel_sha256=sha(repo/'data/quarters.csv.gz'),
        event_histories_sha256=sha(events_path), prediction_sha256=sha(out/'persistence_predictions.csv.gz'),
        numpy=np.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__, python=sys.version.split()[0],
        seconds=round(time.monotonic()-begin, 3), max_outcome='2026-10-31', target_threshold=100,
        selection='complete first crossings with first_bin>=10, bin-end clock',
        features={a:features(a) for a in ARMS}, ratios=RATIOS,
        bootstrap_scope='conditional on the fitted scores and each ratio-specific action')
    (out/'persistence_fit_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')

def block_weights(block, draws):
    rng = np.random.default_rng(261126430 + block)
    n = len(DAYS)
    starts = rng.integers(n, size=(draws, (n+block-1)//block))
    ids = ((starts[:,:,None] + np.arange(block)) % n).reshape(draws, -1)[:,:n]
    w = np.zeros((draws, n), float)
    np.add.at(w, (np.arange(draws)[:,None], ids), 1)
    return w

def evaluate(repo, events_path, predictions_dir, out, draws=12000):
    histories = pd.read_csv(events_path, parse_dates=['quarter'])
    scores = pd.read_csv(predictions_dir/'persistence_predictions.csv.gz', parse_dates=['quarter'], float_precision='round_trip')
    assert len(scores) == 4*28202
    existing = pd.read_csv(repo/'extensions/decision_timing/reference/first_events.csv.gz', parse_dates=['quarter'])
    weights = {b:block_weights(b, draws) for b in (7, 14)}
    levels, daily_records, individual, contrasts, simultaneous, quality = [], [], [], [], [], []
    for lag in (0, 1):
        hist = histories.loc[histories.lag.eq(lag) & histories.original_matched.astype(bool)].set_index('quarter')
        assert len(hist) == (28163 if lag == 0 else 28161)
        all_events = hist.loc[hist.first_bin_100.gt(0)]
        ref = existing.loc[existing.lag.eq(lag) & existing.cohort.eq('matched') & existing.threshold.eq(100)].set_index('quarter').sort_index()
        assert all_events.index.equals(ref.index)
        assert (all_events.first_bin_100.to_numpy() == ref.first_bin.to_numpy()).all()
        assert (all_events.persistent_100.to_numpy() == ref.persistent.to_numpy()).all()
        day_den = np.bincount((hist.index.normalize()-DAYS[0]).days.to_numpy(), minlength=len(DAYS))
        denominators = {b:w@day_den for b,w in weights.items()}
        for ordering in ('score_first', 'event_first'):
            ev = all_events.loc[all_events.first_bin_100.ge(10) if ordering == 'score_first' else all_events.first_bin_100.gt(10)]
            y = ev.persistent_100.astype(bool).to_numpy()
            day = (ev.index.normalize()-DAYS[0]).days.to_numpy()
            AT, AP = int((~y).sum()), int(y.sum())
            context_rows = []
            context_daily = []
            for variant in VARIANTS:
                for learner in LEARNERS:
                    sc = scores.loc[scores.variant.eq(variant) & scores.learner.eq(learner)].set_index('quarter').loc[ev.index]
                    wide = pd.DataFrame({'quarter':ev.index, 'lag':lag, 'ordering':ordering,
                        'variant':variant, 'learner':learner, 'first_bin':ev.first_bin_100.to_numpy(), 'persistent':y.astype(int)})
                    for arm in ('history',) + ARMS:
                        p = sc['p_'+arm].to_numpy()
                        quality.append(dict(lag=lag, ordering=ordering, variant=variant, learner=learner, arm=arm,
                            events=len(ev), transient=AT, persistent=AP, brier=float(np.mean((p-y)**2)),
                            mean_probability=float(p.mean()), observed_persistent_share=float(y.mean())))
                    for r in RATIOS:
                        for arm in ('raw', 'timing_only', 'history') + ARMS:
                            if arm == 'raw': keep = np.ones(len(ev), bool)
                            elif arm == 'timing_only': keep = np.zeros(len(ev), bool)
                            else: keep = sc['p_'+arm].to_numpy() >= r/(1+r)
                            bt, bp = ~keep & ~y, ~keep & y
                            improvement = r*bt.astype(int)-bp.astype(int)
                            daily = np.bincount(day, weights=improvement, minlength=len(DAYS))
                            key = dict(lag=lag, ordering=ordering, variant=variant, learner=learner, ratio=r, arm=arm)
                            row = dict(**key, n=len(hist), open_events=len(ev), available_transient=AT, available_persistent=AP,
                                blocked_transient=int(bt.sum()), blocked_persistent=int(bp.sum()),
                                net_gain_over_forwarding=int(improvement.sum()),
                                net_gain_per1000=1000*improvement.sum()/len(hist),
                                gain_over_better_constant=int(improvement.sum()-max(0, r*AT-AP)))
                            levels.append(row)
                            context_rows.append(row)
                            context_daily.append(daily)
                            wide[f'keep_r{r}_{arm}'] = keep.astype(np.uint8)
                            daily_records.append(pd.DataFrame({'day':DAYS, 'net_gain':daily.astype(int), **key}))
                    individual.append(wide)
            rows = pd.DataFrame(context_rows)
            ds = np.asarray(context_daily).T
            keys = ['variant', 'learner', 'ratio', 'arm']
            lookup = {tuple(row[k] for k in keys):j for j,row in enumerate(context_rows)}
            boot = {b:1000*(w@ds)/denominators[b][:,None] for b,w in weights.items()}
            family = []
            for j,row in enumerate(context_rows):
                if row['arm'] not in ARMS: continue
                for comparator in ('raw', 'timing_only', 'history', 'price_only'):
                    if row['arm'] == comparator: continue
                    k = lookup[(row['variant'], row['learner'], row['ratio'], comparator)]
                    est = row['net_gain_per1000'] - context_rows[k]['net_gain_per1000']
                    cc = {k0:row[k0] for k0 in ('lag', 'ordering', 'variant', 'learner', 'ratio', 'arm')}
                    cc.update(comparator=comparator, advantage_per1000=est)
                    for b in weights:
                        delta = boot[b][:,j]-boot[b][:,k]
                        lo, hi = np.quantile(delta, [.025,.975])
                        cc[f'lo_block{b}'], cc[f'hi_block{b}'] = float(lo), float(hi)
                    contrasts.append(cc)
                    if comparator == 'price_only':
                        family.append((cc,j,k))
            assert len(family) == 192
            for b in weights:
                delta = np.column_stack([boot[b][:,j]-boot[b][:,k] for _,j,k in family])
                point = np.array([cc['advantage_per1000'] for cc,_,_ in family])
                sd = delta.std(axis=0, ddof=1)
                nonzero = sd > 1e-14
                standardized = np.zeros_like(delta)
                standardized[:,nonzero] = (delta[:,nonzero]-point[nonzero])/sd[nonzero]
                critical = float(np.quantile(abs(standardized).max(axis=1), .95))
                for jj,(cc,_,_) in enumerate(family):
                    simultaneous.append(dict(**{k:cc[k] for k in ('lag','ordering','variant','learner','ratio','arm','comparator','advantage_per1000')},
                        block_days=b, family_size=len(family), critical=critical,
                        lo=point[jj]-critical*sd[jj], hi=point[jj]+critical*sd[jj]))
    save(pd.DataFrame(levels), out/'persistence_action_counts.csv')
    save(pd.concat(daily_records, ignore_index=True), out/'persistence_daily_actions.csv.gz')
    save(pd.concat(individual, ignore_index=True), out/'persistence_individual_actions.csv.gz')
    save(pd.DataFrame(contrasts), out/'persistence_contrasts.csv')
    save(pd.DataFrame(simultaneous), out/'persistence_simultaneous.csv')
    save(pd.DataFrame(quality), out/'persistence_probability_quality.csv')
    verification = dict(action_rows=len(levels), contrast_rows=len(contrasts), simultaneous_rows=len(simultaneous),
        ratios=RATIOS, draws=draws, seeds={'7':261126437,'14':261126444},
        existing_first_event_records_verified=int(len(existing.loc[existing.cohort.eq('matched') & existing.threshold.eq(100)])),
        event_histories_sha256=sha(events_path), predictions_sha256=sha(predictions_dir/'persistence_predictions.csv.gz'),
        uncertainty='Paired circular calendar-day bootstrap conditional on fitted scores and ratio-specific actions; no fitting or selection uncertainty.')
    (out/'persistence_evaluation_receipt.json').write_text(json.dumps(verification,indent=2)+'\n')
    primary = pd.DataFrame(levels).query('lag==0 and ordering=="score_first" and variant=="default"')
    print(primary[['learner','ratio','arm','blocked_transient','blocked_persistent','gain_over_better_constant']].to_string(index=False),flush=True)
    print(verification,flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fit', action='store_true')
    p.add_argument('--predictions-dir', type=Path)
    p.add_argument('--draws', type=int, default=12000)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.fit: fit(a.repository, a.events, a.output)
    evaluate(a.repository, a.events, a.predictions_dir or a.output, a.output, a.draws)
