"""Estimand and fixed-policy diagnostics; no fitting and no observations after October 2026.

1. Replace the price being scored, preserving every original P8 rank-70 mask.
2. Compare two frozen prior-quantile action vectors under all nonnegative penalties.
These diagnostics do not alter the original factorial estimand or scores.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

TAGS = ['t8f0', 't8f8', 't8f10', 't10f0', 't10f8', 't10f10']
SEED = 825110
DRAWS = 12000

def read(root: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(root / name, float_precision='round_trip')
    frame['quarter'] = pd.to_datetime(frame['quarter'], utc=True)
    frame = frame.set_index('quarter').sort_index()
    if not frame.index.is_unique:
        raise ValueError(f'Duplicate quarter keys: {name}')
    return frame

def weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n, (DRAWS, (n+6)//7))
    indices = ((starts[..., None] + np.arange(7)) % n).reshape(DRAWS, -1)[:, :n]
    result = np.zeros((DRAWS, n), dtype=np.int16)
    np.add.at(result, (np.arange(DRAWS)[:, None], indices), 1)
    return result

def run(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    all_scores = read(root, 'data/relative_timing.csv.gz')
    scores = all_scores.loc[all_scores.index.year == 2026]
    panel = read(root, 'data/quarters.csv.gz').loc[scores.index]
    assert len(all_scores) == 53791 and len(scores) == 28204
    assert scores.index.max() < pd.Timestamp('2026-11-01', tz='UTC')
    assert panel[['price8', 'price10', 'final_price']].notna().all().all()
    e8 = (panel.price8-panel.final_price).abs()
    e10 = (panel.price10-panel.final_price).abs()
    np.testing.assert_allclose(e8, scores.loss, atol=1e-10, rtol=1e-12)
    rows = []
    for tag in TAGS:
        keep = scores['k_'+tag].astype(bool)
        # Reconstruct the original monthly actions independently.
        rebuilt = pd.Series(False, index=scores.index)
        for _, group in scores.groupby('month', sort=True):
            order = np.lexsort((-group.index.asi8, group['r_'+tag].to_numpy()))
            rebuilt.loc[group.index[order[:round(.7*len(group))]]] = True
        assert np.array_equal(keep, rebuilt)
        assert keep.sum() == 19743
        daily = pd.DataFrame({'numerator': keep*(e8-e10), 'denominator': keep.astype(int)}).resample('D').sum()
        boot = weights(len(daily)) @ daily.to_numpy()
        lo, hi = np.quantile(boot[:,0]/boot[:,1], [.025,.975])
        rows.append(dict(tag=tag, n=len(scores), retained=int(keep.sum()), p8_mae=float(e8[keep].mean()), p10_mae=float(e10[keep].mean()), substitution_gain=float((e8-e10)[keep].mean()), lo7=float(lo), hi7=float(hi), p8_tail100=int((e8[keep]>100).sum()), p10_tail100=int((e10[keep]>100).sum()), seed=SEED, draws=DRAWS))
    pd.DataFrame(rows).to_csv(out/'reference_substitution.csv', index=False)
    pd.DataFrame([dict(n=len(scores), unchanged=int(panel.price8.eq(panel.price10).sum()), changed=int(panel.price8.ne(panel.price10).sum()), p8_mae=e8.mean(), p10_mae=e10.mean(), substitution_gain=(e8-e10).mean(), p10_better=int((e10<e8).sum()), equal_error=int(e10.eq(e8).sum()), p10_worse=int((e10>e8).sum()))]).to_csv(out/'reference_substitution_context.csv', index=False)
    rows=[]
    for variant in ['default', 'roundtrip']:
        p = read(root, f'data/prior_{variant}_predictions.csv.gz')
        assert p.index.equals(scores.index)
        np.testing.assert_allclose(p.loss, e8, atol=1e-10, rtol=1e-12)
        a = p.prior_t8f10.astype(bool)  # Add forecast to older local telemetry.
        r = p.prior_t10f0.astype(bool)  # Refresh local telemetry without forecast.
        n = len(p)
        alpha = float((p.loss[a].sum()-p.loss[r].sum())/n)
        beta = float((r.sum()-a.sum())/n)
        # For unchanged masks, L_lambda(augment)-L_lambda(refresh)=alpha+beta*lambda.
        for penalty in [0, 5, 10, 15, 20, 40, 100]:
            observed = np.where(a,p.loss,penalty).mean()-np.where(r,p.loss,penalty).mean()
            assert np.isclose(observed, alpha+beta*penalty, atol=1e-12, rtol=1e-12)
        rows.append(dict(variant=variant,n=n,augment_retained=int(a.sum()),refresh_retained=int(r.sum()),augment_error_sum=float(p.loss[a].sum()),refresh_error_sum=float(p.loss[r].sum()),alpha=alpha,beta=beta,advantage_at_15=alpha+15*beta,empirical_positive_all_nonnegative_penalties=bool(alpha>0 and beta>=0)))
    pd.DataFrame(rows).to_csv(out/'fixed_policy_loss_boundary.csv', index=False)
    sources=['data/quarters.csv.gz','data/relative_timing.csv.gz','data/prior_default_predictions.csv.gz','data/prior_roundtrip_predictions.csv.gz']
    info=dict(analysis='Exploratory estimand and policy diagnostics, fixed scores and actions; no model fitting',last_evaluation_quarter=str(scores.index.max()),bootstrap='Paired circular seven-calendar-day blocks; separate fixed-mask numerator and denominator, 12000 draws',seed=SEED, input_sha256={s:hashlib.file_digest((root/s).open('rb'),'sha256').hexdigest() for s in sources}, notes=['Price substitution changes the reference being scored; it is not the original fixed-P8 factorial estimand.','All-penalty statement is finite-sample algebra for the two unchanged prior-quantile action vectors, not uniform inference or dominance of reoptimized rules.'])
    (out/'scope_diagnostics.json').write_text(json.dumps(info,indent=2)+'\n')
    print(pd.read_csv(out/'reference_substitution.csv').to_string(index=False))
    print(pd.read_csv(out/'fixed_policy_loss_boundary.csv').to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();run(args.root,args.output or args.root/'results')
