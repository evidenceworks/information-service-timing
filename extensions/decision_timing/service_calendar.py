"""Sharp full-calendar exclusion of a late gate relative to service withdrawal.

For a fixed completed history a perfect gate at d beats withdrawal by
cP*P - cT*E(d), where E(d) counts transient first events before eligibility.
We maximize P/E(d) jointly over compatible histories. Known signs, known final
outcomes and shared quarter endpoints are preserved. The optimization uses
integer arithmetic; each endpoint includes a reconstructed witness.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
from fractions import Fraction
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from verify_coherent_bounds import load_inputs, quarter_options, quarter_paths, optimize_linear, optimize_ratio, GRID

@lru_cache(maxsize=None)
def options_for(pattern,final,cutoff):
    options=set()
    for incoming in (0,1):
        for outgoing,first in quarter_options(pattern,incoming):
            for label in ((0,1) if final==-1 else (final,)):
                persistent=int(first>0 and label==1)
                early=int(first>0 and first<cutoff and label==0)
                options.add((incoming,outgoing,persistent,early))
    return tuple(sorted(options))

def verify_witness(patterns,finals,initial,cutoff,witness,pair):
    old=initial;P=E=AT=0;records=[]
    for q,pattern,final,transition in zip(GRID,patterns,finals,witness):
        incoming,outgoing,dp,de=transition;assert incoming==old
        found=None
        for (end,first),path in sorted(quarter_paths(pattern,incoming).items()):
            if end!=outgoing:continue
            for label in ((0,1) if final==-1 else (int(final),)):
                if (int(first>0 and label==1),int(0<first<cutoff and label==0))==(dp,de):
                    found=path,label,first;break
            if found:break
        assert found is not None
        path,label,first=found
        assert all(k==-1 or k==v for k,v in zip(pattern,path))
        replay=0;previous=incoming
        for j,now in enumerate(path,1):
            if previous==0 and now==1 and replay==0:replay=j
            previous=now
        assert replay==first and previous==outgoing
        P+=int(replay>0 and label==1);E+=int(0<replay<cutoff and label==0)
        AT+=int(replay>=cutoff and label==0)
        old=outgoing
        if -1 in pattern or final==-1:
            records.append(dict(quarter=q,incoming=incoming,outgoing=outgoing,first_bin=first,
                completed_label=label,observed_label=int(final),
                observed_pattern=''.join('?' if x==-1 else str(x) for x in pattern),
                completed_pattern=''.join(map(str,path))))
    assert (P,E)==pair and E>0
    return records,AT

def exhaustive_check():
    """Brute-force short histories independent of transition enumeration.

    Add one mandatory early transient event to keep the ratio denominator
    positive. Enumerate every unknown sign/outcome completion on two quarters.
    """
    scenarios=completions=0
    for raw in itertools.product((-1,0,1),repeat=5):
        for final in itertools.product((-1,0,1),repeat=2):
            for cutoff in (2,3):
                patterns=(raw[1:3],raw[3:5])
                options=[tuple((s,s,0,1) for s in (0,1))]+[options_for(x,y,cutoff) for x,y in zip(patterns,final)]
                best=Fraction(0)
                for path in itertools.product(*[(0,1) if z==-1 else (z,) for z in raw]):
                    for labels in itertools.product(*[(0,1) if z==-1 else (z,) for z in final]):
                        P=0;E=1
                        for segment,label in zip((path[:3],path[2:]),labels):
                            first=next((j for j in (1,2) if segment[j-1]==0 and segment[j]==1),0)
                            P+=int(first>0 and label==1);E+=int(0<first<cutoff and label==0)
                        best=max(best,Fraction(P,E));completions+=1
                pair,_,_=optimize_ratio(options,raw[0],True)
                assert Fraction(*pair)==best,(raw,final,cutoff,pair,best)
                scenarios+=1
    return dict(scenarios=scenarios,completions=completions,all_exact_ratio_maxima_verified=True)

def independent_export_replay(out,prices,finals,initial):
    frame=pd.read_csv(out/'service_calendar_bounds.csv',float_precision='round_trip')
    witnesses=pd.read_csv(out/'service_calendar_witnesses.csv.gz',dtype={'completed_pattern':str,'observed_pattern':str},parse_dates=['quarter'])
    checked=0
    for row in frame.itertuples(index=False):
        mask=(witnesses.deadline==row.deadline)&(witnesses.ordering==row.ordering)
        selected=witnesses.loc[mask]
        sides=np.where(np.isfinite(prices),prices>100,-1).astype(int);ys=finals.copy()
        ix=GRID.get_indexer(selected.quarter);assert (ix>=0).all() and len(set(ix))==len(ix)
        for i,w in zip(ix,selected.itertuples(index=False)):
            path=np.array(list(map(int,w.completed_pattern)))
            assert ((sides[i]==-1)|(sides[i]==path)).all()
            assert ys[i]==-1 or ys[i]==w.completed_label
            sides[i]=path;ys[i]=w.completed_label
        assert (sides>=0).all() and (ys>=0).all()
        previous=np.r_[initial,sides[:-1,-1]];first=np.zeros(len(GRID),int)
        assert np.array_equal(previous[ix],selected.incoming)
        for j in range(14):
            hit=(previous==0)&(sides[:,j]==1)&(first==0);first[hit]=j+1;previous=sides[:,j]
        cutoff=row.deadline+(row.ordering=='event_first')
        P=int(((first>0)&(ys==1)).sum());E=int(((first>0)&(first<cutoff)&(ys==0)).sum())
        assert (P,E)==(row.witness_persistent,row.witness_early_transient)
        assert np.array_equal(first[ix],selected.first_bin)
        checked+=1
    return dict(exported_calendars_replayed=checked,quarter_paths_replayed=checked*len(GRID),
        observed_signs_and_labels_preserved=True,shared_endpoints_preserved=True)

def run(repo,out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    minute,panel,sources=load_inputs(repo)
    prices=minute.reindex(GRID).reindex(columns=range(1,15)).to_numpy(float)
    valid=panel.final_status.eq('validated').to_numpy()&np.isfinite(panel.final_price.to_numpy())
    finals=np.where(valid,panel.final_price.to_numpy()>100,-1).astype(int)
    patterns=[tuple(row) for row in np.where(np.isfinite(prices),prices>100,-1).astype(int)]
    initial_price=minute.loc[GRID[0]-pd.Timedelta(minutes=15),14]
    assert np.isfinite(initial_price);initial=int(initial_price>100)
    records=[];all_witness=[];grid=[]
    # Two evaluated deadlines, both within-bin orderings. Other threshold/lag
    # bounds remain in the preserved history; no untested extrapolation is made.
    for d,order in itertools.product((5,10),('score_first','event_first')):
        cutoff=d+(order=='event_first')
        options=[options_for(p,int(y),cutoff) for p,y in zip(patterns,finals)]
        pair,it,witness=optimize_ratio(options,initial,True,True)
        w,at=verify_witness(patterns,finals,initial,cutoff,witness,pair)
        assert at>0 # The oracle also strictly beats forwarding at the boundary.
        maxp,_=optimize_linear(options,initial,(0,1),True)
        mine,_=optimize_linear(options,initial,(1,0),True)
        row=dict(deadline=d,ordering=order,calendar_quarters=len(GRID),
            witness_persistent=pair[0],witness_early_transient=pair[1],witness_open_transient=at,
            exact_exclusion_ratio=str(Fraction(*pair)),exclusion_ratio=pair[0]/pair[1],
            maximum_persistent=maxp[0],minimum_early_transient=mine[1],iterations=it,
            equality_allows_oracle_tie=True,nonnegative_candidate_cost=True,withdrawal_cost=0)
        # The ratio witness simultaneously attains both marginal extrema.
        # This establishes the reported sharp linear ceiling for every pair
        # of nonnegative penalties, not merely the sampled ratio grid.
        assert pair==(maxp[0],mine[1]),(d,order,pair,maxp,mine)
        records.append(row)
        all_witness.extend(dict(deadline=d,ordering=order,**x) for x in w)
        for ratio in (1,4,10,14,16,20,25,50):
            gain,w_=optimize_linear(options,initial,(ratio,1),True,True)
            # Witness feasibility is checked for every reported weighted bound.
            _,_=verify_witness(patterns,finals,initial,cutoff,w_,gain)
            grid.append(dict(deadline=d,ordering=order,ratio=ratio,
                maximum_oracle_gain_over_withdrawal=gain[0]-ratio*gain[1],
                attaining_persistent=gain[0],attaining_early_transient=gain[1]))
        print('Verified calendar',d,order,str(Fraction(*pair)),flush=True)
    pd.DataFrame(records).to_csv(out/'service_calendar_bounds.csv',index=False)
    pd.DataFrame(all_witness).to_csv(out/'service_calendar_witnesses.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(grid).to_csv(out/'service_calendar_grid.csv',index=False)
    replay=independent_export_replay(out,prices,finals,initial)
    brute=exhaustive_check()
    receipt=dict(status='PASS',sources=sources,settings=len(records),weighted_bound_checks=len(grid),
        witness_unknown_quarter_rows=len(all_witness),export_replay=replay,exhaustive_check=brute,
        cutoff='Nominal bin-end clock, threshold 100 EUR/MWh, outcomes through 2026-10-31',
        sharp_uniform_ratio_exclusion=True,seconds=round(time.monotonic()-started,3))
    (out/'service_calendar_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='sources'},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repository',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();run(args.repository.resolve(),args.output_dir.resolve())
