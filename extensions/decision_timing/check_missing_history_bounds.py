"""Exhaustive small-state validation of the alert-history outer bounds."""
import argparse, importlib.util, itertools, json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('decision_timing_replay',HERE/'reproduce.py')
replay=importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
possible_first_bins=replay.possible_first_bins

def assignments(pattern):
    return itertools.product(*[(0,1) if v==2 else (v,) for v in pattern])

def first(seq):
    return next((j for j in range(1,len(seq)) if seq[j-1]==0 and seq[j]==1),0)

def main(output):
    scenarios=0; completions=0; first_sets=0
    # All three-valued observation patterns for one predecessor and four prices.
    for pattern in itertools.product(range(3),repeat=5):
        values=[np.nan if v==2 else 200*v for v in pattern]
        expected={first(x) for x in assignments(pattern)}
        actual=possible_first_bins(values[1:],values[0],100)
        assert actual==expected,(pattern,actual,expected)
        first_sets+=1
    # Two adjacent three-reading quarters share one boundary price. The outer
    # bound relaxes that dependency; brute force retains it. Each final label
    # can also be known persistent, known transient or unknown.
    for prices in itertools.product(range(3),repeat=7):
        raw=[np.nan if x==2 else 200*x for x in prices]
        possible=[possible_first_bins(raw[1:4],raw[0],100),possible_first_bins(raw[4:7],raw[3],100)]
        price_completions=[(first(x[:4]),first(x[3:])) for x in assignments(prices)]
        for finals in itertools.product(range(3),repeat=2):
            final_completions=list(assignments(finals))
            for strict in (False,True):
                counts=dict(ep=0,lp=0,er=0,lr=0)
                late=lambda t: t>0 and (t>2 if strict else t>=2)
                for allowed,y in zip(possible,finals):
                    if y==1:continue
                    ep=any(t>0 and not late(t) for t in allowed)
                    lp=any(late(t) for t in allowed)
                    required=0 not in allowed and y==0
                    counts['ep']+=ep;counts['lp']+=lp
                    counts['er']+=required and ep and not lp
                    counts['lr']+=required and lp and not ep
                lower=counts['lr']/(counts['lr']+counts['ep']) if counts['lr']+counts['ep'] else 0
                upper=counts['lp']/(counts['lp']+counts['er']) if counts['lp']+counts['er'] else 1
                for events in price_completions:
                    for yy in final_completions:
                        transient=[t for t,y in zip(events,yy) if t>0 and y==0]
                        if transient:
                            ratio=sum(late(t) for t in transient)/len(transient)
                            assert lower-1e-15<=ratio<=upper+1e-15,(prices,finals,strict,lower,ratio,upper)
                        completions+=1
                scenarios+=1
    receipt=dict(first_event_observation_patterns=first_sets,two_quarter_observation_and_ordering_scenarios=scenarios,coherent_price_outcome_completions_checked=completions,all_first_sets_exact=True,all_global_ratios_within_outer_bounds=True,dependent_adjacent_endpoint_preserved_in_brute_force=True)
    print(json.dumps(receipt,indent=2))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/decision_timing/missing_history_bound_check.json')
    args=parser.parse_args()
    output=args.output.resolve()
    if output.is_relative_to(ROOT) and output.relative_to(ROOT).parts[0]!='outputs':
        parser.error('Outputs inside the repository must be below outputs/.')
    main(output)
