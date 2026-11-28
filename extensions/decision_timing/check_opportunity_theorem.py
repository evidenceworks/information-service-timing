"""Exact finite checks complementing the analytical proof in methods.md."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

def check():
    configurations=0;ratios=0;strict_criteria=0;cost_maxima=0
    for AT,AP in product(range(7),repeat=2):
        for BT,BP in product(range(AT+1),range(AP+1)):
            for ct,cp,cs,cj in product([F(0),F(1,2),F(1),F(7)], [F(0),F(1,2),F(1)], [F(0),F(1,3),F(2)], [F(0),F(1,2),F(2)]):
                best_simple=max(F(0),ct*AT-cp*AP-cs)
                gain=ct*BT-cp*BP-cj-best_simple
                ceiling=min(ct*AT,cp*AP+cs)-cj
                assert gain<=ceiling
                oracle=ct*AT-cj-best_simple
                assert oracle==ceiling
                configurations+=1
            if AT>0:
                for cp,cs,cj in product([F(1,2),F(1)],[F(0),F(1,3),F(2)],[F(0),F(1,2),F(2)]):
                    r0=(AP+cs/cp)/AT
                    maximum=cp*(F(BT*AP,AT)-BP)+F(BT,AT)*cs-cj
                    def value(r):return cp*(r*BT-BP)-cj-max(F(0),cp*(r*AT-AP)-cs)
                    assert value(r0)==maximum
                    for r in [F(0),r0/2,r0,r0+F(1),r0+F(100)]:
                        assert value(r)<=maximum
                        ratios+=1
                    cost_maxima+=1
            if AT>0 and AP>0:
                discriminatory=F(BT,AT)>F(BP,AP)
                strict=(BT>0 and BP<AP and (BT==AT or F(BP,BT)<F(AP-BP,AT-BT)))
                assert discriminatory==strict
                strict_criteria+=1
    return {'status':'PASS','ceiling_and_oracle_configurations':configurations,
            'positive_class_discrimination_checks':strict_criteria,
            'gate_cost_maxima':cost_maxima,'ratio_checks':ratios,
            'arithmetic':'Exact rational arithmetic; finite checks complement the general algebraic proof.',
            'edge_cases':'Zero transient or persistent opportunities; zero penalties; identity forwarding or suppress-all actions; positive and unequal nonnegative costs.'}

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    receipt=check();a.output.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
