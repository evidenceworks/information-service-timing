"""Descriptive statistics for the matched current-price cohort."""
from pathlib import Path
import argparse
import pandas as pd

def run(repository,output):
    p=pd.read_csv(repository/'data/quarters.csv.gz',float_precision='round_trip').set_index('quarter')
    keys=pd.read_csv(repository/'extensions/current_reference/data/matched_target_predictions_2026.csv.gz',usecols=['quarter','loss10'],float_precision='round_trip').set_index('quarter'); assert keys.index.is_unique and len(keys)==28202
    x=p.loc[keys.index].copy(); x['loss10']=(x.price10-x.final_price).abs(); assert (x.loss10-keys.loss10).abs().max()<1e-8
    specs=[('price10','Minute-10 price indication','EUR/MWh'),('final_price','Validated settlement price','EUR/MWh'),('loss10','Absolute discrepancy, minute 10','EUR/MWh'),('gap10','Minute-10 absolute quote gap','EUR/MWh'),('range10','Minute-10 three-minute price range','EUR/MWh')]
    for key,label in [('si','Cumulative SI through minute '),('momentum','Recent SI movement at minute '),('ace','Area control error at minute '),('short','Official short probability, cutoff ')]:
        for h in (8,10): specs.append((key+str(h),label+str(h),'Probability' if key=='short' else 'MW'))
    rows=[]
    for field,measure,unit in specs:
        v=x[field]; assert v.notna().all(); rows.append(dict(field=field,measure=measure,unit=unit,n=len(v),mean=v.mean(),sd=v.std(ddof=1),median=v.median(),p10=v.quantile(.1),p90=v.quantile(.9),min=v.min(),max=v.max()))
    output.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(output,index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--repository',type=Path,required=True);a.add_argument('--output',type=Path,required=True);b=a.parse_args();run(b.repository,b.output)
