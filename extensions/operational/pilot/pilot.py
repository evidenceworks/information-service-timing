"""Exploratory decision-agreement comparison of fixed price-screening policies.

This uses the released local inputs and performs no model fit.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[3])
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
repo=args.repository.resolve();out=args.output_dir.resolve()
if out==repo or (out.is_relative_to(repo) and out.relative_to(repo).parts[0]!='outputs'):
    parser.error('Outputs inside the repository must be under outputs/')
out.mkdir(parents=True,exist_ok=True)
q=pd.read_csv(repo/'data/quarters.csv.gz',compression='gzip',float_precision='round_trip').set_index('quarter')
paths={variant:'extensions/additional_comparators/product/'+variant+'_predictions.csv.gz' for variant in ['default','round_trip']}
# Published 2023 price-quartile rule, Madahi et al. (2024), eq. 13. Not observed activation costs.
lo,hi=11.,179.
records=[];contrasts=[]
for variant,tail in paths.items():
 p=pd.read_csv(repo/tail,compression="gzip",float_precision="round_trip").set_index('quarter');assert p.index.is_unique and len(p)==28202
 y=q.loc[p.index,'final_price'].to_numpy();v=q.loc[p.index,'price10'].to_numpy();assert np.allclose(abs(y-v),p.loss10)
 a=np.select([v<lo,v>hi],[-1,1],default=0);b=np.select([y<lo,y>hi],[-1,1],default=0)
 w=a!=b;active=a!=0;oracleactive=b!=0
 # Threshold crossing loss counts and margin diagnostic. A categorical error is distinct from a trading loss.
 d=pd.to_datetime(p.index,utc=True).normalize();days=pd.date_range('2026-01-01','2026-10-31',tz='UTC');N=len(p)
 rng=np.random.default_rng(261126);idx=((rng.integers(len(days),size=(12000,(len(days)+6)//7))[...,None]+np.arange(7))%len(days)).reshape(12000,-1)[:,:len(days)]
 boots={};points={}
 for arm in ['t8f0','t8f10','t8full','t10f0','t10f10','t10full','price_only']:
  k=p['rank10_'+arm].to_numpy(bool);assert k.sum()==19741
  n=k.sum();bad=(k&w).sum();acti=(k&active).sum(); false=(k&active&w).sum(); correct=(k&active&~w).sum(); missed=((~k | (a!=b))&oracleactive).sum()
  rec=dict(variant=variant,arm=arm,n=N,retained=n,mae=p.loss10[k].mean(),discordant=bad,discordant_rate=bad/n,retained_trigger_count=acti,wrong_trigger=false,wrong_trigger_rate=false/acti,correct_nonidle=correct,reference_nonidle_not_correctly_retained=missed,reference_nonidle_total=oracleactive.sum())
  records.append(rec)
  tab=pd.DataFrame({'n':k.astype(int),'disagree':(k&w).astype(int),'wrong_trigger':(k&active&w).astype(int),'correct_nonidle':(k&active&~w).astype(int),'trigger':(k&active).astype(int),'eligible':np.ones(len(k),dtype=int)},index=d).groupby(level=0).sum().reindex(days,fill_value=0)
  bsum=np.concatenate([tab.to_numpy()[idx[i:i+500]].sum(1) for i in range(0,12000,500)])
  boots[arm]=np.column_stack([bsum[:,1]/bsum[:,0],bsum[:,2]/bsum[:,4],bsum[:,3]/bsum[:,5]]);points[arm]=np.array([bad/n,false/acti,correct/N])
 for arm in ['t8f10','t8full']:
  # positive: refresh has lower mismatch/wrong-trigger rate or higher correct trigger proportion
  sign=np.array([1,1,-1]);delta=(points[arm]-points['t10f0'])*sign;ci=np.quantile((boots[arm]-boots['t10f0'])*sign,[.025,.975],axis=0)
  for j,m in enumerate(['retained_disagreement','wrong_trigger_rate','correct_nonidle_per_eligible']):
   contrasts.append(dict(variant=variant,augmentation=arm,metric=m,estimate=delta[j],lo=ci[0,j],hi=ci[1,j],draws=12000,seed=261126))
 print(variant,'raw action disagreements',w.sum(),'eligible',N,'raw nonidle',active.sum(),'reference nonidle',oracleactive.sum())
pd.DataFrame(records).to_csv(out/'pilot_levels.csv',index=False)
pd.DataFrame(contrasts).to_csv(out/'pilot_contrasts.csv',index=False)
print(pd.DataFrame(records).to_string(index=False));print(pd.DataFrame(contrasts).to_string(index=False))
