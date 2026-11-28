"""Evaluate the complete official product using stored predictions."""
from pathlib import Path
import pandas as pd
import numpy as np
from exchanges import blocks
R=Path(__file__).resolve().parents[1]
P=pd.read_csv(R/'data/full_product.csv.gz',parse_dates=['quarter']).set_index('quarter')
out=[]
for year,s in P.dropna(subset=['loss']).groupby(lambda t:t.year):
    for key in ['path1','bins','bins_point']:
        for typ in ['rank70','cost15']:
            if typ=='rank70':
                a=s.keep_path0;b=s['keep_'+key];v=(a-b)*s.loss;n=a
            else:
                a=(s.path0<=15).astype(int);b=(s[key]<=15).astype(int);v=(a-b)*(s.loss-15);n=pd.Series(1,index=s.index)
            lo,hi=blocks(pd.DataFrame({'v':v,'n':n}),reps=1600)
            out.append(dict(year=year,method=key,rule=typ,n=len(s),valid=s.usable.sum(),point_obs=s.point_observed.sum(),delta=v.sum()/n.sum(),lo=lo,hi=hi,wins=(v.groupby(s.month).sum()>0).sum(),tail=(s.loss[b.astype(bool)]>100).sum()))
pd.DataFrame(out).to_csv(R/'results/full_product.csv',index=False)
print('full-product scored rows',len(P))

