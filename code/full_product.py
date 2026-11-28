"""Use every reported probability bin and the finite official linear SI forecast."""
from models import D,R,path,official,features,periods,fit
from exchanges import mask,blocks
import pandas as pd
import numpy as np
cols=[f'bin{j}' for j in range(6)]
g=features(10,10,10).join(D[cols+['point_si']])
base=pd.read_csv(R/'data/d10_i10_f10.csv.gz',parse_dates=['quarter']).set_index('quarter')
pieces=[]
for m in periods:
    t=pd.Timestamp(m+'-01',tz='UTC')
    cut=t-pd.DateOffset(months=1)
    train=g[(g.index>=cut-pd.Timedelta(days=180))&(g.index<cut-pd.Timedelta(days=30))&g.loss.notna()&g.usable]
    te=g[(g.index>=t)&(g.index<t+pd.DateOffset(months=1))]
    z=base.loc[te.index,['loss','path0','path1','path_all','usable','month']].copy()
    z['point_observed']=te.point_si.notna()
    for key,extra in [('bins',cols),('bins_point',cols+['point_si'])]:
        z[key]=z.path_all.copy()
        z.loc[z.usable,key]=fit(train,path+official+extra,'loss')(te[te.usable])
    for key in ['path0','path1','bins','bins_point']:
        eligible=z[z.loss.notna()]
        z.loc[eligible.index,'keep_'+key]=mask(eligible,key,.7).astype(int)
    pieces.append(z)
P=pd.concat(pieces)
P.to_csv(R/'data/full_product.csv.gz',compression={'method':'gzip','mtime':0})
print('full-product scored rows',len(P))
