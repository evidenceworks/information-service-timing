"""Rolling retrospective models. Usage: python models.py. Requires panel.py output."""
import os
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[var]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

R=Path(__file__).resolve().parents[1]
D=pd.read_csv(R/'data/quarters.csv.gz',parse_dates=['quarter']).set_index('quarter')
periods=['2024-10','2024-11','2024-12']+list(pd.period_range('2025-07','2026-10',freq='M').astype(str))
# Deadline, end of last observed ODS133 minute, exclusive ODS136 cutoff in minutes.
scenarios=[(5,5,5),(10,10,10),(14,14,14),(10,10,8),(10,10,5),(10,8,10),(10,8,8),(5,5,3)]
compact=['gap','spread','absprice','si']
path=compact+['momentum','delta','ace','gapmove']
official=['short','money']
params=dict(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511)
logs=[]
def features(h,k,deadline):
    frame=pd.DataFrame(index=D.index)
    for name,source in [('gap','gap'),('spread','range'),('si','si'),('momentum','momentum'),('delta','delta'),('ace','ace'),('gapmove','gapmove'),('price','price')]:
        frame[name]=D[f'{source}{h}']
    frame['absprice']=frame.price.abs()
    frame['loss']=(frame.price-D.final_price).abs()
    frame['flip']=((frame.si<=0)!=(D.final_si<=0)).astype(float).where(frame.si.notna() & D.final_si.notna())
    frame['short']=D[f'short{k}']
    frame['extminus']=D[f'deep_short{k}']
    frame['extplus']=D[f'deep_long{k}']
    frame['money']=np.where(frame.si<=0,1-frame.short,frame.short)*frame.gap
    frame['age']=D[f'age{k}']+(deadline-k)*60
    frame['state']=D[f'state{k}']
    frame['usable']=(frame.state=='valid')&frame.money.notna()
    frame['boundary']=frame.gap/(frame.si.abs()+1)
    return frame.loc[frame.price.notna()].copy()

def fit(tr,cols,target,cl=False):
    x=tr.dropna(subset=[target])
    model=(HistGradientBoostingClassifier if cl else HistGradientBoostingRegressor)(**params)
    model.fit(x[cols],x[target])
    def predict(g):
        if not len(g):return np.empty(0)
        if cl:return model.predict_proba(g[cols])[:,1]
        return model.predict(g[cols])
    return predict

def run_scenario(deadline,h,k):
    name=f'd{deadline}_i{h}_f{k}'
    G=features(h,k,deadline)
    main=(deadline,h,k)==(10,10,10)
    out=[]
    for m in periods:
        first=pd.Timestamp(m+'-01',tz='UTC')
        cut=first-pd.DateOffset(months=1)
        cal=cut-pd.Timedelta(days=30)
        train=G.loc[(G.index>=cut-pd.Timedelta(days=180))&(G.index<cal)&G.loss.notna()]
        calibration=G.loc[(G.index>=cal)&(G.index<cut)&G.loss.notna()]
        current=G.loc[(G.index>=first)&(G.index<first+pd.DateOffset(months=1))]
        combined=pd.concat([calibration,current])
        assert train.index.max()<calibration.index.min()<current.index.min() and calibration.index.max()<cut
        valid=train.loc[train.usable]
        v=combined.usable
        x=combined[['loss','flip','usable','state','age','boundary','money','short']].copy()
        for variant,cols in [('path',path),('compact',compact)] if main else [('path',path)]:
            base=fit(train,cols,'loss')(combined)
            x[variant+'_all']=base
            for suffix,extra in [('0',[]),('1',official)]+([('6',official+['extminus','extplus'])] if variant=='path' and main else []):
                x[variant+suffix]=base.copy()
                x.loc[v,variant+suffix]=fit(valid,cols+extra,'loss')(combined.loc[v])
        if main:
            x['short_reconstructed']=fit(valid,path,'short')(combined)
            for suffix,extra in [('0',[]),('1',official)]:
                cols=path+extra
                for target,cl,subset in [('b',True,valid),('s0',False,valid[valid.flip==0]),('s1',False,valid[valid.flip==1])]:
                    x.loc[v,target+suffix]=fit(subset,cols,'flip' if cl else 'loss',cl)(combined.loc[v])
            for p,s in [('0','0'),('1','0'),('0','1'),('1','1')]:
                x['mix'+p+s]=x.path_all.copy()
                x.loc[v,'mix'+p+s]=((1-x['b'+p])*x['s0'+s]+x['b'+p]*x['s1'+s])[v]
        c=x.loc[calibration.index]
        test=x.loc[current.index].copy()
        # Pre-query policy uses only the no-feed score. Middle half closest to the penalty.
        cutoff=(c.path_all-15).abs().quantile(.5)
        test['query_near']=(test.path_all-15).abs()<=cutoff
        test['query_clock']=(test.index.hour*4+test.index.minute//15)%2==0
        for col in ['query_near','query_clock']:
            test[col+'_risk']=np.where(test[col]&test.usable,test.path1,test.path_all)
        # Prior thresholds are estimated on the same historical routed population.
        for policy in ['path_all','path0','path1']+(['compact0','compact1'] if main else []):
            threshold=c[policy].quantile(.7)
            test['prior_'+policy]=test[policy]<=threshold
            logs.append(dict(scenario=name,month=m,policy=policy,train_begin=str(train.index.min()),train_end=str(train.index.max()),cal_begin=str(c.index.min()),cal_end=str(c.index.max()),first_eval=str(current.index.min()),n_train=len(train),n_paired=len(valid),n_cal=len(c),threshold=threshold,query_distance=cutoff))
        test['month']=m
        out.append(test)
    results=pd.concat(out)
    results.to_csv(R/f'data/{name}.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5})
    print(name,len(results),flush=True)

if __name__=='__main__':
    for spec in scenarios:
        run_scenario(*spec)
    pd.DataFrame(logs).to_csv(R/'provenance/training_windows.csv',index=False)

