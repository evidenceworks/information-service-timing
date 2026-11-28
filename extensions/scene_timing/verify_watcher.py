import json,subprocess,sys
from pathlib import Path
from replay import source_prices,REPO,HERE
import pandas as pd
prices=source_prices()
matched=pd.read_csv(REPO/'extensions/additional_comparators/product/default_predictions.csv.gz',usecols=['quarter'],parse_dates=['quarter']).quarter
events=pd.read_csv(Path(sys.argv[1])/'first_events.csv.gz',parse_dates=['quarter']).sort_values('threshold')
expected={}
for r in events.itertuples():
    expected.setdefault((r.lag,r.quarter),[]).append([r.threshold,r.first_bin])
records=[]
for lag in [0,1]:
    a=prices.loc[:,1:14-lag]
    prior=a.iloc[:,-1].shift()
    good=prior.notna() & a.notna().all(axis=1)
    for t,row in a.loc[matched[good.loc[matched].to_numpy()]].iterrows():
        records.append([int(t.timestamp()*1000),lag,prior[t],row.tolist(),expected.get((lag,t),[])])
subprocess.run(['node',str(HERE/'check_watch.mjs')],input=json.dumps(records),text=True,check=True)
