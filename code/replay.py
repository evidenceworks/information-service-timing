"""Rebuild the six-cell factorial and paired block intervals from stored scores."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1]; out=root/'results'; out.mkdir(exist_ok=True)
checks=[]
def check(name,ok,detail=''):
    checks.append(dict(check=name,passed=bool(ok),detail=str(detail)))
    if not ok: print('FAIL',name,detail,flush=True)
def close(name,a,b,tol=1e-9):
    a,b=np.asarray(a),np.asarray(b); check(name,a.shape==b.shape and np.allclose(a,b,rtol=0,atol=tol),f'max abs difference {np.max(np.abs(a-b)):.12g}')
def read(n):return pd.read_csv(root/n,float_precision='round_trip')
P=read('data/relative_timing.csv.gz');D=read('data/quarters.csv.gz'); R=read('reference/interaction_robustness.csv'); L=read('reference/interaction_levels.csv'); M=read('reference/relative_timing_months.csv')
for df in [P,D]:
    df['quarter']=pd.to_datetime(df.quarter,utc=True);df.set_index('quarter',inplace=True);check('Unique sorted keys '+str(len(df)),df.index.is_unique and df.index.is_monotonic_increasing)
check('Full UTC quarter grid',D.index.equals(pd.date_range('2024-05-23','2026-11-01',inclusive='left',freq='15min',tz='UTC',name='quarter')))
check('No post-October outcomes',P.index.max()<pd.Timestamp('2026-11-01',tz='UTC'))
check('Correct UTC month labels',np.array_equal(P.month,P.index.strftime('%Y-%m')))
needed=['price8','final_price','final_si','range8','gap8']+[f'{v}{t}' for t in (8,10) for v in ('short','si','momentum','ace')]
eligible=D[needed].notna().all(axis=1)&D.index.strftime('%Y-%m').isin(P.month.unique());check('Reconstructed complete-case keys',D.index[eligible].equals(P.index),f'{eligible.sum()} vs {len(P)}')
d=D.loc[P.index];check('Validated final labels',d.final_status.eq('validated').all());close('Fixed price8 absolute loss',P.loss,(d.price8-d.final_price).abs());check('Final sign label',np.array_equal(P.short,(d.final_si<=0).astype(float)))
for t in (8,10):check(f'Forecast cutoff {t}: valid positive nominal age and bounded probability',d[f'state{t}'].eq('valid').all() and d[f'age{t}'].gt(0).all() and d[f'short{t}'].between(0,1).all())
tags=['t8f0','t8f8','t8f10','t10f0','t10f8','t10f10']
for tag in tags:
    check('Finite and bounded probability; finite risk '+tag,np.isfinite(P['r_'+tag]).all() and P['p_'+tag].between(0,1).all())
    mask=pd.Series(False,index=P.index)
    for month,g in P.groupby('month'):
        s=pd.DataFrame({'score':g['r_'+tag],'time':g.index},index=g.index).sort_values(['score','time'],ascending=[True,False],kind='mergesort')
        mask.loc[s.index[:round(.7*len(g))]]=True
    check('Individual mask '+tag,np.array_equal(mask,P['k_'+tag]),f'{(mask!=P["k_"+tag]).sum()} mismatches');P['k_'+tag]=mask
B=P.groupby('month').size().rename('eligible').to_frame();B['target']=B.eligible.map(lambda n:round(.7*n))
for t in tags:B[t]=P.groupby('month')['k_'+t].sum()
check('Exact six-arm monthly budgets',(B[tags].to_numpy()==B.target.to_numpy()[:,None]).all());B.to_csv(out/'monthly_budgets.csv')

def parts(g,metric):
    y=g.short if metric!='end_brier' else (D.loc[g.index,'end_si']<=0).astype(float);loss=g.loss
    if metric=='rank70_cap100':loss=loss.clip(upper=100)
    if metric=='rank70_tail100':loss=(loss>100).astype(float)
    ns=[];ds=[]
    for t in tags:
        if metric.endswith('brier'):n=(g['p_'+t]-y)**2;den=np.ones(len(g))
        elif metric.startswith('rank'):den=g['k_'+t].astype(int);n=loss*den
        else:lam=int(metric[4:]);den=np.ones(len(g));n=np.where(g['r_'+t]<=lam,loss,lam)
        ns.append(np.asarray(n));ds.append(np.asarray(den))
    return pd.DataFrame(np.column_stack(ns+ds),index=g.index)
def levels(a):return a[...,:6]/a[...,6:]
def contrasts(l):
    a,b,c,d,e,f=np.moveaxis(l,-1,0)
    return {'add_stale':a-c,'add_fresh':d-f,'interaction':a-c-d+f,'update_stale':b-c,'update_fresh':e-f,'update_interaction':b-c-e+f,'local_refresh_no_forecast':a-d,'local_refresh_with_forecast':c-f,'local_refresh_vs_forecast':c-d,'same_vintage_interaction':a-b-d+e}
def weights(n,unit,seed,reps):
    rng=np.random.default_rng(seed)
    if unit=='month':return rng.multinomial(n,np.full(n,1/n),size=reps)
    b=int(unit);starts=rng.integers(0,n,(reps,(n+b-1)//b));idx=((starts[...,None]+np.arange(b))%n).reshape(reps,-1)[:,:n]
    # independent weighted aggregation of selected calendar days
    w=np.zeros((reps,n),dtype=np.int16);np.add.at(w,(np.arange(reps)[:,None],idx),1);return w
all_levels=[];all_months=[];monthly=[];intervals=[];replayed=[];influence=[];context=[];subgroups=[]
metrics=['brier','end_brier','rank70','rank70_cap100','rank70_tail100','cost5','cost10','cost15','cost20','cost40']
for yr,g in P.groupby(P.index.year):
    print('YEAR',yr,len(g),flush=True);d=D.loc[g.index]
    context.append(dict(year=yr,paired=len(g),price10_available=int(d.price10.notna().sum()),price_unchanged=int(d.price8.eq(d.price10).sum()),price_changed=int((d.price10.notna()&d.price8.ne(d.price10)).sum()),median_age8=d.age8.median(),median_age10=d.age10.median(),age10_exact60=int(d.age10.eq(60).sum())))
    cache={}
    for metric in metrics:
        gg=g.loc[D.loc[g.index,'end_si'].notna()] if metric=='end_brier' else g
        A=parts(gg,metric);s=A.sum().to_numpy();l=levels(s);c=contrasts(l)
        for i,t in enumerate(tags):all_levels.append(dict(year=yr,metric=metric,tag=t,n=len(gg),numerator=s[i],denominator=int(s[6+i]),level=l[i]))
        for mon,sub in A.groupby(gg.month):
            ll=levels(sub.sum().to_numpy());monthly.append(dict(year=yr,month=mon,metric=metric,n=len(sub),**contrasts(ll)))
            if metric in ('brier','cost15','rank70'):
                for h in (8,10):
                    for k in (8,10):all_months.append(dict(month=mon,h=h,k=k,metric=metric,delta=ll[tags.index(f't{h}f0')]-ll[tags.index(f't{h}f{k}')]))
        sumsmonth=A.resample('MS').sum().to_numpy();loo=contrasts(levels(s-sumsmonth));row=dict(year=yr,metric=metric,n=len(gg),interaction=c['interaction'],loo_low=min(loo['interaction']),loo_high=max(loo['interaction']))
        for unit in (7,14,'month'):
            arr=A.resample('MS' if unit=='month' else 'D').sum().to_numpy();key=(unit,len(arr))
            if key not in cache:cache[key]=(weights(len(arr),unit,25112,4000 if unit=='month' else 2400),weights(len(arr),unit,812631+yr,12000))
            w1,w2=cache[key]
            q=contrasts(levels(w1@arr))['interaction'];row[f'lo_{unit}'],row[f'hi_{unit}']=np.quantile(q,[.025,.975])
            for name,val in contrasts(levels(w2@arr)).items():
                lo,hi=np.quantile(val,[.025,.975]);intervals.append(dict(year=yr,metric=metric,contrast=name,point=c[name],block=unit,reps=12000,lo=lo,hi=hi,loo_low=min(loo[name]),loo_high=max(loo[name])))
        replayed.append(row)
    A=parts(g,'rank70');k={t:g['k_'+t].to_numpy(dtype=bool) for t in tags};err=g.loss.to_numpy()
    for h in (8,10):
        a,b=k[f't{h}f0'],k[f't{h}f10'];gone=a&~b;added=b&~a
        influence.append(dict(year=yr,contrast=f'add_{h}',exchanges_each=int(gone.sum()),gross_saved=err[gone].sum(),gross_added=err[added].sum(),drop_tail100=int((err[gone]>100).sum()),add_tail100=int((err[added]>100).sum())))
    net=err*(k['t8f0'].astype(int)-k['t8f10'].astype(int)-k['t10f0'].astype(int)+k['t10f10'].astype(int));day=pd.Series(net,index=g.index).resample('D').sum();pos=net[net>0].sum();neg=-net[net<0].sum();row=dict(year=yr,contrast='interaction',gross_saved=pos,gross_added=neg,top10_positive_share=np.sort(net)[-10:].sum()/pos,top10_negative_share=-np.sort(net)[:10].sum()/neg,largest_day_share_net=day.abs().max()/abs(net.sum()))
    for nd in (1,3,10):row[f'omit_{nd}_largest_days']=contrasts(levels(A.loc[~A.index.normalize().isin(day.abs().nlargest(nd).index)].sum().to_numpy()))['interaction']
    influence.append(row)
    for name,cond in [('unchanged_price',d.price8.eq(d.price10)),('changed_price',d.price10.notna()&d.price8.ne(d.price10))]:
        aa=A.loc[cond];ss=aa.sum().to_numpy();subgroups.append(dict(year=yr,subgroup=name,n=len(aa),**contrasts(levels(ss)),**{f'den_{t}':int(ss[6+i]) for i,t in enumerate(tags)}))
rr=pd.DataFrame(replayed);a=rr.sort_values(['year','metric']).reset_index(drop=True);b=R.sort_values(['year','metric']).reset_index(drop=True);check('Robustness table keys',a[['year','metric','n']].equals(b[['year','metric','n']]))
for col in ['interaction','loo_low','loo_high','lo_7','hi_7','lo_14','hi_14','lo_month','hi_month']:close('Original '+col,a[col],b[col])
ll=pd.DataFrame(all_levels);a=ll[ll.tag.isin(['t8f0','t8f10','t10f0','t10f10'])].copy();a['telemetry']=a.tag.str.extract(r't(\d+)f')[0].astype(int);a['forecast']=a.tag.str.extract(r'f(\d+)')[0].astype(int);j=a.merge(L,on=['year','metric','telemetry','forecast'],validate='one_to_one');check('All 120 four-cell levels',len(j)==len(L)==120);close('Published levels',j.level,j.metric_value);check('Published denominators',np.array_equal(j.denominator,j.den));check('Published eligible counts',np.array_equal(j.n_x,j.n_y))
mm=pd.DataFrame(all_months);j=mm.merge(M,on=['month','h','k','metric'],validate='one_to_one');check('All 228 monthly contrasts',len(j)==len(M)==228);close('Published monthly deltas',j.delta_x,j.delta_y)
ci=pd.DataFrame(intervals)
for name,df in [('factorial_levels',ll),('interaction_robustness',rr),('monthly_contrasts',pd.DataFrame(monthly)),('paired_intervals',ci),('influence',pd.DataFrame(influence)),('price_subgroups',pd.DataFrame(subgroups)),('sample_context',pd.DataFrame(context)),('checks',pd.DataFrame(checks))]:df.to_csv(out/(name+'.csv'),index=False)
# Monthly levels and descriptive statistics.
ml=[]
for month,g in P.groupby('month'):
    for tag in tags:
        k=g['k_'+tag];ml.append(dict(month=month,cell=tag,eligible=len(g),retained=int(k.sum()),error_sum=g.loss[k].sum(),mae=g.loss[k].mean(),brier=((g['p_'+tag]-g.short)**2).mean(),risk15_loss=np.where(g['r_'+tag]<=15,g.loss,15).mean(),tail100=int((g.loss[k]>100).sum())))
pd.DataFrame(ml).to_csv(out/'monthly_factorial_levels.csv',index=False)
ref=read('reference/Table_2_Descriptive_Statistics.csv');d=D.loc[P.loc[P.index.year==2026].index].copy();d['loss']=P.loc[P.index.year==2026,'loss'];rows=[]
for row in ref.itertuples(index=False):
    x=d[row.field];assert x.notna().all();rows.append(dict(field=row.field,measure=row.measure,unit=row.unit,n=len(x),mean=x.mean(),sd=x.std(ddof=1),median=x.median(),p10=x.quantile(.1),p90=x.quantile(.9),min=x.min(),max=x.max()))
pd.DataFrame(rows).to_csv(out/'Table_2_Descriptive_Statistics.csv',index=False)
print('Factorial:',len(P),'quarters;',sum(x['passed'] for x in checks),'/',len(checks),'checks')
sys.exit(0 if all(x['passed'] for x in checks) else 1)
