"""Evaluate every rolling score on timestamp-matched quarters and save sufficient statistics."""
from pathlib import Path
import numpy as np
import pandas as pd
from exchanges import blocks, mask
R=Path(__file__).resolve().parents[1]
res=R/'results'
D=pd.read_csv(R/'data/quarters.csv.gz',parse_dates=['quarter']).set_index('quarter')
D_by_month={month: group for month,group in D.groupby(D.index.strftime('%Y-%m'))}
def export(name,rows):
    pd.DataFrame(rows).to_csv(res/(name+'.csv'),index=False)

# Compare untrained rules on untouched May quarters; evaluate impossible later information separately.
historical=[]
unfit=[]
for period,sel in [('2024-05',D.index.strftime('%Y-%m')=='2024-05'),('2026',D.index.year==2026)]:
    g=D.loc[sel].copy()
    loss=(g.price10-g.final_price).abs()
    x=pd.DataFrame({'loss':loss,'boundary':g.gap10/(1+g.si10.abs()),'gap':g.gap10,
                    'range':g.range10,'branch':np.where(g.si10<=0,1-g.short10,g.short10)*g.gap10,
                    'late14':np.where(g.si10<=0,1-g.short14,g.short14)*g.gap10})
    for paired_late in [False,True]:
        cols=['boundary','gap','range','branch']+(['late14'] if paired_late else [])
        frame=x.dropna(subset=['loss']+cols).sort_index()
        y=frame.copy()
        y['month']=y.index.strftime('%Y-%m')
        for policy in cols:
            y['keep']=False
            for m,group in y.groupby('month'):
                y.loc[group.index,'keep']=mask(group,policy,.7)
            if period=='2024-05' and not paired_late:
                unfit.append(y[['month','loss',policy,'keep']].rename(columns={policy:'score'}).assign(policy=policy))
            historical.append(dict(period=period,late_control=paired_late,policy=policy,n=len(y),retained=y.keep.sum(),mae=y.loss[y.keep].mean(),tail=(y.loss[y.keep]>100).sum()))
export('untrained_and_lookahead',historical)
pd.concat(unfit).to_csv(R/'data/unused_may_decisions.csv.gz',compression={'method':'gzip','mtime':0})

monthly=[]; strat=[]; mech=[]; paired=[]; age=[]; totals=[]; common_timing=[]; complete=[]; ledger=[]
def ci(delta,den):
    a=pd.DataFrame({'delta':delta,'den':den},index=delta.index)
    return blocks(a,reps=1600)
def metric(x,keep):
    loss=x.loss
    return dict(n=len(x),kept=int(keep.sum()),errors=loss[keep].sum(),tail100=int((loss[keep]>100).sum()),
                tail500=int((loss[keep]>500).sum()),mae=loss[keep].mean() if keep.any() else np.nan,
                exposure15=loss[keep].sum()+15*(~keep).sum())
for file in sorted((R/'data').glob('d*_i*_f*.csv.gz')):
    spec=file.name.split('.')[0]
    main=spec=='d10_i10_f10'
    x=pd.read_csv(file,parse_dates=['quarter']).set_index('quarter').sort_index()
    h=int(spec.split('_')[1][1:])
    k=int(spec.split('_')[2][1:])
    x['safe_boundary']=x.boundary.fillna(np.inf)
    x['safe_money']=x.money.fillna(np.inf)
    x['refuse_missing']=x.path1.where(x.usable,np.inf)
    methods=['path0','path1','path_all','safe_boundary','safe_money','refuse_missing','query_near_risk','query_clock_risk']
    if main:methods+=['compact_all','compact0','compact1','path6','mix00','mix10','mix01','mix11']
    for m,allrows in x.groupby('month'):
        g=allrows.dropna(subset=['loss']).copy()
        grid=D_by_month[m]
        ledger.append(dict(scenario=spec,month=m,grid=len(grid),indications=len(allrows),no_indication=len(grid)-len(allrows),unscored=allrows.loss.isna().sum(),scorable=len(g),usable=g.usable.sum(),missing=(g.state=='missing').sum(),invalid=(~g.state.isin(['missing','valid'])).sum(),unusable_numeric=((g.state=='valid')&~g.usable).sum(),unknown_native=(~grid[f'status{h}'].isin(['dataissue','nonvalidated','notvalidated'])&grid[f'price{h}'].notna()).sum(),queries_near=allrows.query_near.sum(),queries_clock=allrows.query_clock.sum()))
        for method in methods:
            for cover in ([.5,.7,.9] if main else [.7]):
                keep=mask(g,method,cover)
                monthly.append(dict(scenario=spec,month=m,method=method,rule=f'rank{cover:.1f}',**metric(g,keep)))
                if cover==.7 and method in ['path0','path1','compact0','compact1','path_all','mix00','mix10','mix01','mix11','path6']:
                    x.loc[g.index,'keep_'+method]=keep.astype(int)
            if method in ['safe_money','safe_boundary']:continue
            for cost in ([5,10,15,20,40,80] if main else [15]):
                keep=g[method]<=cost
                row=metric(g,keep)
                row['total_cost']=row['errors']+cost*(len(g)-row['kept'])
                monthly.append(dict(scenario=spec,month=m,method=method,rule=f'cost{cost}',**row))
            if 'prior_'+method in g:
                monthly.append(dict(scenario=spec,month=m,method=method,rule='prior70',**metric(g,g['prior_'+method])))
        for label,part in [('all',g),('usable',g[g.usable]),('missing',g[g.state=='missing']),('invalid',g[~g.state.isin(['missing','valid'])]),('other',g[(g.state=='valid')&~g.usable])]:
            if len(part):
                strat.append(dict(scenario=spec,month=m,state=label,n=len(part),sum_loss=part.loss.sum(),tail=(part.loss>100).sum(),accepted0=(part.path0<=15).sum(),accepted1=(part.path1<=15).sum(),cost0=np.where(part.path0<=15,part.loss,15).sum(),cost1=np.where(part.path1<=15,part.loss,15).sum()))
    for year,G in x.dropna(subset=['loss']).groupby(lambda t:t.year):
        for base,plus in [('path0','path1'),('path_all','path1'),('path_all','query_near_risk'),('path_all','query_clock_risk')]+([('compact0','compact1'),('compact0','path0'),('path1','path6'),('mix00','mix10'),('mix00','mix01'),('mix00','mix11')] if main else []):
            for typ in ['cost15','rank70']:
                if typ=='rank70':
                    if 'keep_'+plus not in G:continue
                    a=G['keep_'+base].astype(bool);b=G['keep_'+plus].astype(bool);delta=(a.astype(int)-b.astype(int))*G.loss;den=a.astype(int)
                else:
                    a=G[base]<=15;b=G[plus]<=15;delta=(a.astype(int)-b.astype(int))*(G.loss-15);den=pd.Series(1,index=G.index)
                lo,hi=ci(delta,den)
                md=delta.groupby(G.month).sum()
                paired.append(dict(scenario=spec,year=year,rule=typ,base=base,plus=plus,n=len(G),base_keep=a.sum(),plus_keep=b.sum(),exchanged=(a!=b).sum(),delta=delta.sum()/den.sum(),lo=lo,hi=hi,wins=(md>0).sum(),months=len(md),tail_base=(G.loss[a]>100).sum(),tail_plus=(G.loss[b]>100).sum()))
        a=G.path0<=15;b=G.path1<=15
        delta=(a.astype(int)-b.astype(int))*(G.loss-15)
        for lab,cond in [('all',G.usable),('age_le60',G.age<=60),('age61_120',(G.age>60)&(G.age<=120)),('age121_300',(G.age>120)&(G.age<=300)),('age_gt300',G.age>300)]:
            group=G[cond&G.usable]
            if len(group):
                age.append(dict(scenario=spec,year=year,group=lab,n=len(group),median_age=group.age.median(),mean_age=group.age.mean(),delta=delta[group.index].mean(),changed=(a[group.index]!=b[group.index]).sum()))
        if year==2026:
            common_timing.append(G[['usable','path0','path1','loss','age']].add_suffix('_'+spec))
        if main:
            H=G[G.usable&G.flip.notna()].copy()
            for lab,cond in [('all',H.loss.notna()),('flip',H.flip==1),('stay',H.flip==0)]:
                p=H[cond]
                for suffix in ['0','1']:
                    severity=np.where(p.flip==1,p['s1'+suffix],p['s0'+suffix])
                    mech.append(dict(year=year,group=lab,version=suffix,n=len(p),flip=p.flip.mean(),observed_loss=p.loss.mean(),
                                     branch_brier=((p['b'+suffix]-p.flip)**2).mean(),severity_mae=np.abs(severity-p.loss).mean(),severity_mse=((severity-p.loss)**2).mean(),
                                     mean_pred_severity=severity.mean(),short_reconstruction_r2=1-((p.short-p.short_reconstructed)**2).sum()/((p.short-p.short.mean())**2).sum()))
            for metric_name,delta in [('branch_brier',(H.b0-H.flip)**2-(H.b1-H.flip)**2),
                                      ('severity_squared',pd.Series((np.where(H.flip==1,H.s10,H.s00)-H.loss)**2-(np.where(H.flip==1,H.s11,H.s01)-H.loss)**2,index=H.index))]:
                lo,hi=ci(delta,pd.Series(1,index=H.index))
                complete.append(dict(year=year,metric=metric_name,n=len(H),delta=delta.mean(),lo=lo,hi=hi))
    if main:
        x.filter(regex='^keep_').to_csv(R/'data/minute10_rank70_masks.csv.gz',compression={'method':'gzip','mtime':0})
for name,rows in [('policy_months',monthly),('paired_new',paired),('availability',ledger),('fallback_outcomes',strat),('age',age),('mechanism',mech),('mechanism_uncertainty',complete)]:
    export(name,rows)
# Keep indication fixed while varying the official vintage, restrict to the same usable rows.
wide=pd.concat(common_timing,axis=1)
specs=['d10_i10_f10','d10_i10_f8','d10_i10_f5']
wide=wide.loc[wide[['usable_'+s for s in specs]].eq(True).all(axis=1)].copy()
timing=[]
for s in specs:
    a=wide['path0_'+s]<=15;b=wide['path1_'+s]<=15;y=wide['loss_'+s]
    delta=(a.astype(int)-b.astype(int))*(y-15)
    wide['v_'+s]=delta
    v=pd.Series(1,index=wide.index)
    lo,hi=ci(delta,v)
    timing.append(dict(scenario=s,contrast='channel',n=len(v),delta=delta.mean(),lo=lo,hi=hi))
    diff=wide['v_'+specs[0]]-delta
    lo,hi=ci(diff,v)
    timing.append(dict(scenario=s,contrast='fresh_minus_scenario_increment',n=len(v),delta=diff.mean(),lo=lo,hi=hi))
export('same_quarters_vintage',timing)

