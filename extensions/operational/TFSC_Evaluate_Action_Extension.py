"""Replay the action experiment from the four complete prediction snapshots and matched analytical inputs."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from zipfile import ZipFile
import argparse, json, hashlib, time
import numpy as np,pandas as pd
from sklearn.metrics import log_loss
from TFSC_Execute_Action_Extension import ARMS,VARIANTS,DAYS,COSTS,category,prepare,read,rank_trigger,gate,features,valid

def run(source,pred_dir,out):
 start=time.monotonic();out.mkdir(parents=True,exist_ok=True);levels=[];monthly=[];confusion=[];day_rows=[];wides=[];checks=[];contrasts=[];bounds=[];all_sim=[];dominance=[]
 rng=np.random.default_rng(261127);B=12000;nd=len(DAYS);starts=rng.integers(nd,size=(B,(nd+6)//7));indices=((starts[...,None]+np.arange(7))%nd).reshape(B,-1)[:,:nd];weights=np.zeros((B,nd),np.float64);np.add.at(weights,(np.arange(B)[:,None],indices),1)
 metrics=['n','proposed','active','refactive','false','wrong','miss','correct']
 def counts(a,b,p):
  return np.column_stack([np.ones(len(a),int),p!=1,a!=1,b!=1,(a!=1)&(b==1),(a!=1)&(b!=1)&(a!=b),(a==1)&(b!=1),(a==b)&(b!=1)]).astype(int)
 def eval_metrics(x,m):
  n,pr,act,ra,f,w,mi,c=x.T;assert np.all(n>0) and np.all(act>0)
  return np.column_stack([(f+w)/act,c/n,mi/n,(f+2*w+m*mi)/n,f/n,w/n])
 with ZipFile(source) as z:
  for variant in VARIANTS:
   d=prepare(read(z,'/data/quarters.csv.gz',variant));assert d.index.max()==pd.Timestamp('2026-10-31 23:45',tz='UTC')
   archived=read(z,f'/additional_comparators/product/{variant}_predictions.csv.gz');cohort_keys=archived.index
   for learner in ['boost','logit']:
    root=pred_dir/f'{variant}_{learner}';x=pd.read_csv(root/'category_predictions.csv.gz',parse_dates=['quarter'],float_precision='round_trip').set_index('quarter');win=pd.read_csv(root/'fit_windows.csv',float_precision='round_trip');assert x.index.is_unique and x.index.equals(d.loc['2026'].query('price10==price10').index);assert len(win)==70
    assert np.array_equal(x.proposal,category(d.loc[x.index,'price10']))
    known=x.final_price.notna();assert known.sum()==29059 and (x.loc[~known,'reference']==-1).all();assert np.array_equal(x.loc[known,'reference'],category(d.loc[x.index[known],'final_price']))
    # Check chronological training windows, fallback and earlier thresholds directly against saved probabilities.
    common=d.dropna(subset=['final_si','loss8','loss10','absprice8','absprice10','range8','range10','gap8','gap10']+[f'x_{c}{h}' for h in (8,10) for c in ('si','momentum','ace')]+['logodds8','logodds10'])
    assert common.loc['2026'].index.equals(cohort_keys)
    for row in win.itertuples(index=False):
     T=pd.Timestamp(row.month+'-01',tz='UTC');C=T-pd.DateOffset(months=1);tr=common[(common.index>=C-pd.Timedelta(days=180))&(common.index<C-pd.Timedelta(days=30))];ca=common[(common.index>=C-pd.Timedelta(days=30))&(common.index<C)];assert (len(tr),len(ca),int((ca.proposal!=1).sum()))==(row.train_n,row.cal_n,row.cal_triggers);assert tr.index.max()<ca.index.min()<T
     g=x[x.month==row.month];tag=row.arm;pro=g.proposal.to_numpy();pr=g[[f'p_{tag}_{j}' for j in range(3)]].to_numpy();assert np.isfinite(pr).all() and (pr>=0).all() and np.allclose(pr.sum(1),1,rtol=0,atol=2e-14)
     ok=valid(d.loc[g.index],tag);price_ok=valid(d.loc[g.index],'price_only');route=np.where(ok,0,np.where(price_ok,1,2));assert np.array_equal(route,g['fallback_'+tag]);
     fallback_threshold=win[(win.month==row.month)&(win.arm=='price_only')].threshold.iloc[0];threshold=np.where(route==0,row.threshold,fallback_threshold)
     confidence=pr[np.arange(len(g)),pro];expected=(pro!=1)&((confidence>=threshold)|(route==2));assert np.array_equal(expected,g['prior_'+tag]),(variant,learner,row.month,tag)
     if (route!=0).any():assert np.allclose(pr[route!=0],g[[f'p_price_only_{j}' for j in range(3)]].to_numpy()[route!=0],atol=1e-14,rtol=0)
    checks.append(dict(variant=variant,learner=learner,fit_windows=len(win),observed_prices=len(x),scorable=int(known.sum()),matched=len(cohort_keys),all_thresholds_and_fallbacks='PASS',all_cohort_keys='PASS'))
    for cohort,g in [('matched',x.loc[cohort_keys]),('broad',x.loc[known])]:
     N=len(g);prop=g.proposal.to_numpy();ref=g.reference.to_numpy();months=g.month.to_numpy();pactive=prop!=1;assert N==(28202 if cohort=='matched' else 29059)
     month_masks=[(mo,months==mo) for mo in sorted(set(months))]
     monthly_budgets=[(use,round(.7*(prop[use]!=1).sum())) for _,use in month_masks]
     di=(g.index.normalize()-DAYS[0]).days.to_numpy()
     policies={'no_screen':{'raw':prop},'prior70_triggers':{'distance':gate(prop,g.prior_distance.to_numpy(bool))}}
     if cohort=='matched':
      policies['rank70_triggers']={'distance':gate(prop,rank_trigger(d.loc[g.index,'distance'].to_numpy(),prop,months,g.index))}
      policies['mae_rank70_triggers']={a:gate(prop,rank_trigger(-archived.loc[g.index,'r10_'+a].to_numpy(),prop,months,g.index)) for a in ARMS}
      policies['mae_rank70_all']={a:gate(prop,archived.loc[g.index,'rank10_'+a].to_numpy(bool)) for a in ARMS}
      policies['mae_prior']={a:gate(prop,archived.loc[g.index,'prior10_'+a].to_numpy(bool)) for a in ARMS}
     for a in ARMS:
      p=g[[f'p_{a}_{j}' for j in range(3)]].to_numpy();conf=p[np.arange(N),prop]
      if cohort=='matched':assert (g['fallback_'+a]==0).all();policies['rank70_triggers'][a]=gate(prop,rank_trigger(conf,prop,months,g.index))
      policies['prior70_triggers'][a]=gate(prop,g['prior_'+a].to_numpy(bool))
      for m in COSTS:
       # independently define expected loss for each action, then choose smallest (ties low, idle, high).
       losses=np.column_stack([p[:,1]+2*p[:,2],m*(p[:,0]+p[:,2]),p[:,1]+2*p[:,0]])
       policies.setdefault('direct_M'+str(m),{})[a]=np.argmin(losses,axis=1).astype(np.int8)
     # Compare stored completed logit actions with new evaluation, including exact masks.
     prior_saved=None
     if learner=='logit' and (root/'individual_actions.csv.gz').is_file():prior_saved=pd.read_csv(root/'individual_actions.csv.gz',parse_dates=['quarter']).query('cohort==@cohort').set_index('quarter').loc[g.index]
     wide=pd.DataFrame({'quarter':g.index,'variant':variant,'learner':learner,'cohort':cohort,'proposal':prop,'reference':ref});points={};boots={}
     # Raw comparator is included for each cost policy, even though it has no fitted model.
     for policy,arms in policies.items():
      m=float(policy[8:]) if policy.startswith('direct_M') else 1.
      for a,act in arms.items():
       assert np.isin(act,[0,1,2]).all();arr=counts(act,ref,prop);tot=arr.sum(0);assert tot[2]==tot[4]+tot[5]+tot[7] and tot[3]==tot[5]+tot[6]+tot[7]
       if policy in ['rank70_triggers','mae_rank70_triggers']:assert all((act[use]!=1).sum()==budget for use,budget in monthly_budgets)
       key=dict(variant=variant,learner=learner,cohort=cohort,policy=policy,arm=a)
       ac=policy+'__'+a;wide[ac]=act
       if prior_saved is not None and ac in prior_saved:assert np.array_equal(act,prior_saved[ac]),(variant,policy,a)
       v=eval_metrics(tot[None,:],m).ravel();levels.append({**key,**dict(zip(metrics,tot)), 'policy_M':m,'wrong_trigger_rate':v[0],'correct_per_eligible':v[1],'miss_per_eligible':v[2],'loss_at_policy_M':v[3]})
       for mo,use in month_masks:monthly.append({**key,'month':mo,**dict(zip(metrics,arr[use].sum(0)))})
       for ii in range(3):
        for jj in range(3):confusion.append({**key,'action':ii,'reference':jj,'count':int(((act==ii)&(ref==jj)).sum())})
       # explicit day bins and resampling; counts match all totals.
       day=np.zeros((nd,len(metrics)),dtype=np.int64);np.add.at(day,di,arr);assert np.array_equal(day.sum(0),tot)
       boot=weights@day;points[(policy,a)]=tot;boots[(policy,a)]=boot
       dr=pd.DataFrame(day,columns=metrics);dr['day']=DAYS
       for k,v in key.items():dr[k]=v
       day_rows.append(dr)
     wides.append(wide)
     for (policy,a),r in points.items():
      if a!='t10f0':continue
      m=float(policy[8:]) if policy.startswith('direct_M') else 1.
      for other in ['price_only','t8f0','t8f10','t8full','t10f10','t10full','distance','raw']:
       o=(policy,other) if other!='raw' else ('no_screen','raw')
       if o not in points:continue
       p=points[o];sign=np.array([1,-1,1,1,1,1]);delta=(eval_metrics(p[None,:],m)-eval_metrics(r[None,:],m)).ravel()*sign;diff=(eval_metrics(boots[o],m)-eval_metrics(boots[(policy,a)],m))*sign
       for j,metric in enumerate(['wrong_trigger_rate','correct_per_eligible','miss_per_eligible','loss_at_policy_M','false_per_eligible','wrong_direction_per_eligible']):
        lo,hi=np.quantile(diff[:,j],[.025,.975]);contrasts.append(dict(variant=variant,learner=learner,cohort=cohort,policy=policy,comparator=other,metric=metric,estimate=delta[j],lo=lo,hi=hi))
        if cohort=='matched' and policy=='rank70_triggers' and other in ['t8f10','t8full'] and j==0:all_sim.append((variant,learner,other,delta[j],diff[:,j]))
       ds=p-r;F,W,M=ds[[4,5,6]];dep=int(other.endswith(('f10','full')));bounds.append(dict(variant=variant,learner=learner,cohort=cohort,policy=policy,comparator=other,n=N,delta_false_count=int(F),delta_wrong_count=int(W),delta_missed_count=int(M),coef_F=F/N,coef_W=W/N,coef_M=M/N,delta_product=dep,break_even_M_F1_W2=-(F+2*W)/M if M else np.nan))
     # Check nondominated fixed configurations using all four observed consequence/dependency dimensions.
     for policy in policies:
      candidates={a:points[(policy,a)] for a in policies[policy]};candidates['raw']=points[('no_screen','raw')]
      vals={a:np.array([r[4],r[5],r[6],int(a.endswith(('f10','full')))]) for a,r in candidates.items()}
      for a,v in vals.items():
       dominated=[b for b,u in vals.items() if b!=a and (u<=v).all() and (u<v).any()];dominance.append(dict(variant=variant,learner=learner,cohort=cohort,policy=policy,arm=a,dominated_by=';'.join(dominated),nondominated=not dominated))
    print('REPLAY PASS',variant,learner,flush=True)
 df=pd.DataFrame(levels);df.to_csv(out/'action_levels.csv',index=False);pd.DataFrame(monthly).to_csv(out/'monthly_actions.csv',index=False);pd.DataFrame(confusion).to_csv(out/'confusion.csv',index=False);pd.DataFrame(contrasts).to_csv(out/'paired_contrasts.csv',index=False);pd.DataFrame(bounds).to_csv(out/'cost_boundary_coefficients.csv',index=False);pd.DataFrame(dominance).to_csv(out/'nondominance.csv',index=False)
 pd.concat(day_rows,ignore_index=True).to_csv(out/'daily_action_counts.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':5});pd.concat(wides,ignore_index=True).to_csv(out/'individual_actions.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':5})
 assert len(all_sim)==8;sd=np.array([x[4].std(ddof=1) for x in all_sim]);assert (sd>0).all();deviation=np.array([x[4]-x[3] for x in all_sim]).T/sd;crit=np.quantile(abs(deviation).max(1),.95);simrows=[dict(variant=x[0],learner=x[1],comparator=x[2],estimate=x[3],lo=x[3]-crit*s,hi=x[3]+crit*s,max_standardized_critical=crit) for x,s in zip(all_sim,sd)];pd.DataFrame(simrows).to_csv(out/'simultaneous_rank70.csv',index=False)
 (out/'verification.json').write_text(json.dumps({'checks':checks,'fits':sum(c['fit_windows'] for c in checks),'cohorts':[28202,29059],'bootstrap_draws':B,'source_sha256':hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),'simultaneous_family':8,'all_actions_rebuilt':True,'completed_logit_action_checks':'PASS' if all((pred_dir/f'{v}_logit'/'individual_actions.csv.gz').is_file() for v in VARIANTS) else 'NOT AVAILABLE (fresh refits)','seconds':round(time.monotonic()-start,2)},indent=2)+'\n')
 print(pd.DataFrame(simrows).to_string(index=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('predictions',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.source,a.predictions,a.output)
