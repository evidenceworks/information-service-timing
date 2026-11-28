"""Action-category evaluation using the matched analytical panel and preserved predictions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from zipfile import ZipFile
import argparse,json,hashlib,sys,time
import numpy as np,pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
ARMS=['price_only','t8f0','t8f10','t8full','t10f0','t10f10','t10full']
VARIANTS=['default','round_trip']
DAYS=pd.date_range('2026-01-01','2026-10-31',tz='UTC')
COSTS=[.25,.5,1,2,4]
# indices 0=low/charge, 1=idle, 2=high/discharge; exact threshold ties idle.
def category(p):return np.select([p<11,p>179],[0,2],default=1).astype(np.int8)
def read(z,tail,variant='round_trip'):
 n=[x for x in z.namelist() if x.endswith(tail)];assert len(n)==1,(tail,n)
 return pd.read_csv(z.open(n[0]),compression='gzip',float_precision='round_trip' if variant=='round_trip' else None,parse_dates=['quarter']).set_index('quarter').sort_index()
def prepare(d):
 for h in (8,10):
  d[f'absprice{h}']=d[f'price{h}'].abs();d[f'loss{h}']=(d[f'price{h}']-d.final_price).abs()
  for c in ('si','momentum','ace'):d[f'x_{c}{h}']=np.arcsinh(d[f'{c}{h}']/50)
  p=d[f'short{h}'].clip(.001,.999);d[f'logodds{h}']=np.log(p/(1-p))
 d['distance']=np.minimum(abs(d.price10-11),abs(d.price10-179));d['month']=d.index.strftime('%Y-%m');d['proposal']=category(d.price10);d['reference']=np.where(d.final_price.notna(),category(d.final_price),-1).astype(np.int8)
 return d
BASE=['price10','absprice10','gap10','range10','distance'];FULL=[f'bin{i}' for i in range(6)]+['point_si']
def features(tag):
 if tag=='price_only':return BASE
 h=int(tag[1:3].rstrip('f'));return BASE+[f'x_{c}{h}' for c in ('si','momentum','ace')]+(['logodds10'] if tag.endswith(('f10','full')) else [])+(FULL if tag.endswith('full') else [])
def valid(d,tag):
 ok=np.isfinite(d[features(tag)]).all(axis=1).to_numpy()
 if tag.endswith(('f10','full')):ok &= d.state10.eq('valid').to_numpy()
 return ok
def rank_trigger(scores,proposal,months,idx):
 # high confidence first; later quarter first for ties
 keep=np.zeros(len(scores),dtype=bool)
 for m in np.unique(months):
  j=np.flatnonzero((months==m)&(proposal!=1));k=round(.7*len(j));order=np.lexsort((-idx.asi8[j],-scores[j]));keep[j[order[:k]]]=True
 return keep
def gate(proposal,keep):return np.where((proposal!=1)&keep,proposal,1).astype(np.int8)
def matrix(m):
 return np.array([[0,1,2],[m,0,m],[2,1,0]],float) # action row, reference col

def cost_action(probs,m):return np.argmin(probs@matrix(m).T,axis=1).astype(np.int8)
def flags(action,ref):
 f=(action!=1)&(ref==1);w=(action!=1)&(ref!=1)&(action!=ref);miss=(action==1)&(ref!=1);c=(action==ref)&(ref!=1)
 return f,w,miss,c

def daily(d,arr):return pd.DataFrame(arr,index=d.index).groupby(d.index.normalize()).sum().reindex(DAYS,fill_value=0).to_numpy()
def run(zip_path,out):
 start=time.monotonic();out.mkdir(exist_ok=True,parents=True);levels_out=[];monthly_out=[];confusion_out=[];daily_out=[];windows=[];pred=[];calibration=[];pilot=[];quality=[];action_wide=[]
 with ZipFile(zip_path) as z:
  for variant in os.environ.get('TFSC_VARIANT',','.join(VARIANTS)).split(','):
   d=prepare(read(z,'/data/quarters.csv.gz',variant));assert d.index.max()<=pd.Timestamp('2026-10-31 23:45',tz='UTC')
   archive=read(z,f'/additional_comparators/product/{variant}_predictions.csv.gz');test_keys=archive.index
   need=['final_si','loss8','loss10','absprice8','absprice10','range8','range10','gap8','gap10']+[f'x_{c}{h}' for h in (8,10) for c in ('si','momentum','ace')]+['logodds8','logodds10']
   common=d.dropna(subset=need);assert common.state8.eq('valid').all() and common.state10.eq('valid').all();assert np.isfinite(common[FULL]).all().all();assert common.loc['2026'].index.equals(test_keys)
   assert len(test_keys)==28202 and np.allclose(d.loc[test_keys,'loss10'],archive.loss10,atol=1e-9,rtol=0)
   broad=d.loc['2026'].loc[lambda x:x.price10.notna()].copy();assert len(broad)==29063
   # Verify fixed-score pilot and compare exact trigger budgets with the same MAE scores.
   dd=d.loc[test_keys];proposal=dd.proposal.to_numpy();ref=dd.reference.to_numpy();month=dd.month.to_numpy()
   for tag in ARMS:
    risk=archive['r10_'+tag].to_numpy();k=archive['rank10_'+tag].to_numpy(bool);assert k.sum()==19741
    for pol,k0 in [('original_all_indications',k),('equal_trigger_budget',rank_trigger(-risk,proposal,month,dd.index)),('original_prior',archive['prior10_'+tag].to_numpy(bool))]:
     action=gate(proposal,k0);f,w,miss,c=flags(action,ref)
     pilot.append(dict(variant=variant,arm=tag,policy=pol,eligible=len(dd),retained_indications=int(k0.sum()),proposed=int((proposal!=1).sum()),executed=int((action!=1).sum()),retained_category_disagreement=int((k0&(proposal!=ref)).sum()),false_trigger=int(f.sum()),wrong_direction=int(w.sum()),missed=int(miss.sum()),correct_active=int(c.sum()),reference_active=int((ref!=1).sum()),mae=dd.loss10[k0].mean() if k0.any() else np.nan))
   for learner in os.environ.get('TFSC_LEARNER','boost,logit').split(','):
    # Predictions are produced on all observed P10 rows, before final outcome filtering. Common sample extracted later.
    b=broad[['month','price10','final_price','proposal','reference']].copy()
    for tag in ARMS:
     for j in range(3):b[f'p_{tag}_{j}']=np.nan
     b['prior_'+tag]=False;b['fallback_'+tag]=0
    b['prior_distance']=False
    for m in sorted(b.month.unique()):
     T=pd.Timestamp(m+'-01',tz='UTC');C=T-pd.DateOffset(months=1);tr=common.loc[(common.index>=C-pd.Timedelta(days=180))&(common.index<C-pd.Timedelta(days=30))];ca=common.loc[(common.index>=C-pd.Timedelta(days=30))&(common.index<C)];te=broad[broad.month==m];assert len(tr)>0 and len(ca)>0 and tr.index.max()<ca.index.min()<te.index.min()
     assert np.array_equal(np.unique(tr.reference),[0,1,2]);cal_pro=ca.proposal.to_numpy();cal_active=cal_pro!=1
     distance_cut=np.quantile(ca.distance.to_numpy()[cal_active],.3);b.loc[te.index,'prior_distance']=(te.proposal!=1)&(te.distance>=distance_cut)
     price_p=None;price_thr=None
     for tag in ARMS:
      cols=features(tag); assert np.isfinite(tr[cols]).all().all() and np.isfinite(ca[cols]).all().all()
      if learner=='boost':model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=1,learning_rate=.06,early_stopping=False,random_state=2511)
      else:model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
      model.fit(tr[cols],tr.reference);assert np.array_equal(model.classes_,[0,1,2]);pca=model.predict_proba(ca[cols]);cut=float(np.quantile(pca[np.arange(len(ca)),cal_pro][cal_active],.3));ok=valid(te,tag)
      if tag=='price_only':
       p=np.eye(3)[te.proposal.to_numpy()];p[ok]=model.predict_proba(te.loc[ok,cols]);price_p=p.copy();price_thr=cut;threshold=np.full(len(te),cut);route=np.where(ok,0,2)
      else:
       p=price_p.copy();p[ok]=model.predict_proba(te.loc[ok,cols]);threshold=np.where(ok,cut,price_thr);route=np.where(ok,0,np.where(valid(te,'price_only'),1,2))
      assert np.isfinite(p).all() and np.allclose(p.sum(1),1);raw=te.proposal.to_numpy();confidence=p[np.arange(len(te)),raw]
      b.loc[te.index,[f'p_{tag}_{j}' for j in range(3)]]=p;b.loc[te.index,'prior_'+tag]=(raw!=1)&((confidence>=threshold)|(route==2));b.loc[te.index,'fallback_'+tag]=route
      windows.append(dict(variant=variant,learner=learner,month=m,arm=tag,train_n=len(tr),cal_n=len(ca),cal_triggers=int(cal_active.sum()),test_common_n=len(dd[dd.month==m]),test_observed_n=len(te),threshold=cut,train_start=str(tr.index.min()),train_end=str(tr.index.max()),cal_start=str(ca.index.min()),cal_end=str(ca.index.max())))
      calibration.append(dict(variant=variant,learner=learner,month=m,arm=tag,cal_triggers=int(cal_active.sum()),cal_retained=int((pca[np.arange(len(ca)),cal_pro][cal_active]>=cut).sum())))
     print(variant,learner,m,'fits',len(ARMS),flush=True)
    for cohort,x in [('matched',b.loc[test_keys]),('broad',b[b.final_price.notna()])]:
     assert x.final_price.notna().all();N=len(x);prop=x.proposal.to_numpy();ref=x.reference.to_numpy();mo=x.month.to_numpy();active=prop!=1
     if cohort=='broad':assert N==29059
     policies={'no_screen':{'raw':prop}}
     if cohort=='matched':
      policies['rank70_triggers']={'distance':gate(prop,rank_trigger(d.loc[x.index,'distance'].to_numpy(),prop,mo,x.index))}
      policies['mae_rank70_triggers']={tag:gate(prop,rank_trigger(-archive.loc[x.index,'r10_'+tag].to_numpy(),prop,mo,x.index)) for tag in ARMS}
     policies['prior70_triggers']={'distance':gate(prop,x.prior_distance.to_numpy(bool))}
     for tag in ARMS:
      p=x[[f'p_{tag}_{j}' for j in range(3)]].to_numpy();score=p[np.arange(N),prop];assert np.isfinite(p).all()
      if cohort=='matched':
       assert not x['fallback_'+tag].any();policies['rank70_triggers'][tag]=gate(prop,rank_trigger(score,prop,mo,x.index))
      policies['prior70_triggers'][tag]=gate(prop,x['prior_'+tag].to_numpy(bool))
      for m in COSTS:policies.setdefault('direct_M'+str(m),{})[tag]=cost_action(p,m)
      quality.append(dict(variant=variant,learner=learner,cohort=cohort,arm=tag,n=N,brier=np.mean(np.sum((p-np.eye(3)[ref])**2,axis=1)),log_loss=log_loss(ref,p,labels=[0,1,2]),primary_rows=int((x['fallback_'+tag]==0).sum()),price_fallback=int((x['fallback_'+tag]==1).sum()),raw_fallback=int((x['fallback_'+tag]==2).sum())))
     # Wide row-level actions and direct aggregation avoid a large long-form object table.
     keycols=['n','proposed','active','refactive','false','wrong','miss','correct']
     wide=pd.DataFrame({'quarter':x.index,'variant':variant,'learner':learner,'cohort':cohort,'proposal':prop,'reference':ref},index=x.index)
     for pol,arms in policies.items():
      for tag,a in arms.items():
       f,w,miss,c=flags(a,ref);ar=np.column_stack([np.ones(N,dtype=int),active,a!=1,ref!=1,f,w,miss,c]).astype(int)
       key=dict(variant=variant,learner=learner,cohort=cohort,policy=pol,arm=tag);wide[pol+'__'+tag]=a
       lv=dict(zip(keycols,ar.sum(0)));levels_out.append({**key,**lv})
       for m0 in np.unique(mo):monthly_out.append({**key,'month':m0,**dict(zip(keycols,ar[mo==m0].sum(0)))})
       for aa in range(3):
        for bb in range(3):confusion_out.append({**key,'action':aa,'reference':bb,'count':int(((a==aa)&(ref==bb)).sum())})
       da=pd.DataFrame(daily(x,ar),columns=keycols);da['day']=DAYS
       for kk,vv in key.items():da[kk]=vv
       daily_out.append(da)
     action_wide.append(wide)
    b.insert(0,'variant',variant);b.insert(1,'learner',learner);pred.append(b)
 pd.DataFrame(windows).to_csv(out/'fit_windows.csv',index=False);pd.DataFrame(calibration).to_csv(out/'calibration_counts.csv',index=False);pd.DataFrame(pilot).to_csv(out/'fixed_score_pilot_and_budget.csv',index=False);pd.DataFrame(quality).to_csv(out/'probability_quality_and_fallback.csv',index=False)
 pd.concat(pred).to_csv(out/'category_predictions.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5});del pred
 if os.environ.get('TFSC_FIT_ONLY','1')=='1':
  meta=dict(source=zip_path.name,fits=len(windows),numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,python=sys.version.split()[0]);(out/'fit_receipt.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True);return
 # Row-level actions and derived count tables.
 pd.concat(action_wide,ignore_index=True).to_csv(out/'individual_actions.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':5});del action_wide
 grouping=['variant','learner','cohort','policy','arm']; cols=['n','proposed','active','refactive','false','wrong','miss','correct']
 pd.DataFrame(monthly_out).to_csv(out/'monthly_actions.csv',index=False);pd.DataFrame(confusion_out).to_csv(out/'confusion.csv',index=False)
 levels=pd.DataFrame(levels_out);levels['wrong_trigger_rate']=(levels['false']+levels['wrong'])/levels.active;levels['correct_per_eligible']=levels.correct/levels.n;levels['miss_per_eligible']=levels.miss/levels.n;levels['loss_F1_W2_M1']=(levels['false']+2*levels['wrong']+levels['miss'])/levels.n;levels['policy_M']=levels.policy.map(lambda p:float(p[8:]) if p.startswith('direct_M') else 1.);levels['loss_at_policy_M']=(levels['false']+2*levels['wrong']+levels.policy_M*levels['miss'])/levels.n;levels.to_csv(out/'action_levels.csv',index=False)
 rng=np.random.default_rng(261127);N=len(DAYS);B=12000;idx=((rng.integers(N,size=(B,(N+6)//7))[...,None]+np.arange(7))%N).reshape(B,-1)[:,:N];W=np.zeros((B,N),np.int16);np.add.at(W,(np.arange(B)[:,None],idx),1)
 daily_counts=pd.concat(daily_out,ignore_index=True).set_index(grouping+['day']).sort_index();del daily_out
 daily_counts.to_csv(out/'daily_action_counts.csv.gz',compression={'method':'gzip','mtime':0,'compresslevel':5})
 boot={}; pts={}; contrasts=[];frontier=[];sim=[]
 def metrics(a):
  n,pr,k,ra,f,w,mi,c=a.T;assert (n>0).all() and (k>0).all();return np.column_stack([(f+w)/np.maximum(k,1),c/n,mi/n,(f+2*w+mi)/n,f/n,w/n])
 for key,g in daily_counts.groupby(level=list(range(5))):
  a=g.reset_index(level=list(range(5)),drop=True).reindex(DAYS,fill_value=0)[cols].to_numpy(dtype=float);p=a.sum(0,keepdims=True);r=W.astype(float)@a
  pts[key]=p.ravel();boot[key]=metrics(r)
 for key,pa in pts.items():
  v,l,c,p,a=key
  if a!='t10f0':continue
  for other in ['price_only','t8f0','t8f10','t8full','t10f10','t10full','distance']:
   o=(v,l,c,p,other)
   if o not in pts:continue
   pb=pts[o];sign=np.array([1,-1,1,1,1,1]);point=(metrics(pb[None,:])-metrics(pa[None,:])).ravel()*sign;diff=(boot[o]-boot[key])*sign;ci=np.quantile(diff,[.025,.975],axis=0)
   for j,m in enumerate(['wrong_trigger_rate','correct_per_eligible','miss_per_eligible','loss_F1_W2_M1','false_per_eligible','wrong_direction_per_eligible']):
    contrasts.append(dict(variant=v,learner=l,cohort=c,policy=p,comparator=other,metric=m,estimate=point[j],lo=ci[0,j],hi=ci[1,j]))
    if c=='matched' and p=='rank70_triggers' and other in ['t8f10','t8full'] and j==0:sim.append((v,l,other,point[j],diff[:,j]))
   # Loss at the specific decision weight used to generate each policy.
   if p.startswith('direct_M'):
    m=float(p[8:]);delta=diff[:,3]+(m-1)*diff[:,2];est=point[3]+(m-1)*point[2];ll,uu=np.quantile(delta,[.025,.975]);contrasts.append(dict(variant=v,learner=l,cohort=c,policy=p,comparator=other,metric='loss_at_policy_M',estimate=est,lo=ll,hi=uu))
   # loss comparator minus refresh; positive favors refresh, add extra forecast product cost if comparator is forecast-enabled.
   delta=(pb-pa);coeff=delta[[4,5,6]]/pa[0]
   frontier.append(dict(variant=v,learner=l,cohort=c,policy=p,comparator=other,eligible=int(pa[0]),delta_false_count=int(delta[4]),delta_wrong_count=int(delta[5]),delta_miss_count=int(delta[6]),coef_F=coeff[0],coef_W=coeff[1],coef_M=coeff[2],additional_product=int(other.endswith(('f10','full')))))
 sd=np.array([np.std(x[4],ddof=1) for x in sim]);assert len(sim)>0 and (sd>0).all();arr=np.array([x[4]-x[3] for x in sim]).T/sd;crit=float(np.quantile(np.max(abs(arr),axis=1),.95));simrows=[dict(variant=x[0],learner=x[1],comparator=x[2],estimate=x[3],lo=x[3]-crit*s,hi=x[3]+crit*s,max_standardized_critical=crit) for x,s in zip(sim,sd)]
 pd.DataFrame(contrasts).to_csv(out/'paired_contrasts.csv',index=False);pd.DataFrame(frontier).to_csv(out/'cost_boundary_coefficients.csv',index=False);pd.DataFrame(simrows).to_csv(out/'simultaneous_rank70.csv',index=False);np.savez_compressed(out/'bootstrap_rank_family.npz',draws=np.array([x[4] for x in sim]),points=np.array([x[3] for x in sim]),keys=np.array([x[:3] for x in sim]))
 # Distinct source records count is fixed, action counts/labels validated above. Fit provenance and version.
 meta=dict(source=zip_path.name,source_sha256=hashlib.file_digest(zip_path.open('rb'),'sha256').hexdigest(),fits=len(windows),matched_n=28202,broader_scorable=29059,draws=B,seed=261127,numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,python=sys.version.split()[0],seconds=round(time.monotonic()-start,2),simultaneous_family=len(sim));(out/'execution.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True);print(pd.DataFrame(simrows).to_string(index=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.source,a.output)
