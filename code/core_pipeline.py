"""Reproduce the released numerical results in an isolated directory."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time, zipfile
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DISPLAY=['Table_1_Populations','Table_3_Information_Configurations','Table_4_Paired_Contrasts','Table_5A_Prior_Threshold_Levels','Table_5B_Prior_Threshold_Contrasts','Figure_2_Paired_Gains','Figure_3_Historical_Interactions']
DIAGNOSTICS=['reference_substitution','reference_substitution_context','fixed_policy_loss_boundary']
PRIMARY=['factorial_levels','monthly_budgets','monthly_contrasts','monthly_factorial_levels','paired_intervals','influence','price_subgroups','sample_context','Table_2_Descriptive_Statistics','prior_default_levels','prior_default_contrasts','prior_default_monthly','prior_roundtrip_levels','prior_roundtrip_contrasts','prior_roundtrip_monthly','interaction_robustness']
SECONDARY=dict([('policy_months','rich_policy_monthly'),('paired_new','rich_policy_contrasts'),('availability','availability_monthly'),('fallback_outcomes','fallback_monthly'),('age','forecast_age'),('mechanism','mechanism_levels'),('mechanism_uncertainty','mechanism_intervals'),('same_quarters_vintage','matched_forecast_vintages'),('archive_frontier','historical_frontier'),('archive_frontier_months','historical_frontier_monthly'),('archive_influence','historical_frontier_influence'),('joint_frontier_bands','historical_joint_bands'),('acquisition_equal_budget','acquisition_comparisons'),('acquisition_months','acquisition_monthly'),('physical_scores','physical_comparisons'),('physical_disagreement','physical_disagreement'),('full_product','full_product'),('untrained_and_lookahead','historical_rules_and_later_vintage'),('unused_may_timing','historical_projection')])

from integrity import verify_release as verify

FIT_ONLY_COLUMNS={'train_end','cal_end','cal_n','sklearn_version','train_n'}
FIT_METADATA_TABLES={'prior_default_monthly.csv','prior_roundtrip_monthly.csv'}

def compare(actual,expected):
    a=pd.read_csv(actual); b=pd.read_csv(expected)
    if expected.name in FIT_METADATA_TABLES:
        if not FIT_ONLY_COLUMNS.issubset(b.columns):
            raise ValueError('Required fit metadata missing: '+expected.name)
        b=b.drop(columns=sorted(FIT_ONLY_COLUMNS))
    if list(a.columns)!=list(b.columns):
        raise ValueError('Scientific columns or order differ: '+actual.name)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-9,atol=1e-9)
    return len(a)

def execute(root,mode,output):
    start=time.monotonic(); n_hash=verify(root)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='information-timing-') as tmp:
        work=Path(tmp)
        for d in ['code','data','reference','provenance']:
            shutil.copytree(root/d,work/d,ignore=shutil.ignore_patterns('__pycache__'))
        (work/'results').mkdir()
        scripts=['replay','evaluate_prior']
        if mode=='core': scripts+=['evaluate','evaluate_physical','evaluate_product','exchanges','stability','robustness','current_price_common','target_transport']
        scripts+=['scope_diagnostics','build_display_tables']
        labels={'replay':'Earlier-price decisions','evaluate_prior':'Prior thresholds',
                'evaluate':'Forecast vintages and information configurations',
                'evaluate_physical':'Physical forecasts','evaluate_product':'Product forecasts',
                'exchanges':'Information exchanges','stability':'Stability checks',
                'robustness':'Resampling and subgroup checks',
                'current_price_common':'Common-cohort price comparisons',
                'target_transport':'Target comparisons','scope_diagnostics':'Scope checks',
                'build_display_tables':'Earlier-price tables and figure data'}
        for script in scripts:
            print('Progress: '+labels[script],flush=True)
            subprocess.run([sys.executable,'-B',str(work/'code'/f'{script}.py')],cwd=work,env=env,check=True)
        names={n:n for n in PRIMARY+DISPLAY+DIAGNOSTICS}
        if mode=='core':
            names.update(SECONDARY)
            names.update({n:n for n in ['current_price_common_cohort','current_price_contrasts','transport_cells','transport_contrasts']})
        checks=[]
        for a,b in names.items():
            count=compare(work/'results'/f'{a}.csv',work/'reference'/f'{b}.csv')
            checks.append({'table':b+'.csv','rows':count,'status':'PASS'})
        # Stored refit scores are evaluated above; fresh fitting is a separate command.
        z=pd.read_csv(work/'results/paired_intervals.csv'); r=z.query("year==2026 and metric=='rank70' and contrast=='interaction' and block=='7'")
        if len(r)!=1: raise ValueError('Main contrast missing')
        r=r.iloc[0]
        print(f"2026 interaction: {r.point:.6f} EUR/MWh [{r.lo:.6f}, {r.hi:.6f}]",flush=True)
        pd.DataFrame(checks).to_csv(work/'results/table_checks.csv',index=False)
        info=dict(mode=mode,scientific_files=n_hash,reference_tables=len(checks),reference_rows=sum(x['rows'] for x in checks),observations=53791,interaction_2026=float(r.point),interval_2026=[float(r.lo),float(r.hi)],numpy=np.__version__,pandas=pd.__version__,seconds=round(time.monotonic()-start,2))
        (work/'results/summary.json').write_text(json.dumps(info,indent=2)+'\n')
        output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
            for p in sorted((work/'results').glob('*')):
                if p.is_file(): zf.write(p,'results/'+p.name)
        with zipfile.ZipFile(output) as zf:
            if zf.testzip(): raise ValueError('Invalid output archive')
        print(f"PASS: {len(checks)} numerical tables; {info['seconds']:.1f} seconds; {output}",flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['quick','core'],default='core')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/information_timing_results.zip')
    a=p.parse_args();execute(ROOT,a.mode,a.output.resolve())
