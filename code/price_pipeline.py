"""Evaluate the price tasks and their numerical and decision sensitivities."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,subprocess,sys,tempfile,time,zipfile
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
EXTENSION=ROOT/'extensions/current_reference'
PARSER=ROOT/'extensions/parser_sensitivity'
RETENTION=ROOT/'extensions/retention_sensitivity'
CONCENTRATION=ROOT/'extensions/concentration_sensitivity'
ADDITIONAL=ROOT/'extensions/additional_comparators'
from integrity import verify_release

STAGES = {
    'core_result_contract': 'Checking the earlier-price result schema',
    'extension_result_contract': 'Checking the matched-task result schema',
    'core_49_tables': 'Earlier-price analyses',
    'target_specific_extension': 'Matched price tasks',
    'extension_block_sensitivity': 'Resampling sensitivity',
    'parser_sensitivity': 'Decimal-parsing sensitivity',
    'retention_sensitivity': 'Retention sensitivity',
    'concentration_sensitivity': 'Concentration sensitivity',
    'additional_comparators': 'Additional comparators',
}

def run(output):
    start=time.monotonic()
    count=verify_release(ROOT)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='information-service-full-release-') as folder:
        temp=Path(folder);logs=temp/'execution_logs';logs.mkdir()
        def execute(name,args):
            print('Progress: '+STAGES[name],flush=True)
            with (logs/(name+'.log')).open('w',encoding='utf-8') as log:
                with subprocess.Popen([sys.executable,'-B']+list(map(str,args)),cwd=ROOT,env=env,
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,encoding='utf-8',errors='replace',bufsize=1) as result:
                    for line in result.stdout:
                        log.write(line)
                        if line.startswith('Progress: '):
                            print(line,end='',flush=True)
                    result.wait()
            if result.returncode:
                print((logs/(name+'.log')).read_text(),flush=True)
                raise RuntimeError(name+' failed; exit '+str(result.returncode))
        execute('core_result_contract',[ROOT/'code/test_result_contract.py'])
        execute('extension_result_contract',[EXTENSION/'test_extension_contract.py'])
        execute('core_49_tables',[ROOT/'code/core_pipeline.py','--mode','core','--output',temp/'core_results.zip'])
        execute('target_specific_extension',[EXTENSION/'evaluate_matched_targets.py',EXTENSION/'data',temp/'extension_results','--verify','--reference',EXTENSION/'reference','--panel',ROOT/'data/quarters.csv.gz'])
        execute('extension_block_sensitivity',[EXTENSION/'extension_block_sensitivity.py',EXTENSION/'data/matched_target_predictions_2026.csv.gz',temp/'extension_results/extension_block_sensitivity.csv'])
        execute('parser_sensitivity',[PARSER/'evaluate_parser_sensitivity.py',ROOT,temp/'parser_results','--verify'])
        execute('retention_sensitivity',[RETENTION/'evaluate_retention_sensitivity.py',temp/'retention_results','--repository',ROOT,'--verify','--reference',RETENTION/'reference'])
        execute('concentration_sensitivity',[CONCENTRATION/'evaluate_concentration_sensitivity.py','--repository',ROOT,'--output-dir',temp/'concentration_results','--verify','--reference',CONCENTRATION/'reference'])
        execute('additional_comparators',[ADDITIONAL/'evaluate_comparators.py',ROOT,temp/'additional_results'])
        additional=json.loads((temp/'additional_results/verification.json').read_text())
        if (additional['tables'],additional['rows'],additional['mask_checks'])!=(5,686,36):raise ValueError('Unexpected additional comparator coverage')
        with zipfile.ZipFile(temp/'core_results.zip') as z:
            if z.testzip():raise ValueError('Core results ZIP CRC failure')
            original=json.loads(z.read('results/summary.json'))
            if original['reference_tables']!=49:raise ValueError('Expected 49 original numerical tables')
        extra=json.loads((temp/'extension_results/verification.json').read_text())
        if len(extra['numeric_comparisons'])!=5 or extra['mask_checks']!=36 or not extra['panel_eligibility_and_labels_verified']:
            raise ValueError('Unexpected extension verification coverage')
        spec=importlib.util.spec_from_file_location('extension_evaluation',EXTENSION/'evaluate_matched_targets.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        sensitivity=module.compare_result_table(pd.read_csv(temp/'extension_results/extension_block_sensitivity.csv',float_precision='round_trip'),pd.read_csv(EXTENSION/'reference/extension_block_sensitivity.csv',float_precision='round_trip'),['target','policy','metric','contrast','resampling'])
        if sensitivity['rows']!=36:raise ValueError('Unexpected uncertainty sensitivity coverage')
        extra['numeric_comparisons']['extension_block_sensitivity']=sensitivity
        (temp/'extension_results/verification.json').write_text(json.dumps(extra,indent=2)+'\n')
        checks=pd.DataFrame([dict(table=k+'.csv',rows=v['rows'],status='PASS',max_absolute_difference=v['maximum_absolute_difference']) for k,v in extra['numeric_comparisons'].items()])
        checks.to_csv(temp/'extension_results/table_checks.csv',index=False)
        ci=pd.read_csv(temp/'extension_results/paired_contrasts.csv')
        result=ci.query('target=="10" and policy=="rank" and metric=="mae" and contrast=="refresh_vs_augmentation"')
        if len(result)!=1:raise ValueError('Missing current-reference refresh contrast')
        row=result.iloc[0]
        parser=json.loads((temp/'parser_results/verification.json').read_text())
        if parser['reference_tables']!=6 or parser['mask_checks']!=72 or parser['all_mask_mismatches']:
            raise ValueError('Unexpected numerical sensitivity coverage')
        retention=json.loads((temp/'retention_results/verification.json').read_text())
        if (retention['reference_tables']!=2 or retention['n']!=28202 or
            retention['joint_family_comparisons']!=10 or len(retention['mask_checks_at_70pct'])!=4 or
            any(x['mismatches'] for x in retention['mask_checks_at_70pct'])):
            raise ValueError('Unexpected retention sensitivity coverage')
        concentration=json.loads((temp/'concentration_results/verification.json').read_text())
        expected_concentration_rows={'concentration_intervals.csv':18,'leave_month_out.csv':20,'day_influence.csv':608,'influential_day_exclusions.csv':6}
        if (concentration['reference_tables']!=4 or concentration['n']!=28202 or
            concentration['rank_retained']!=19741 or
            {k:v['rows'] for k,v in concentration['numeric_comparisons'].items()}!=expected_concentration_rows):
            raise ValueError('Unexpected concentration sensitivity coverage')
        summary=dict(release_scientific_files=count,core_reference_tables=49,extension_reference_tables=6,parser_reference_tables=6,retention_reference_tables=2,concentration_reference_tables=4,additional_reference_tables=5,total_reference_tables=72,core_reference_rows=original['reference_rows'],extension_reference_rows=int(checks.rows.sum()),parser_reference_rows=sum(x['rows'] for x in parser['numeric_comparisons'].values()),retention_reference_rows=sum(x["rows"] for x in retention["numeric_comparisons"].values()),concentration_reference_rows=sum(x['rows'] for x in concentration['numeric_comparisons'].values()),additional_reference_rows=additional['rows'],additional_mask_checks=additional['mask_checks'],retention_mask_checks=4,retention_joint_family=10,extension_mask_checks=36,parser_mask_checks=72,core_result_contract_tests=6,extension_result_contract_tests=7,source_panel_eligibility_and_labels_verified=True,original_interaction_2026=original['interaction_2026'],current_reference_refresh_advantage=float(row.estimate),current_reference_refresh_interval=[float(row.lo),float(row.hi)],mode='Offline evaluation of saved predictions; no fitting, raw reconstruction or network',seconds=round(time.monotonic()-start,2))
        summary['total_reference_rows']=sum(summary[k] for k in ['core_reference_rows','extension_reference_rows','parser_reference_rows','retention_reference_rows','concentration_reference_rows','additional_reference_rows'])
        if summary['total_reference_rows']!=16366:
            raise ValueError('Unexpected combined numerical row count')
        (temp/'combined_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as delivery:
            with zipfile.ZipFile(temp/'core_results.zip') as original_zip:
                for info in original_zip.infolist():
                    if not info.is_dir():delivery.writestr('original/'+info.filename,original_zip.read(info.filename))
            for base,archive_name in [(temp/'extension_results','current_reference'),(temp/'parser_results','parser_sensitivity'),(temp/'retention_results','retention_sensitivity'),(temp/'concentration_results','concentration_sensitivity'),(temp/'additional_results','additional_comparators'),(logs,'execution_logs')]:
                for p in sorted(base.rglob('*')):
                    if p.is_file():delivery.write(p,archive_name+'/'+p.relative_to(base).as_posix())
            delivery.write(temp/'combined_summary.json','combined_summary.json')
        with zipfile.ZipFile(output) as z:
            if z.testzip():raise ValueError('Combined results ZIP CRC failure')
        print(json.dumps(summary,indent=2),flush=True)
        print('Results:',output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/information_timing_complete_results.zip')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    if a.verify_only:print('Verified',verify_release(ROOT),'release files')
    else:run(a.output.resolve())
