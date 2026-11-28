"""Reproduce the category and crossing experiments locally from saved scores and minute records."""
import argparse, gzip, hashlib, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OP=ROOT/'extensions/operational'
SC=ROOT/'extensions/scene_timing'

def same_tables(result,reference):
    receipts={}
    for f in sorted(reference.glob('*.csv*')):
        g=result/f.name
        a=pd.read_csv(f,float_precision='round_trip',low_memory=False)
        b=pd.read_csv(g,float_precision='round_trip',low_memory=False)
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-12,rtol=1e-12)
        receipts[f.name]=len(a)
    return receipts

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    # Existing category programs use suffix-addressed ZIP members. Supply just their inputs.
    with tempfile.TemporaryDirectory() as tmp:
        small=Path(tmp)/'source.zip'
        with zipfile.ZipFile(small,'w') as z:
            for p in [ROOT/'data/quarters.csv.gz',*(ROOT/'extensions/additional_comparators/product').glob('*_predictions.csv.gz')]:
                z.write(p,'repository/information-service-timing/'+p.relative_to(ROOT).as_posix())
        print('Progress: Category decisions and uncertainty intervals',flush=True)
        subprocess.run([sys.executable,str(OP/'TFSC_Evaluate_Action_Extension.py'),str(small),str(OP/'results'),str(out/'categories')],check=True)
    print('Progress: Matched alert histories',flush=True)
    subprocess.run([sys.executable,str(SC/'replay.py'),str(out/'scenes')],check=True)
    result={'category_tables':same_tables(out/'categories',OP/'evaluation'),
            'scene_tables':same_tables(out/'scenes',SC/'results')}
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    run(cli.parse_args().output.resolve())
