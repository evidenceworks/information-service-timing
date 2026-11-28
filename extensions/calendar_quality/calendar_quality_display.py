"""Display table for the calendar-quality sensitivity."""
from pathlib import Path
import argparse
import pandas as pd

def run(input,output):
    m=pd.read_csv(input).pivot(index='threshold',columns=['scenario','input_cutoff'],values='exclusion_ratio'); result=pd.DataFrame({'threshold':m.index,'archived_minute5':m['archived_signs',5].values,'unresolved_DataIssue_minute5':m['DataIssue_unresolved',5].values,'archived_minute10':m['archived_signs',10].values,'unresolved_DataIssue_minute10':m['DataIssue_unresolved',10].values}); result.to_csv(output,index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.input,a.output)
