"""Regression tests: exact scientific schema, values, and explicit fit metadata."""
from pathlib import Path
import sys,tempfile,unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core_pipeline import compare,FIT_ONLY_COLUMNS
class Contract(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
 def tearDown(self): self.tmp.cleanup()
 def run_case(self,actual,expected,name='example.csv'):
  a=self.root/'actual.csv';e=self.root/name;actual.to_csv(a,index=False);expected.to_csv(e,index=False);return compare(a,e)
 def test_exact(self):
  d=pd.DataFrame({'cell':['a'],'gain':[.1]});self.assertEqual(self.run_case(d,d),1)
 def test_dropped_result_column_fails(self):
  d=pd.DataFrame({'cell':['a'],'gain':[.1]})
  with self.assertRaises(ValueError):self.run_case(d[['cell']],d)
 def test_unexpected_result_column_fails(self):
  d=pd.DataFrame({'cell':['a'],'gain':[.1]})
  with self.assertRaises(ValueError):self.run_case(d.assign(extra=1),d)
 def test_changed_value_fails(self):
  d=pd.DataFrame({'cell':['a'],'gain':[.1]})
  with self.assertRaises(AssertionError):self.run_case(d.assign(gain=.2),d)
 def test_documented_fit_metadata(self):
  d=pd.DataFrame({'cell':['a'],'gain':[.1]});e=d.assign(**{x:1 for x in FIT_ONLY_COLUMNS})
  self.assertEqual(self.run_case(d,e,'prior_default_monthly.csv'),1)
 def test_unlisted_metadata_exception_fails(self):
  d=pd.DataFrame({'cell':['a'],'gain':[.1]});e=d.assign(**{x:1 for x in FIT_ONLY_COLUMNS})
  with self.assertRaises(ValueError):self.run_case(d,e)
if __name__=='__main__':unittest.main()
