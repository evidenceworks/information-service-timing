"""Regression guards for strict result comparison, independent of model fitting."""
import unittest
import pandas as pd
from evaluate_matched_targets import compare_result_table

class ResultContract(unittest.TestCase):
    def setUp(self):
        self.expected=pd.DataFrame({'key':['a','b'],'estimate':[.1,.2],'scope':['fixed','fixed']})
    def reject(self,actual):
        with self.assertRaises((ValueError,AssertionError)):
            compare_result_table(actual,self.expected,['key'])
    def test_equal_permuted_rows(self):
        self.assertEqual(compare_result_table(self.expected.iloc[::-1],self.expected,['key'])['rows'],2)
    def test_missing_column(self):
        self.reject(self.expected.drop(columns='scope'))
    def test_added_column(self):
        self.reject(self.expected.assign(unexpected=1))
    def test_duplicated_key(self):
        self.reject(pd.concat([self.expected,self.expected.iloc[:1]],ignore_index=True))
    def test_changed_key(self):
        a=self.expected.copy();a.loc[0,'key']='c';self.reject(a)
    def test_changed_text(self):
        a=self.expected.copy();a.loc[0,'scope']='different';self.reject(a)
    def test_changed_number(self):
        a=self.expected.copy();a.loc[0,'estimate']+=.001;self.reject(a)

if __name__=='__main__':unittest.main()
