import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

spec=importlib.util.spec_from_file_location('returns_checker',Path(__file__).parents[1]/'scripts/check_bc_returns.py')
checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)


class RealTraceReturnTests(unittest.TestCase):
    def rows(self):
        return [dict(player=p,action=0,rewards_points=r,terminated=t==3,truncated=False)
                for t,(p,r) in enumerate(zip([0,1,0,2],
                    [[0]*4,[-1000,0,0,0],[0]*4,[-8000,0,9000,0]]))]

    def test_nonactor_payment_and_future_not_total(self):
        report, details=checker.audit_hand(self.rows())
        self.assertEqual(report['nonactor_payment_events'],2)
        self.assertEqual([d['future_own_points'] for d in details],[-9000,0,-8000,9000])
        self.assertEqual([d['duration'] for d in details],[2,3,2,1])
        self.assertEqual(details[0]['own_immediate_points'],0)

    def test_early_terminal_and_truncation_rejected(self):
        for key in ('terminated','truncated'):
            rows=self.rows();rows[0][key]=True
            with self.assertRaises(ValueError):checker.audit_hand(rows)

    def test_single_event(self):
        rows=[dict(player=1,action=0,rewards_points=[-1000,1000,0,0],terminated=True,truncated=False)]
        _,details=checker.audit_hand(rows)
        self.assertEqual(details[0]['future_own_points'],1000)
        self.assertEqual(details[0]['zero_value_mc_advantage'],1)

    def test_wrong_return_oracle_rejects(self):
        original=checker.decision_gae
        def broken(*args,**kwargs):
            out=original(*args,**kwargs)
            out.targets[0,0]+=1
            return out
        with patch.object(checker,'decision_gae',side_effect=broken):
            with self.assertRaises(AssertionError):checker.audit_hand(self.rows())

    def test_reference_device_path_comparison(self):
        report,_=checker.audit_hand(self.rows(),device_fn=checker.decision_gae)
        self.assertEqual(report['cases_checked'],4)
        self.assertTrue(all(x==0 for x in report['device_max_abs_errors'].values()))
