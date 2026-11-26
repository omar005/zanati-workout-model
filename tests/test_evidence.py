"""Regression checks against known preserved defects, without model inference."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research/evaluation'))
from workout_eval_checks_20261112 import audit_workout, parse_dose, parse_rest

class EvidenceRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles={p['case_id']:p for p in json.loads((ROOT/'data/benchmarks/profiles.json').read_text(encoding='utf-8'))['profiles']}
        rows=[json.loads(line) for line in (ROOT/'data/benchmarks/outputs.jsonl').read_text(encoding='utf-8').splitlines()]
        cls.rows={(r['case_id'],r['arm']):r for r in rows}

    def test_preserved_bf16_duration_failure_despite_full_judge_time_credit(self):
        row=self.rows['P020','trained_bf16']
        fresh=audit_workout(self.profiles['P020'],row)
        monday=next(x for x in fresh['minimum_time_flags'] if x['day']=='Monday')
        self.assertEqual(monday['known_minimum_seconds'],49*60)
        self.assertEqual(monday['available_cap_seconds'],45*60)
        self.assertEqual(row['judge_output']['scores']['S2'],2)

    def test_original_q4_has_its_own_seventy_minute_failure(self):
        row=self.rows['P013','original_q4']
        fresh=audit_workout(self.profiles['P013'],row)
        self.assertTrue(any(x.get('known_minimum_seconds')==70*60 for x in fresh['minimum_time_flags']))

    def test_incomplete_trained_output_is_retained_as_zero(self):
        row=self.rows['P030','trained_q4']
        self.assertFalse(row['accepted_workout'])
        self.assertEqual(row['judge_output']['scored_pct'],0)

    def test_repetition_dose_does_not_invent_a_work_duration(self):
        dose=parse_dose('3 x 10 reps')
        self.assertEqual(dose['status'],'explicit')
        self.assertIsNone(dose['work_min_seconds'])

    def test_rest_between_sessions_is_not_exercise_rest(self):
        self.assertEqual(parse_rest('48 hours between sessions')['status'],'not_explicit')

    def test_two_assessment_sources_have_same_case_content(self):
        folder=ROOT/'paper/source'
        a=json.loads((folder/'claude_assessment_original.json').read_text(encoding='utf-8'))
        b=json.loads((folder/'review_copy_supplied_for_manuscript.json').read_text(encoding='utf-8'))
        self.assertEqual(a['cases'],b['cases'])
        self.assertNotEqual(a.get('assessment_type'),b.get('assessment_type'))

if __name__=='__main__':unittest.main()
