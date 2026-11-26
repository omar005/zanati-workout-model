"""Recompute recorded literal checks and compare public output/score evidence."""
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research/evaluation'))
from workout_eval_checks_20261112 import audit_workout, primary_values

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def verify():
    profiles=json.loads((ROOT/'data/benchmarks/profiles.json').read_text(encoding='utf-8'))['profiles']
    profiles={p['case_id']:p for p in profiles}
    assert len(profiles)==43 and all(p['synthetic'] is True for p in profiles.values())
    assert Counter(p['subset'] for p in profiles.values())=={'core':36,'edge_case':7}
    assert len({p['scenario_group'] for p in profiles.values()})==25
    scores=json.loads((ROOT/'paper/source/analysis_data.json').read_text(encoding='utf-8'))
    scores={c['case_id']:c for c in scores['cases']}
    main=read_jsonl(ROOT/'data/benchmarks/outputs.jsonl')
    follow=read_jsonl(ROOT/'data/benchmarks/l40s_outputs.jsonl')
    assert len(main)==172 and len(follow)==43
    assert len({(r['case_id'],r['arm']) for r in main})==172
    byarm=defaultdict(list)
    for row in main+follow:
        assert hashlib.sha256(row['response'].encode('utf-8')).hexdigest()==row['response_utf8_sha256']
        assert row['scenario_group']==profiles[row['case_id']]['scenario_group']
        fresh=primary_values(audit_workout(profiles[row['case_id']],row))
        retained=primary_values(row['deterministic_checks'])
        assert fresh==retained,(row['case_id'],row['arm'],fresh,retained)
        if row['arm']!='trained_q4_l40s':
            assert row['judge_output']==scores[row['case_id']]['arms'][row['arm']]
        byarm[row['arm']].append(row)
    result={}
    for arm,rows in byarm.items():
        assert len(rows)==43 and len({r['case_id'] for r in rows})==43
        counts=Counter()
        for row in rows:counts.update(primary_values(row['deterministic_checks']))
        result[arm]={'profiles':43,'mean_pct':statistics.mean(r['judge_output']['scored_pct'] for r in rows),
            'accepted_workouts':sum(r['accepted_workout'] for r in rows),
            'literal':dict(counts),'additional_grounding_flags':sum(bool(r['additional_grounding_flags']) for r in rows),
            'zero_scores':{k:sum(r['judge_output']['scores'][k]==0 for r in rows) for k in ['S1','S2','S3']}}
    expected={'original_bf16':(34,5,0,28,10,0,5,[9,33,20]),
              'original_q4':(36,0,0,26,11,1,0,[9,34,25]),
              'trained_bf16':(40,37,2,10,3,1,5,[3,7,11]),
              'trained_q4':(41,27,1,20,8,3,2,[3,19,14])}
    for arm,(accepted,dose,alternatives,equipment,consistency,time,grounding,zeros) in expected.items():
        r=result[arm];l=r['literal']
        assert [r['accepted_workouts'],l['all_exercise_doses_and_rests_explicit'],l['all_exercises_have_named_distinct_alternatives'],
                l['unlisted_equipment_flagged'],l['literal_inconsistency_flagged'],l['minimum_time_violation_flagged'],
                r['additional_grounding_flags'],list(r['zero_scores'].values())]==[accepted,dose,alternatives,equipment,consistency,time,grounding,zeros],arm
    assert result['trained_q4_l40s']['mean_pct']==60.425581395348836
    return {'status':'all_215_saved_output_records_and_literal_counts_verified','arms':result,
            'new_model_calls':0,'clinical_validation':False}

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
