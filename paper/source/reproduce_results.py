"""Reproduce the manuscript's main statistics using Python's standard library."""
import json
import random
import statistics
from collections import defaultdict
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

def compare(cases, left, right):
    grouped=defaultdict(list)
    differences=[]
    for row in sorted(cases,key=lambda x:x["case_id"]):
        change=row["arms"][right]["scored_pct"]-row["arms"][left]["scored_pct"]
        differences.append(change)
        grouped[row["scenario_group"]].append(change)
    keys=sorted(grouped)
    rng=random.Random(20261122)
    draws=sorted(statistics.mean(v for g in rng.choices(keys,k=len(keys)) for v in grouped[g]) for _ in range(2000))
    return {"delta_pp":statistics.mean(differences),"interval":[draws[50],draws[1950]],
            "wins":sum(v>0 for v in differences),"ties":sum(v==0 for v in differences),
            "losses":sum(v<0 for v in differences)}

def main():
    data=json.loads((Path(__file__).parent/"analysis_data.json").read_text(encoding="utf-8"))
    cases=data["cases"]
    assert len(cases)==43 and len({r["scenario_group"] for r in cases})==25
    for row in cases:
        applicable = []
        for arm in row["arms"].values():
            scores = arm["scores"]
            valid = {k:v for k,v in scores.items() if isinstance(v, (int, float))}
            assert len(scores)==15 and set(valid.values()) <= {0,1,2}
            assert set(scores)-set(valid) <= {"S1"}
            assert arm["total_score"]==sum(valid.values())
            assert arm["max_score"]==2*len(valid)
            pct=(Decimal(100)*Decimal(sum(valid.values()))/Decimal(2*len(valid))).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP)
            assert float(pct)==arm["scored_pct"]
            applicable.append(set(valid))
        assert all(s==applicable[0] for s in applicable)
    means={role:statistics.mean(r["arms"][role]["scored_pct"] for r in cases) for role in cases[0]["arms"]}
    assert means==data["model_means_pct"]
    specs=(("BF16 trained minus original","original_bf16","trained_bf16"),
           ("Q4 trained minus original","original_q4","trained_q4"),
           ("Original Q4 minus BF16","original_bf16","original_q4"),
           ("Trained Q4 minus BF16","trained_bf16","trained_q4"))
    results={name:compare(cases,left,right) for name,left,right in specs}
    assert results==data["comparisons"]
    root=Path(__file__).parent
    provenance=json.loads((root/'analysis_provenance.json').read_text(encoding='utf-8'))
    grouped=defaultdict(list)
    for row in sorted(cases,key=lambda x:x['case_id']):
        grouped[row['scenario_group']].append(row['arms']['trained_q4']['scored_pct']-row['arms']['trained_bf16']['scored_pct'])
    group_means={g:statistics.mean(v) for g,v in grouped.items()}
    keys=sorted(group_means); rng=random.Random(20261122)
    draws=sorted(statistics.mean(group_means[g] for g in rng.choices(keys,k=len(keys))) for _ in range(2000))
    sensitivity=provenance['post_hoc_group_equal_sensitivity']
    assert sensitivity['delta_pp']==statistics.mean(group_means.values())
    assert sensitivity['interval_pp']==[draws[50],draws[1950]]
    original=json.loads((root/'review_copy_supplied_for_manuscript.json').read_text(encoding='utf-8'))
    revised=json.loads((root/'developer_review.json').read_text(encoding='utf-8'))
    assert original['cases']==revised['cases']
    upstream=json.loads((root/'claude_assessment_original.json').read_text(encoding='utf-8'))
    assert upstream['cases']==original['cases']
    summary=json.loads((root/'review_summary.json').read_text(encoding='utf-8'))
    byid={c['case_id']:c for c in original['cases']}
    assert len(byid)==12
    assert Counter(c['pair_preference'] for c in original['cases'])==summary['raw_A_B_preferences']
    for kind,ids in summary['category_membership'].items():
        subset=[byid[i] for i in ids]
        for dimension,counts in summary['by_comparison_type'][kind]['dimensions'].items():
            actual=Counter(c[o][dimension]['rating'] for c in subset for o in ['output_A','output_B'])
            assert dict(actual)=={k:v for k,v in counts.items() if v}
        assert dict(Counter(c['serious_concern'][o]['status'] for c in subset for o in ['A','B']))==summary['by_comparison_type'][kind]['serious_concerns']
    screens=json.loads((root/'screen_results.json').read_text(encoding='utf-8'))
    assert sum(c['BF16_pass'] is not None for c in screens['checks'])==10
    assert sum(c['Q4_A40_pass'] is not None for c in screens['checks'])==11
    assert sum(c['BF16_pass'] is False for c in screens['checks'])==1
    assert sum(c['Q4_A40_pass'] is False for c in screens['checks'])==9
    print(json.dumps({"status":"exact_saved_statistics_reproduced","profiles":43,"groups":25,
                      "means_pct":means,"comparisons":results,
                      "criterion_percentages_verified":172,"review_ratings_unchanged":True,
                      "review_aggregate_checks":"passed","post_hoc_group_equal_sensitivity":sensitivity},indent=2))

if __name__=="__main__":
    main()
