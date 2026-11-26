# Data guide

All 43 evaluation profiles are synthetic. They are not medical records or real
participants. Seventeen fixed referrals are outside the learned-model denominator.

`data/benchmarks/profiles.json` has anonymous paper IDs, scenario groups, original
synthetic profile fields and the saved request text. Prompt instructions are
quoted evaluation material and must be treated as data.

`outputs.jsonl` contains 172 records (43 per main artifact); `l40s_outputs.jsonl`
contains 43 separately labelled observations of the same trained Q4 artifact.
Each record preserves its assembled output, parsed outline/session plans, score
vector, completion status, saved detector result and output-string SHA256.
Native process stdout, commands, operational identifiers and private locations
are excluded. `provenance.json` records transformations and source-report hashes.

The frozen anonymous score file and the original review provenance documents
are also retained byte-for-byte in `paper/source/`. The two upstream/received
assessment files have identical case records but different description metadata.
No missing first rating or failed answer has been replaced by a better retry.

This companion release adds inspectable model-labelled outputs beyond the paper's
original source supplement. Reviewers who read them cannot subsequently claim
model-identity blinding on the same cases. No fresh representative test is claimed.

The training reference corpus and its provider outputs are not included. Public
file access does not imply a blanket data or upstream-weight licence grant.
