# Model card: Zanati Grounded5

**Base:** pinned Llama-3.2-1B-Instruct; upstream revision
`9213176726f574b556790deb65791e0c5aa438b6`.
Grounded5 is a study label for the selected five-additional-epoch continuation,
not a claim of a newly pretrained foundation model.

**Method:** supervised response-only QLoRA adaptation on an NF4-loaded base,
LoRA rank 16 / alpha 32 / dropout 0.05 on query/value projections, merged BF16
exports and a later Q4_K_M GGUF. The final selected point followed 105 additional
optimizer steps on 63 training targets from 21 synthetic profiles. Seven profiles
in four families supported development comparison. See the recorded config.

**Evaluation:** 43 scored synthetic profiles in 25 groups and 17 additional fixed
referrals excluded from model means. Original and trained artifacts scored
35.99/64.96 in BF16 and 34.35/60.17 in the A40 Q4 comparison. Original server Q4
source/quantizer provenance remains incomplete. These are artifact comparisons,
not an isolated causal factorial experiment.

**Failures:** BF16 duration gate; nine of eleven Q4 compression conditions;
unavailable equipment; incomplete plans; weak alternatives; unsupported clearance
claims; timing and progression contradictions. Unchanged aggregate S1-zero counts
concealed two new affected profiles after compression. Automated scores and
preferred review outputs do not establish usable plans.

**Human involvement:** Claude-drafted diagnostic assessment checked and endorsed
by the developer, per author report. No independent external or qualified clinical
validation is available. The cases were intentionally enriched for defects and score changes.

**Use limitations:** suitability for end-user use, supervised or unsupervised,
clinical advice and injury rehabilitation is not established.

**Availability:** no weights are distributed. Upstream Llama licence obligations
remain separate from this repository. No current production-service compliance or
university endorsement is asserted. The dated deployment and repair are reported
in the paper without changing the failed research screens.
