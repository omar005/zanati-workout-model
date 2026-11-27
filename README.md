# Zanati: small-model workout generation

An engineering case study by **Omar Ibrahim**: adapting a Llama-3.2-1B-Instruct
model, diagnosing failed training attempts, evaluating BF16 and Q4 artifacts,
and repairing a real prompt-format integration failure.

**The automated scores improved, but the final quality screens still failed.**
This repository makes the evidence and the useful implementation pieces inspectable.
It is a portfolio research project, not a validated exercise service or clinical system.

**[Try the workout replay](https://omar005.github.io/zanati-workout-model/).**
Compare saved model outputs, inspect the checks that flag them, and
simulate the app's response to a flagged plan.

## Results at a glance

| Artifact | Mean automated rubric score |
|---|---:|
| Original pinned BF16 | 35.99% |
| Trained Grounded5 BF16 | 64.96% |
| Original server Q4, provenance incomplete | 34.35% |
| Trained Grounded5 Q4, A40 | 60.17% |

All four arms use the same **43 synthetic profiles in 25 scenario groups**.
Seventeen additional fixed referrals are excluded from model means.
The trained BF16 comparison gained **28.97 percentage points**; the later Q4
artifact comparison gained **25.82 points**. These are workflow-specific automated
scores, not human success rates, medical assessments or measured website quality.

![Saved automated means and paired descriptive intervals](assets/results.png)

The trained Q4 file was **67.4% smaller**, but its mean was lower than trained BF16
in both observed hardware runs. The A40 Q4 screen failed **9 of 11** conditions;
the BF16 screen also failed its duration condition. No suitability for end-user
use is established. Details, intervals and retained failures are in the paper.

## Try the reproducible analysis

Python **3.11+**, standard library only. No account, GPU, model download or API key:

```sh
git clone https://github.com/omar005/zanati-workout-model.git
cd zanati-workout-model
python scripts/reproduce_results.py
python scripts/verify_benchmark.py
python -m unittest discover -s tests -v
```

The first command verifies all 172 case percentages, four means and paired
bootstrap results from the paper. The second replays the saved literal-check
implementation on the deidentified model plans and checks the result table.
Neither command runs a model. See [reproducibility](docs/reproducibility.md).

For the saved API helper's six mocked integration tests, with Node.js 18+:

```sh
node --test serving/test-chat-integration.cjs
```

## What is included

- [Paper and editable source](paper/README.md), with the review provenance records.
- [Synthetic benchmark data](data/benchmarks/): requests, 172 main outputs and
  43 separately labelled L40S follow-up outputs, including failures.
- [Literal evaluation code](research/evaluation/): dose/rest parsing, equipment,
  schedule, consistency and minimum-time checks from the research workflow.
- [Training code and recorded recipe](research/training/README.md): historical
  QLoRA continuation implementation, strict tokenization and a local-asset entry point.
- [Quantization record and GGUF inspection](research/quantization/README.md):
  measured artifact identities, conversion checks and the bounded metadata reader.
- [Serving integration](serving/): the native-chat fix, context budgeting,
  explicit incomplete-output errors and mocked tests.
- [Linux process measurement](research/measure_process_usage.py): the wait4 helper
  used for the short CPU observations.

## Engineering work demonstrated

1. Separating adapter/merge faults from poor free generation using target-loss probes.
2. Keeping checkpoint selection separate from final evaluation and preserving failed runs.
3. Comparing paired outcomes while tracking per-case regressions and imperfect judges.
4. Checking quantized artifact identity and measuring bounded CPU workloads.
5. Diagnosing an empty-response failure, adopting the native chat format and verifying
   delivery without claiming that delivery repaired workout quality.

The research and production workflows differ. [Architecture](docs/architecture.md)
and [the model card](docs/model-card.md) explain that distinction.

## Assessment and authorship

The diagnostic twelve-pair assessment was **drafted by Claude, personally checked
against all 24 requests/outputs by the author, and endorsed by him**, per his report.
It is not independent external validation. Both the retained Claude original and
the manuscript-supplied copy are preserved; two descriptive metadata fields differ,
while every case rating, evidence note and preference is identical.

OpenAI Codex assisted with code, experiments, case selection, evidence inspection,
repository preparation and writing. Claude also reviewed manuscript drafts.
See [contributions and support](docs/contributions.md).

## Scope, access and reuse

No model weights, starting adapters, provider-generated training references,
credentials, private server records or real-user logs are included. The provided
evaluation profiles are synthetic. Publishing model-labelled outputs here makes
identity blinding on these same cases unavailable to readers of this repository.

The paper is an **unreviewed technical case study**, revision 3 dated 26 November
2026. It has no assigned DOI or peer-review claim. The repository is a later,
expanded companion to its locally prepared source package.

No additional blanket open-source or data-reuse licence has been selected.
See [rights and third-party material](RIGHTS.md); public visibility should not be
read as a licence grant for upstream weights or provider outputs.

**Contact:** Omar Ibrahim — omrmhmd007@gmail.com
