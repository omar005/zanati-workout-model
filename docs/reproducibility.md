# Reproducibility

## Runs offline with no dependencies

From the repository root, run `python scripts/reproduce_results.py` and
`python scripts/verify_benchmark.py`. The scripts read repository-relative files,
make no model or network calls, and retain failures in every comparison.

The paper replay verifies 43 profiles, 25 groups, 172 fifteen-criterion score
records, S1 applicability, saved one-decimal percentages, four means, paired
differences, wins/ties/losses and 2,000 scenario-group bootstrap draws. The seed
20261122 was derived as 20261113 + 9 in the pre-BF16 protocol, not fixed on 22 November.
The explicitly post-hoc equal-group sensitivity is a different estimand.

The benchmark replay applies the retained literal detector to parsed outlines and
sessions. It validates the saved counts behind Table 5, not clinical correctness.
Missing or incomplete plans retain their original scores and acceptance status.
An absence of flags is not evidence that a plan is suitable or constraint-complete.

`python scripts/check_manifest.py` checks the curated release files against the
repository file inventory. `python -m unittest discover -s tests -v` covers
known timing failures and parser limitations. Node integration tests use a mocked
transport and do not start the website or an inference server.

## Requires unavailable or separately obtained assets

Training requires the exact base weights, epoch-ten starting adapter and private
provider-reference targets. They are identified by hashes but are not distributed.
The original GPU run, full dataset derivation and judge inference cannot be recreated
from anonymous scores alone. See the training directory for the recorded recipe
and the explicit limits of the local-asset entry point.

No new training, quantization or inference was performed to prepare this repository.
The public benchmark consists of saved observations, not a fresh test set.
Bootstrap intervals do not include repeated-generation, hardware, judge or clinical
uncertainty. The A40 follow-up was undertaken after the L40S results were observed.

The historical website repair is a dated observation. No current live-server state,
latency distribution, concurrency capacity or hosting-cost claim is verified here.
