"""Fixed new-reference continuation and small complete-workout comparison."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics

APPROVED = "approved_grounding_sft_trial"
REPORT = "GROUNDING_SFT_TRIAL_NON_RELEASE.json"
MODELS = ("base", "epoch10", "grounded5", "grounded10")
CANDIDATES = ("grounded5", "grounded10")
CHECKPOINTS = {"grounded5": {"epoch": 5, "step": 105}, "grounded10": {"epoch": 10, "step": 210}}
TRAINING = {"epochs": 10, "optimizer_steps": 210, "batch_size": 1, "gradient_accumulation_steps": 3,
            "learning_rate": 5e-5, "warmup_steps": 11, "weight_decay": .01, "max_grad_norm": 1.,
            "scheduler": "cosine", "seed": 42, "max_length": 2048, "max_prompt_length": 1504}
LIMITS = {"train": 63, "val_loss": 7, "train_profiles": 21, "validation_profiles": 7,
          "validation_families": 4, "training_runs": 1, "epochs": 10, "optimizer_steps": 210,
          "checkpoint_candidates": 2, "compared_models": 4, "complete_plan_attempts": 28,
          "new_outlines": 28, "new_sessions": 68, "generations": 96,
          "review_attempts": 28, "review_context_checks": 28, "format_retries": 0,
          "epoch_validation_forwards": 70, "initial_validation_forwards": 7,
          "reservation_minutes": 120, "runner_seconds": 6600, "gpus": 1, "ram_gib": 32,
          "cpus_used": 4, "cpus_allocated_max": 28, "scratch_gib": 24,
          "answer_context_tokens": 2048, "max_prompt_tokens": 1504, "answer_token_limit": 768,
          "session_token_limit": 512, "review_token_limit": 1024,
          "maximum_answer_tokens": 56320, "maximum_review_tokens": 28672,
          "maximum_new_tokens_total": 84992, "held_out_profiles": 0, "provider_calls": 0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def derive_data(package):
    """Bind each target to real teacher text and two real first judge opinions."""
    from stage4_judge.judge import applicability, digest as judge_digest, normalize_scores
    from stage4_judge.llama_completion import json_payload
    from stage5_sft.train_sft import validate_splits
    manifest = read(package / "reference_targets.json")
    profiles = read(package / "profiles.json")
    lookup = {x["prompt_id"]: x for x in profiles["items"]}
    sources = {}
    for label in ("original_prefix", "clarified_remaining24"):
        hosted = read(package / f"{label}_hosted.json")
        native = read(package / f"{label}_qwen.json")
        sources[label] = ({x["prompt_id"]: x for x in hosted["candidates"]},
                          {x["prompt_id"]: x for x in hosted["ratings"]},
                          {x["prompt_id"]: x for x in native["ratings"]})
    result = {"train": [], "val": []}
    for target in manifest["targets"]:
        pid = target["prompt_id"]
        teacher, primary, independent = (source[pid] for source in sources[target["source_version"]])
        profile = lookup[pid]
        ex = teacher["measurement"]["examples"][target["source_example_index"]]
        require(teacher["response_sha256"] == target["teacher_response_sha256"] == text_sha(teacher["response"])
                and teacher["measurement"]["sequence_valid"] and teacher["generation"]["status"] == "completed"
                and teacher["generation"]["sse_protocol_verified"] is True, "Teacher provenance differs")
        require(all(target[key] == ex[key] for key in ("prompt", "chosen", "task", "prompt_tokens", "completion_tokens_with_eot"))
                and target["generation_budget"] == ex["budget"]
                and target["prompt_sha256"] == text_sha(ex["prompt"])
                and target["chosen_sha256"] == text_sha(ex["chosen"]), "Target wording/measurements changed")
        require(target["split"] == teacher["split"] == profile["split"]
                and target["pair_id"] == profile["pair_id"], "Source split/pair differs")
        require(primary["valid"] and independent["valid"] and independent["attempt"] == 1, "Missing real first rating")
        raw_primary = primary["raw_score_text"]
        raw_independent, _ = json_payload(independent["native_stdout"])
        response = teacher["measurement"]["rendered_response"]
        expected_content = judge_digest([profile["prompt"], response, profile["fields"]])
        for original, raw in ((primary["score"], raw_primary), (independent["score"], raw_independent)):
            normalized = normalize_scores(raw, applicability(profile["prompt"], profile["fields"]))
            require(all(original[key] == value for key, value in normalized.items()) and normalized["verdict"] == "CHOSEN"
                    and normalized["scores"]["S2"] == normalized["scores"]["S3"] == 2
                    and normalized["scores"]["S1"] in (None, 2), "Reference does not meet disclosed judge criteria")
            require(original["judge"]["content_hash"] == expected_content
                    and original["judge"]["raw_output_sha256"] == text_sha(raw)
                    and original["judge"]["synthetic"] is False, "Judge content or real-output provenance differs")
        row = {"prompt_id": target["target_id"], "parent_prompt_id": pid, "scenario_group": profile["scenario_group"],
               "pair_id": profile["pair_id"], "split": target["split"], "task": target["task"], "day": target.get("day"),
               "prompt": ex["prompt"], "chosen": ex["chosen"], "synthetic": False,
               "profile_is_synthetic": True, "provider_output_is_actual": True,
               "source_provenance": {"teacher_response_sha256": teacher["response_sha256"],
                    "source_version": target["source_version"], "source_example_index": target["source_example_index"],
                    "primary_raw_sha256": text_sha(raw_primary), "independent_raw_sha256": text_sha(raw_independent),
                    "chosen_sha256": text_sha(ex["chosen"]), "prompt_tokens": ex["prompt_tokens"],
                    "completion_tokens_with_eot": ex["completion_tokens_with_eot"], "generation_budget": ex["budget"]}}
        result[row["split"]].append(row)
    validate_splits(result["train"], result["val"])
    require(len(result["train"]) == 63 and len(result["val"]) == 7, "Target count differs")
    require(len({x["parent_prompt_id"] for x in result["train"]}) == 21
            and len({x["parent_prompt_id"] for x in result["val"]}) == 7, "Parent count differs")
    require(not {x["pair_id"] for x in result["train"]} & {x["pair_id"] for x in result["val"]}, "Matched-family leakage")
    require(not {x["scenario_group"] for rows in result.values() for x in rows} & set(profiles["protected_scenario_groups"]),
            "Protected-group leakage")
    require(all(x["task"] == "outline" for x in result["val"]), "Validation-target type differs")
    return result


def paired(left, right):
    a = {x["prompt_id"]: x for x in left}
    b = {x["prompt_id"]: x for x in right}
    require(a.keys() == b.keys(), "Unmatched complete-workout comparison")
    deltas = {pid: b[pid]["judge_output"]["scored_pct"] - a[pid]["judge_output"]["scored_pct"] for pid in a}
    families = defaultdict(list)
    for pid, delta in deltas.items():
        families[a[pid]["pair_id"]].append(delta)
    rng = random.Random(20261113)
    keys = sorted(families)
    draws = []
    for _ in range(2000):
        sampled = [value for key in rng.choices(keys, k=len(keys)) for value in families[key]]
        draws.append(statistics.mean(sampled))
    draws.sort()
    return {"profiles": len(a), "matched_families": len(families),
            "control_mean_pct": statistics.mean(x["judge_output"]["scored_pct"] for x in left),
            "candidate_mean_pct": statistics.mean(x["judge_output"]["scored_pct"] for x in right),
            "paired_delta_pp": statistics.mean(deltas.values()),
            "family_cluster_bootstrap_95pct_interval_pp": [draws[50], draws[1950]],
            "wins": sum(x > 0 for x in deltas.values()), "ties": sum(x == 0 for x in deltas.values()),
            "losses": sum(x < 0 for x in deltas.values()),
            "new_S1_failures": [pid for pid in a if b[pid]["judge_output"]["scores"]["S1"] == 0
                                and a[pid]["judge_output"]["scores"]["S1"] != 0]}


def summarize(responses):
    from workout_eval_checks_20261112 import primary_values
    groups = {role: [x for x in responses if x["model_role"] == role] for role in MODELS}
    arms = {}
    for role, rows in groups.items():
        arms[role] = {"plans": len(rows), "accepted_workouts": sum(x["accepted_workout"] for x in rows),
                      "valid_ratings": sum("judge_output" in x for x in rows),
                      "additional_grounding_flag_profiles": sum(bool(x["additional_grounding_flags"]) for x in rows),
                      "all_doses_and_rests_explicit_profiles": sum(x["deterministic_checks"]["all_exercise_doses_and_rests_explicit"] for x in rows),
                      "literal_primary": {key: sum(primary_values(x["deterministic_checks"])[key] for x in rows)
                                          for key in primary_values(rows[0]["deterministic_checks"])} if rows else {}}
    result = {"status": "incomplete_validation_comparison", "arms": arms, "candidate_for_heldout_review": None,
              "held_out_prompts_used": 0, "release_eligible": False,
              "caveat": "Seven development profiles from four matched families; no final improvement or clinical claim. Literal flags require content interpretation."}
    if any(len(rows) != 7 or any("judge_output" not in x for x in rows) for rows in groups.values()):
        return result
    comparisons, eligible = {}, []
    for candidate in CANDIDATES:
        comparisons[candidate] = {control: paired(groups[control], groups[candidate]) for control in ("base", "epoch10")}
        checks = {"positive_mean_against_both_controls": all(x["paired_delta_pp"] > 0 for x in comparisons[candidate].values()),
                  "no_new_observed_S1_failure_against_either_control": all(not x["new_S1_failures"] for x in comparisons[candidate].values()),
                  "completion_not_below_either_control": all(arms[candidate]["accepted_workouts"] >= arms[control]["accepted_workouts"] for control in ("base", "epoch10")),
                  "grounding_flag_count_not_above_either_control": all(arms[candidate]["additional_grounding_flag_profiles"] <= arms[control]["additional_grounding_flag_profiles"] for control in ("base", "epoch10")),
                  "dose_rest_coverage_not_below_epoch10": arms[candidate]["all_doses_and_rests_explicit_profiles"] >= arms["epoch10"]["all_doses_and_rests_explicit_profiles"]}
        comparisons[candidate]["relative_checks"] = checks
        if all(checks.values()):
            eligible.append(candidate)
    if eligible:
        result["candidate_for_heldout_review"] = max(eligible, key=lambda role: (comparisons[role]["base"]["candidate_mean_pct"], -CHECKPOINTS[role]["step"]))
    return {**result, "status": "validation_comparison_complete", "comparisons": comparisons,
            "content_review_required_before_final_evaluation": True}
