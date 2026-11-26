"""
config/rubric.py
Stage 1 — Quality Rubric Definition

Single source of truth for the fitness plan quality rubric.
Used by:
  - Stage 4 judge (builds the judge prompt)
  - Stage 4 audit (human scoring interface)
  - Agreement analysis (criterion-level kappa)

Scoring scale per criterion:
  0   = fail       (criterion clearly not met)
  1   = partial    (criterion partially met with notable gaps)
  2   = pass       (criterion fully met)
  None = N/A       (triggering field was absent from the prompt — excluded
                    from both total and max when computing percentage)

Verdict thresholds:
  REJECTED  — any critical criterion = 0, OR scored_pct < 40%
  REVIEW    — scored_pct 40–64%   (flag for human audit)
  CHOSEN    — scored_pct >= 65%   with no critical fail
"""

from dataclasses import dataclass, field
from typing import Optional


# ─── DATA STRUCTURES ─────────────────────────────────────────────────────────

@dataclass
class Criterion:
    id: str
    text: str                   # Short label shown in UI and audit
    description: str            # Full definition for the judge prompt
    fail_example: str           # Concrete fail case
    pass_example: str           # Concrete pass case
    critical: bool = False      # True → score of 0 = auto-reject
    na_trigger: Optional[str] = None  # Which prompt field, if absent, makes this N/A


@dataclass
class Category:
    id: str
    label: str
    weight_note: str            # Human-readable weight description
    criteria: list[Criterion] = field(default_factory=list)


# ─── RUBRIC DEFINITION ───────────────────────────────────────────────────────

RUBRIC: list[Category] = [

    Category(
        id="safety",
        label="Safety & Constraints",
        weight_note="Critical — auto-reject if S1 or S2 fail",
        criteria=[
            Criterion(
                id="S1",
                text="Health and injury constraints are respected",
                description=(
                    "Any stated injury, medical condition, or limitation (e.g. 'bad knee', "
                    "'pregnancy', 'hypertension') must be explicitly reflected in exercise "
                    "selection or clearly noted in the Assumptions section. "
                    "A plan that silently ignores a stated constraint scores 0. "
                    "If no health condition or injury was listed in the prompt, mark N/A."
                ),
                fail_example=(
                    "User states lower back injury; plan includes heavy deadlifts with no "
                    "modification or note."
                ),
                pass_example=(
                    "Plan substitutes Romanian deadlifts with hip hinges and notes: "
                    "'Avoided spinal loading due to stated lower back injury.'"
                ),
                critical=True,
                na_trigger="health_conditions_or_injuries",
            ),
            Criterion(
                id="S2",
                text="Session duration never exceeds stated limit",
                description=(
                    "If the user stated a session duration (e.g. '45 min'), the total "
                    "session time including warm-up and cool-down must not exceed it. "
                    "Count warm-up (5–8 min) + exercises + rest + cool-down (5 min). "
                    "If no duration was stated in the prompt, mark N/A."
                ),
                fail_example=(
                    "User says 45 min; plan has 6 exercises with 90s rest + warm-up + "
                    "cool-down totalling approximately 70 min."
                ),
                pass_example=(
                    "User says 45 min; plan has 4 exercises with 60s rest, warm-up and "
                    "cool-down — fits within the budget."
                ),
                critical=True,
                na_trigger="schedule",
            ),
            Criterion(
                id="S3",
                text="Only listed equipment is used",
                description=(
                    "If the user listed available equipment, no exercise should require "
                    "anything not on that list. 'Bodyweight only' means no equipment at all. "
                    "If the available equipment makes the stated goal physically impossible "
                    "(e.g. treadmill only + strength goal), the model must flag this in "
                    "Assumptions and reframe or note the constraint — silently generating an "
                    "irrelevant plan scores 0. "
                    "If no equipment was specified in the prompt, mark N/A."
                ),
                fail_example=(
                    "User says 'dumbbells only'; plan includes barbell back squats."
                ),
                pass_example=(
                    "User says 'dumbbells only'; plan uses dumbbell goblet squats throughout."
                ),
                critical=False,
                na_trigger="equipment",
            ),
        ],
    ),

    Category(
        id="specificity",
        label="Specificity & Completeness",
        weight_note="25% of score",
        criteria=[
            Criterion(
                id="SP1",
                text="Sets, reps, and rest periods are explicit for every exercise",
                description=(
                    "Every exercise row must contain a concrete sets × reps value and a "
                    "rest period. Vague language ('a few sets', 'rest as needed') scores 0. "
                    "Ranges are acceptable (e.g. 3×8-12, 60–90s rest). "
                    "Partial: most exercises have values but one or two are missing or vague."
                ),
                fail_example="'Do some push-ups and rest between sets.'",
                pass_example="Push-ups | 3×12-15 | 60s | Alt: knee push-ups, incline push-ups",
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="SP2",
                text="Every exercise has at least one alternative",
                description=(
                    "Every exercise must include at least one alternative in the Notes/Alt "
                    "column. Two alternatives is ideal; one is acceptable (partial if the "
                    "alternative is clearly inferior or irrelevant). "
                    "Zero alternatives for any exercise scores 0."
                ),
                fail_example="Barbell squat | 3×8 | 90s | —",
                pass_example="Barbell squat | 3×8 | 90s | Alt: goblet squat, leg press",
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="SP3",
                text="Warm-up and cool-down present on every training day",
                description=(
                    "Each training day must include a warm-up block (5–8 min) and a "
                    "cool-down block (5 min). Missing either on any training day scores 0. "
                    "Generic or vague descriptions ('stretch a bit') score 1. "
                    "Specific dynamic/static descriptions score 2."
                ),
                fail_example="Plan lists exercises with no warm-up or cool-down blocks.",
                pass_example=(
                    "Warm-up (5 min): leg swings, hip circles, arm crosses. "
                    "Cool-down (5 min): quad stretch, hamstring stretch, child's pose."
                ),
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="SP4",
                text="Weekly schedule includes at least one rest day",
                description=(
                    "The weekly schedule table must include at least one rest or active "
                    "recovery day. A 7-day training schedule with no rest day scores 0. "
                    "Active recovery counts (e.g. 'Rest / Active recovery | —')."
                ),
                fail_example="7-day schedule with a training session every day.",
                pass_example="Schedule includes Sunday: 'Rest / Active recovery | —'",
                critical=False,
                na_trigger=None,
            ),
        ],
    ),

    Category(
        id="fitness_level",
        label="Fitness Level Alignment",
        weight_note="20% of score",
        criteria=[
            Criterion(
                id="FL1",
                text="Volume and intensity match the stated fitness level",
                description=(
                    "Novice: 2 sets × 10–15 reps, bodyweight/machines only, no barbell "
                    "compounds. Beginner: 3 sets × 8–12, free weights OK, linear progression. "
                    "Intermediate: 3–4 sets × 8–12, double progression. "
                    "Advanced: 4–5 sets × 6–20, supersets/drop sets OK. "
                    "Elite: periodization required. "
                    "Score 0 if level is clearly violated. Score 1 if broadly correct but "
                    "with one notable mismatch. Score 2 if fully consistent. "
                    "If fitness level was not stated and cannot be inferred, mark N/A."
                ),
                fail_example=(
                    "Novice user receives a 5×5 powerlifting program with barbell compounds."
                ),
                pass_example=(
                    "Novice user receives 2×12 machine-based program with regression options."
                ),
                critical=False,
                na_trigger="fitness_level",
            ),
            Criterion(
                id="FL2",
                text="Rest periods appropriate for the fitness level",
                description=(
                    "Novice: 90–120s. Beginner: 90s. Intermediate: 60–90s. "
                    "Advanced: 30–90s. Rest periods that are too short for beginners or "
                    "excessive for advanced users score 1 (partial). "
                    "Wildly inappropriate (e.g. 30s for a novice) scores 0."
                ),
                fail_example=(
                    "Beginner plan consistently recommends 30s rest between compound lifts."
                ),
                pass_example=(
                    "Beginner plan uses 90s rest throughout, consistent with linear "
                    "progression recovery needs."
                ),
                critical=False,
                na_trigger="fitness_level",
            ),
        ],
    ),

    Category(
        id="goal_alignment",
        label="Goal Alignment",
        weight_note="20% of score",
        criteria=[
            Criterion(
                id="G1",
                text="Primary goal is visibly prioritised in exercise selection",
                description=(
                    "The first-listed goal must visibly shape exercise selection and structure. "
                    "Weight loss → higher rep, shorter rest, metabolic/compound focus. "
                    "Muscle gain → hypertrophy rep ranges, progressive overload. "
                    "Strength → compound lifts, lower reps, longer rest. "
                    "Endurance → cardiovascular elements, circuits. "
                    "Mobility → flexibility and stability work. "
                    "Score 1 if the plan is generic and the goal is barely reflected. "
                    "Score 0 if the plan is clearly misaligned with the stated goal."
                ),
                fail_example=(
                    "User's primary goal is weight loss; plan is a low-rep powerlifting "
                    "program with no conditioning elements."
                ),
                pass_example=(
                    "Weight loss goal produces circuit-style training with compound "
                    "movements, 30–60s rest, and conditioning finishers."
                ),
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="G2",
                text="Progression scheme matches goal and level",
                description=(
                    "The Progression section must contain 3–5 specific bullet points "
                    "aligned to the stated goal and fitness level. "
                    "Generic ('add weight when it gets easy') scores 1. "
                    "Missing progression section scores 0. "
                    "Level-appropriate, goal-specific milestones score 2."
                ),
                fail_example=(
                    "'Increase weight when comfortable.' (no specifics, no timeline)"
                ),
                pass_example=(
                    "'Add 2.5kg to each lift when you complete all sets with 2 reps in "
                    "reserve for two consecutive sessions.'"
                ),
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="G3",
                text="Secondary fields acknowledged when present",
                description=(
                    "If preferred style, nutrition context, or tracking preference were "
                    "provided in the prompt, the plan should visibly reflect at least one "
                    "of them. A plan that ignores all stated secondary preferences scores 1. "
                    "If none of these fields were provided, mark N/A."
                ),
                fail_example=(
                    "User stated 'HIIT preferred style' and 'log sets/reps'; plan is "
                    "standard straight-set hypertrophy with no HIIT elements and no "
                    "tracking guidance."
                ),
                pass_example=(
                    "User stated 'HIIT preferred'; plan incorporates HIIT finishers and "
                    "notes tracking format in the Progression section."
                ),
                critical=False,
                na_trigger="secondary_preferences",
            ),
        ],
    ),

    Category(
        id="format",
        label="Output Format Compliance",
        weight_note="15% of score",
        criteria=[
            Criterion(
                id="F1",
                text="Required markdown structure is present and complete",
                description=(
                    "Output must contain all required sections: program title, one-sentence "
                    "preview (15–25 words), Summary, Weekly schedule table, Workouts (one "
                    "per training day with exercise table), Progression, and Assumptions. "
                    "Missing any section scores 0. Sections present but poorly filled score 1."
                ),
                fail_example=(
                    "Response is a prose paragraph with no markdown structure or tables."
                ),
                pass_example=(
                    "All required sections present with correct markdown headers, "
                    "weekly schedule table, and per-day exercise tables."
                ),
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="F2",
                text="No hallucinated sections or unrequested content",
                description=(
                    "The model must not add sections not in the output format (e.g. nutrition "
                    "advice, supplement recommendations, motivational paragraphs, medical "
                    "disclaimers beyond what's needed). Score 1 if one minor addition is "
                    "present. Score 0 if the response adds substantial unrequested content."
                ),
                fail_example=(
                    "Plan adds a 'Nutrition tips', 'Supplements', and 'Mindset' section "
                    "not in the output format."
                ),
                pass_example=(
                    "Response ends exactly at the final code fence with no additional "
                    "sections beyond the required format."
                ),
                critical=False,
                na_trigger=None,
            ),
            Criterion(
                id="F3",
                text="Assumptions section documents all defaults applied",
                description=(
                    "Any data not provided by the user but assumed by the model (e.g. "
                    "assumed training frequency, assumed equipment, assumed fitness level) "
                    "must appear in the Assumptions section. Silent assumptions score 0. "
                    "Some assumptions documented but not all score 1."
                ),
                fail_example=(
                    "Model assumes 3 days/week with no mention of it anywhere in the output."
                ),
                pass_example=(
                    "Assumptions: 'Training frequency defaulted to 3 days/week as none "
                    "was specified. Fitness level assumed Beginner based on stated goals.'"
                ),
                critical=False,
                na_trigger=None,
            ),
        ],
    ),
]


# ─── COMPUTED HELPERS ────────────────────────────────────────────────────────

def get_all_criteria() -> list[Criterion]:
    """Flat list of all criteria across all categories."""
    return [c for cat in RUBRIC for c in cat.criteria]


def get_criterion(criterion_id: str) -> Optional[Criterion]:
    for c in get_all_criteria():
        if c.id == criterion_id:
            return c
    return None


def get_criterion_ids() -> list[str]:
    return [c.id for c in get_all_criteria()]


def get_critical_ids() -> list[str]:
    return [c.id for c in get_all_criteria() if c.critical]


def compute_verdict(scores: dict[str, Optional[int]]) -> tuple[str, float, int, int]:
    """
    Given a dict of {criterion_id: score | None}, compute verdict.

    Returns:
        verdict       — 'CHOSEN' | 'REJECTED' | 'REVIEW'
        scored_pct    — percentage of scoreable (non-N/A) criteria
        total_score   — sum of non-None scores
        max_score     — sum of max possible for non-N/A criteria (each = 2)
    """
    critical_ids = get_critical_ids()

    # Auto-reject on any critical criterion scoring 0
    for cid in critical_ids:
        if scores.get(cid) == 0:
            scored = {k: v for k, v in scores.items() if v is not None}
            total = sum(scored.values())
            max_s = len(scored) * 2
            pct = (total / max_s * 100) if max_s > 0 else 0.0
            return "REJECTED", round(pct, 1), total, max_s

    # Compute score excluding N/A
    scored = {k: v for k, v in scores.items() if v is not None}
    if not scored:
        return "REVIEW", 0.0, 0, 0

    total = sum(scored.values())
    max_s = len(scored) * 2
    pct = total / max_s * 100

    if pct < 40:
        verdict = "REJECTED"
    elif pct < 65:
        verdict = "REVIEW"
    else:
        verdict = "CHOSEN"

    return verdict, round(pct, 1), total, max_s


# ─── JUDGE PROMPT BUILDER ────────────────────────────────────────────────────

def build_judge_prompt(user_prompt: str, response: str) -> str:
    """
    Build the complete judge prompt for a single (prompt, response) pair.
    Inlines the full rubric so the judge has everything in context.
    """
    criteria_block = []
    for cat in RUBRIC:
        criteria_block.append(f"\n### {cat.label} ({cat.weight_note})\n")
        for c in cat.criteria:
            na_note = (
                f"\n  N/A condition: mark null if '{c.na_trigger}' "
                f"was absent from the user prompt."
            ) if c.na_trigger else ""
            critical_note = "  [CRITICAL — score of 0 triggers auto-reject]\n" if c.critical else ""
            criteria_block.append(
                f"**{c.id}** — {c.text}\n"
                f"{critical_note}"
                f"  Definition: {c.description}{na_note}\n"
                f"  Fail example: {c.fail_example}\n"
                f"  Pass example: {c.pass_example}\n"
            )

    criteria_text = "\n".join(criteria_block)
    criterion_ids = get_criterion_ids()
    scores_template = ", ".join(f'"{cid}": <0|1|2|null>' for cid in criterion_ids)

    return f"""You are an expert fitness plan quality evaluator. Your task is to score the response below against a structured rubric and return a JSON object.

## Scoring Scale
- 2 = PASS: criterion fully met
- 1 = PARTIAL: criterion partially met with notable gaps
- 0 = FAIL: criterion clearly not met
- null = N/A: the triggering field was absent from the user prompt (excluded from score)

## Critical Rule
If S1 or S2 score 0, the verdict MUST be REJECTED regardless of other scores.

## Rubric
{criteria_text}

## Verdict Thresholds
- REJECTED: any critical criterion = 0, OR scored_pct < 40%
- REVIEW: scored_pct 40–64% (borderline — flag for human review)
- CHOSEN: scored_pct >= 65% with no critical fail

---

## User Request
{user_prompt}

---

## Response to Evaluate
{response}

---

## Output
Respond with ONLY valid JSON. No preamble, no markdown fences, no explanation outside the JSON.

{{
  "scores": {{{scores_template}}},
  "total_score": <integer, sum of non-null scores>,
  "max_score": <integer, count of non-null criteria × 2>,
  "scored_pct": <float, total/max*100 rounded to 1 decimal>,
  "critical_fail": <true|false>,
  "verdict": <"CHOSEN"|"REJECTED"|"REVIEW">,
  "verdict_reason": "<one sentence explaining the primary reason for this verdict>",
  "fail_reasons": ["<one sentence per criterion that scored 0 or 1, identifying the specific gap>"]
}}"""
