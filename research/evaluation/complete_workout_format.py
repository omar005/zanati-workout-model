"""JSON representation for complete, time-bounded workout plans."""
import json
import re

from workout_decoding_format_20261109 import FORMAT_MARKER, WEEK, schedule, validate
from workout_retest_format_20261109 import reported_constraints, unique_object

INSTRUCTIONS = """## Output format
Return one compact JSON object and finish at its closing brace.
Keys: title, preview, summary, level, guide, days, progress, assumptions.
Guide holds shared instructions. Include injury restrictions and prerequisites here and apply them in the exercises and alternatives.
Days is an array of training sessions on distinct available weekdays. Omit rest days.
Each day has day, focus, time, warm, work, cool, before, after and after_cool. The last three are arrays of notes and can be empty.
Time is an object with total, warm and cool. Total is the entire session in minutes including rests/setup/transitions and must fit the given cap. Warm is 5–8 and cool is 5. The work budget is calculated as total minus warm minus cool. Shorter sessions are allowed. End work at its budget and reserve the cool-down.
Each work row is an array of four strings in this order: exercise name, sets/reps or timed dose, rest, notes and alternative. Preserve exercise restrictions, timing rules and relevant alternatives. Use the stated equipment and level.
Use note arrays for additional restrictions or instructions. Put routine preparation and recovery descriptions in warm and cool.
Give 3–5 distinct progression steps with specific actions and milestones that match the goal and tracking preference. Use the assumptions only for defaults.
"""


def generation_prompt(row):
    original = row["prompt"]
    if original.count(FORMAT_MARKER) != 1 or row["fields"]["high_risk_conditions"]:
        raise ValueError("Expected a workout prompt without a high-risk flag")
    return original.split(FORMAT_MARKER, 1)[0] + "\n" + INSTRUCTIONS


def schema(row):
    if row["fields"]["high_risk_conditions"]:
        raise ValueError("Qualified-review cases bypass workout generation")
    limits = schedule(row)

    def text(maximum):
        return {"type": "string", "minLength": 1, "maxLength": maximum}

    def array(items, minimum, maximum):
        return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}

    def obj(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties),
                "additionalProperties": False}

    def integer(minimum, maximum):
        return {"type": "integer", "minimum": minimum, "maximum": maximum}

    def day_rule(names, cap):
        warm_max = min(8, cap - 6)
        timing = obj({"total": integer(warm_max + 6, cap),
                      "warm": integer(5, warm_max), "cool": {"enum": [5]}})
        return obj({
            "day": {"enum": names}, "focus": text(64), "time": timing,
            "warm": text(280), "work": array(array(text(160), 4, 4), 1, 6), "cool": text(240),
            "before": array(text(160), 0, 1), "after": array(text(230), 0, 1),
            "after_cool": array(text(450), 0, 1),
        })

    if len(set(limits.values())) == 1:
        day = day_rule(list(limits), next(iter(limits.values())))
    else:
        day = {"anyOf": [day_rule([name], cap) for name, cap in limits.items()]}
    return obj({
        "title": text(64), "preview": text(200), "summary": text(440), "level": text(70),
        "guide": array(text(550), 0, 3), "days": array(day, 1, len(limits)),
        "progress": array(text(230), 3, 5), "assumptions": array(text(280), 0, 6),
    })


def time_budget(value):
    """Read current totals and the saved three-component representation."""
    if isinstance(value, list):
        warm, work, cool = value
        return sum(value), warm, work, cool
    total, warm, cool = value["total"], value["warm"], value["cool"]
    return total, warm, total - warm - cool, cool


def render_plan(plan, row):
    limits = schedule(row)
    days = {day["day"]: day for day in plan["days"]}
    if len(days) != len(plan["days"]):
        raise ValueError("A workout day was repeated")
    durations = {key: 60 * time_budget(day["time"])[0] for key, day in days.items()}
    faults = [f"time_exceeded_{key}" for key, seconds in durations.items() if seconds > 60 * limits[key]]
    progress = {re.sub(r"[\W_]+", " ", step.casefold()).strip() for step in plan["progress"]}
    if "" in progress or len(progress) != len(plan["progress"]):
        faults.append("progression_repeated_or_empty")
    lines = ["```markdown", f"# {plan['title']}", f"*{plan['preview']}*", "", "## Summary", plan["summary"],
             f"**Level:** {plan['level']} | **Schedule:** {len(days)} days/wk", "",
             "## Weekly schedule", "| Day | Focus | Duration |", "|---|---|---|"]
    for key in WEEK:
        if key in days:
            lines.append(f"| {key} | {days[key]['focus']} | ≤{durations[key] // 60} min |")
        else:
            lines.append(f"| {key} | Rest / Active recovery | — |")
    lines.extend(["", "## Workouts"])
    if reported_constraints(row):
        lines.append("Reported constraints: " + ", ".join(reported_constraints(row)) + ".")
    lines.extend(plan["guide"])
    for number, day in enumerate(plan["days"], 1):
        _, warm, work, cool = time_budget(day["time"])
        lines.extend(["", f"### Day {number}: {day['day']} — {day['focus']}",
                      f"**Warm-up ({warm} min):** {day['warm']}",
                      f"**Work budget ({work} min):** Includes rests, setup and transitions. "
                      "Finish work within this budget and leave time for the cool-down.",
                      *day["before"], "",
                      "| Exercise | Sets×Reps | Rest | Notes / Alt |", "|---|---|---|---|"])
        lines.extend("| " + " | ".join(block) + " |" for block in day["work"])
        lines.extend([*day["after"], f"**Cool-down ({cool} min):** {day['cool']}", *day["after_cool"]])
    lines.extend(["", "## Progression", *("- " + step for step in plan["progress"]), "",
                  "## Assumptions", *("- " + item for item in plan["assumptions"]), "```"])
    return "\n".join(lines), durations, faults


def workout_result(raw, row):
    trailer = re.search(r"[ \t\r\n]+\[end of text\][ \t\r\n]*$", raw)
    answer = raw[:trailer.start()].strip() if trailer else raw.strip()
    result = {"native_stdout": raw, "generation_meta": {
        "hit_token_limit": trailer is None,
        "stop_reason": "native_eog" if trailer else "token_cap_or_unconfirmed",
    }}
    try:
        plan = json.loads(answer, object_pairs_hook=unique_object)
        validate(plan, row["schema"])
        rendered, durations, faults = render_plan(plan, row)
    except (ValueError, RecursionError) as error:
        return {**result, "response": answer or "[Empty response.]", "valid_json_plan": False,
                "accepted_workout": False, "format_error": str(error)}
    return {**result, "response": rendered, "valid_json_plan": True, "session_seconds": durations,
            "mechanical_faults": faults, "accepted_workout": bool(trailer and not faults)}
