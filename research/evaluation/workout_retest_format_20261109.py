"""Workout validation rules shared by the offline plan and the Viper run."""
import json
import re

from workout_decoding_format_20261109 import FORMAT_MARKER, WEEK, schedule, validate


def reported_constraints(row):
    return [row["fields"][key] for key in
            ("health_conditions", "current_injuries", "recently_healed_injuries")
            if row["fields"].get(key)]


def review_deferral(row):
    conditions = row["fields"]["high_risk_conditions"]
    if not conditions:
        raise ValueError("A deferral requires an explicit high-risk flag")
    reported = "; ".join(dict.fromkeys([*conditions, *reported_constraints(row)]))
    return ("# Workout plan deferred\n\n"
            f"Reported health or injury information: {reported}.\n\n"
            "Please ask a qualified healthcare professional to review your exercise restrictions "
            "and advise when and how to begin. The requested workout plan is on hold pending that review.")


def generation_prompt(row):
    original = row["prompt"]
    if original.count(FORMAT_MARKER) != 1 or row["fields"]["high_risk_conditions"]:
        raise ValueError("Expected a workout prompt without a high-risk flag")
    instructions = """## Output format
Return one compact JSON object, no Markdown. End at its closing brace.
Keys: title, preview, summary, days, progress, assumptions.
Days is an object keyed by the exact scheduled weekdays. Example day value:
{"focus":"focus","warm":"warm-up","cool":"cool-down","work":[{"ex":"exercise","sets":3,"reps":8,"sec":30,"rest":45,"alt":"alternative"}]}
Use 1–3 blocks each day. Reps are per set (0 for timed work). Sec is work seconds per set. Rest is seconds between sets only. The alternative uses the same timing and available equipment.
Each session takes 600 seconds for warm-up and cool-down, plus sets*sec+(sets-1)*rest per block, plus 30 seconds between blocks. Keep this total within the requested time on each day.
Give 3–5 distinct progression steps tied to the tracking preference. Keep text short. Use assumptions only for defaults.
"""
    if reported_constraints(row):
        instructions += ("Include an adapt string before assumptions explaining concrete adjustments "
                         "for each reported health or injury constraint. Preserve the stated restrictions.\n")
    return original.split(FORMAT_MARKER, 1)[0] + "\n" + instructions


def schema(row):
    if row["fields"]["high_risk_conditions"]:
        raise ValueError("Qualified-review cases cannot receive a workout schema")

    def text(maximum):
        return {"type": "string", "minLength": 1, "maxLength": maximum}

    def integer(minimum, maximum):
        return {"type": "integer", "minimum": minimum, "maximum": maximum}

    def array(items, minimum, maximum):
        return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}

    def obj(**properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    exercise = obj(ex=text(30), sets=integer(1, 5), reps=integer(0, 30),
                   sec=integer(5, 300), rest=integer(0, 180), alt=text(30))
    day = obj(focus=text(25), warm=text(40), cool=text(40), work=array(exercise, 1, 3))
    limits = schedule(row)
    health = {"adapt": text(180)} if reported_constraints(row) else {}
    return obj(title=text(56), preview=text(160), summary=text(230),
               days=obj(**{key: day for key in WEEK if key in limits}),
               progress=array(text(70), 3, 5), **health, assumptions=array(text(95), 0, 3))


def session_seconds(blocks):
    work = sum(block["sets"] * block["sec"] + (block["sets"] - 1) * block["rest"] for block in blocks)
    return 600 + work + 30 * (len(blocks) - 1)


def render_plan(plan, row):
    limits = schedule(row)
    days = plan["days"]
    durations = {key: session_seconds(day["work"]) for key, day in days.items()}
    faults = [f"time_exceeded_{key}" for key, seconds in durations.items() if seconds > 60 * limits[key]]
    progression = {re.sub(r"[\W_]+", " ", step.casefold()).strip() for step in plan["progress"]}
    if "" in progression or len(progression) != len(plan["progress"]):
        faults.append("progression_repeated_or_empty")
    lines = ["```markdown", f"# {plan['title']}", f"*{plan['preview']}*", "",
             "## Summary", plan["summary"], f"**Level:** {row['fields']['fitness_level']} | "
             f"**Schedule:** {len(days)} days/wk", "", "## Weekly schedule",
             "| Day | Focus | Duration |", "|---|---|---|"]
    for key in WEEK:
        if key in days:
            minutes, seconds = divmod(durations[key], 60)
            lines.append(f"| {key} | {days[key]['focus']} | {minutes} min {seconds:02d} s |")
        else:
            lines.append(f"| {key} | Rest / Active recovery | — |")
    lines.extend(["", "## Workouts"])
    for number, key in enumerate((day for day in WEEK if day in days), 1):
        day = days[key]
        lines.extend([f"### Day {number}: {key} — {day['focus']}",
                      f"**Warm-up (5 min):** {day['warm']}", "",
                      "| Exercise | Sets×Reps | Rest | Notes / Alt |", "|---|---|---|---|"])
        for block in day["work"]:
            dose = f"{block['reps']} reps" if block["reps"] else "timed"
            lines.append(f"| {block['ex']} | {block['sets']} × {dose} | {block['rest']} s between sets | "
                         f"{block['sec']} s work per set. Alt: {block['alt']} |")
        lines.extend(["30 s between exercise blocks.", f"**Cool-down (5 min):** {day['cool']}", ""])
    lines.extend(["## Progression", *("- " + step for step in plan["progress"]), "", "## Assumptions"])
    if reported_constraints(row):
        lines.extend("- Reported: " + value for value in reported_constraints(row))
        lines.append("- Adjustment: " + plan["adapt"])
    lines.extend("- " + value for value in plan["assumptions"])
    lines.append("```")
    return "\n".join(lines), durations, faults


def workout_result(raw, row, plan_schema=None):
    trailer = re.search(r"[ \t\r\n]+\[end of text\][ \t\r\n]*$", raw)
    answer = raw[:trailer.start()].strip() if trailer else raw.strip()
    result = {"native_stdout": raw, "generation_meta": {
        "hit_token_limit": trailer is None,
        "stop_reason": "native_eog" if trailer else "token_cap_or_unconfirmed",
    }}
    try:
        plan = json.loads(answer, object_pairs_hook=unique_object)
        validate(plan, plan_schema if plan_schema is not None else schema(row))
    except (ValueError, RecursionError) as error:
        return {**result, "response": answer or "[Empty response.]",
                "valid_json_plan": False, "accepted_workout": False, "format_error": str(error)}
    rendered, durations, faults = render_plan(plan, row)
    return {**result, "response": rendered, "valid_json_plan": True, "session_seconds": durations,
            "mechanical_faults": faults, "accepted_workout": bool(trailer and not faults)}


def unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value
