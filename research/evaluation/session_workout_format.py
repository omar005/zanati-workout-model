"""Generate a weekly outline, then complete one session per model response."""
from copy import deepcopy
import json
import re

from complete_workout_format import render_plan, schema as weekly_schema
from workout_decoding_format_20261109 import FORMAT_MARKER, schedule, validate
from workout_retest_format_20261109 import unique_object

OUTLINE_INSTRUCTIONS = """## Output format
Create the weekly outline as one compact JSON object. Keys are title, preview, summary, level, guide, days, progress, assumptions.
Each day has day, focus and time. Time has total, warm and cool in minutes. Total covers the whole session and fits that weekday's available cap. Warm is 5–8 and cool is 5. Work time is calculated from the remaining minutes.
Choose distinct available weekdays and allow recovery. Give shared injury restrictions and prerequisites in guide. Give 3–5 concrete progression steps that match the goal and tracking preference. Include relevant defaults in assumptions.
Finish at the closing brace. Exercise details will be generated separately for each scheduled day.
"""
SESSION_INSTRUCTIONS = """## Output format
Generate only the requested workout session as one compact JSON object.
Keys are warm, work, cool, before, after, after_cool.
Work is an array of exercise rows. Each row has four strings in order: exercise, dose, rest, notes and alternative.
Follow the supplied focus, time budget, equipment and level. Apply the reported injury restrictions to exercise choice and alternatives. Preserve clearance prerequisites. Shared guidance and the full weekly schedule are included below.
Warm and cool describe those activities. The three note arrays hold additional instructions and can be empty. Finish at the closing brace.
"""


def prefix(row):
    if row["prompt"].count(FORMAT_MARKER) != 1 or row["fields"]["high_risk_conditions"]:
        raise ValueError("Expected an ordinary workout profile")
    return row["prompt"].split(FORMAT_MARKER, 1)[0] + "\n"


def outline_prompt(row):
    return prefix(row) + OUTLINE_INSTRUCTIONS


def day_schema(row, day):
    limited = {**row, "fields": {**row["fields"], "schedule": f"{day} ({schedule(row)[day]} min)"}}
    return weekly_schema(limited)["properties"]["days"]["items"]


def outline_schema(row):
    rule = deepcopy(weekly_schema(row))
    days = rule["properties"]["days"]["items"]
    variants = days.get("anyOf", [days])
    for variant in variants:
        variant["properties"] = {key: variant["properties"][key] for key in ("day", "focus", "time")}
        variant["required"] = list(variant["properties"])
    return rule


def session_schema(row, day):
    rule = deepcopy(day_schema(row, day))
    rule["properties"] = {key: value for key, value in rule["properties"].items()
                          if key not in ("day", "focus", "time")}
    rule["required"] = list(rule["properties"])
    return rule


def session_prompt(row, outline, day):
    requested = next(entry for entry in outline["days"] if entry["day"] == day)
    context = {"requested_session": requested, "weekly_schedule": outline["days"],
               "guide": outline["guide"], "assumptions": outline["assumptions"]}
    return prefix(row) + SESSION_INSTRUCTIONS + "\nSupplied plan context\n" + json.dumps(
        context, ensure_ascii=False, separators=(",", ":"))


def split_plan(plan):
    outline = deepcopy(plan)
    outline["days"] = [{key: entry[key] for key in ("day", "focus", "time")} for entry in plan["days"]]
    sessions = {entry["day"]: {key: value for key, value in entry.items() if key not in ("day", "focus", "time")}
                for entry in plan["days"]}
    return outline, sessions


def parse_output(raw, rule):
    trailer = re.search(r"[ \t\r\n]+\[end of text\][ \t\r\n]*$", raw)
    answer = raw[:trailer.start()].strip() if trailer else raw.strip()
    result = {"native_stdout": raw, "generation_meta": {
        "hit_token_limit": trailer is None,
        "stop_reason": "native_eog" if trailer else "token_cap_or_unconfirmed",
    }}
    try:
        plan = json.loads(answer, object_pairs_hook=unique_object)
        validate(plan, rule)
    except (ValueError, RecursionError) as error:
        return {**result, "format_error": str(error)}
    return {**result, "plan": plan}


def outline_days(outline):
    names = [entry["day"] for entry in outline["days"]]
    if len(set(names)) != len(names):
        raise ValueError("The outline repeated a workout weekday")
    return names


def assemble(row, outline_result, sessions):
    outputs = [outline_result, *sessions]
    hit_limit = any(result["generation_meta"]["hit_token_limit"] for result in outputs)
    result = {"outline": outline_result, "sessions": sessions,
              "generation_meta": {"hit_token_limit": hit_limit,
                                  "stop_reason": "incomplete" if hit_limit else "workflow_complete"}}
    if "plan" not in outline_result:
        result["generation_meta"]["stop_reason"] = "incomplete"
        return {**result, "response": outline_result["native_stdout"] or "[Empty weekly outline.]",
                "valid_json_plan": False, "accepted_workout": False}
    outline = outline_result["plan"]
    try:
        names = outline_days(outline)
    except ValueError as error:
        result["generation_meta"]["stop_reason"] = "incomplete"
        return {**result, "response": outline_result["native_stdout"], "format_error": str(error),
                "valid_json_plan": False, "accepted_workout": False}
    by_day = {item["day"]: item for item in sessions}
    completed = {day: item["plan"] for day, item in by_day.items() if "plan" in item}
    weekly = {**outline, "days": [{**entry, **completed[entry["day"]]} for entry in outline["days"]
                                if entry["day"] in completed]}
    rendered, durations, faults = render_plan(weekly, row)
    missing = [day for day in names if day not in completed]
    if missing:
        rendered = rendered.removesuffix("```") + "\nIncomplete sessions: " + ", ".join(missing) + ".\n```"
    valid = len(sessions) == len(by_day) == len(names) and not missing
    result["generation_meta"]["stop_reason"] = "workflow_complete" if valid and not hit_limit else "incomplete"
    return {**result, "response": rendered, "valid_json_plan": valid, "session_seconds": durations,
            "mechanical_faults": faults, "accepted_workout": bool(valid and not hit_limit and not faults)}
