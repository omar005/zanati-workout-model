"""Compact workout format for the frozen validation comparison."""
import json
import re

WEEK = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
FORMAT_MARKER = "\n## Output format"
INSTRUCTIONS = """## Output format
Return one compact JSON object and finish at its closing brace. No Markdown or QA text.
Keys in order: title, preview, summary, level, days, progress, assumptions.
Use short text. Preview is 15–25 words. Progress is 3–5 short strings tied to the tracking preference. Assumptions is 0–3 short strings.
Each scheduled day is one object in days: {"day":"Monday","focus":"short focus","warm":"brief warm-up","cool":"brief cool-down","work":[{"ex":"exercise","dose":"sets x reps or timed work","rest":30,"min":8,"alt":"available alternative"}]}.
Use 1–3 exercise blocks per day. Rest is seconds between sets. Min is total block minutes including all rest and transitions. Warm-up and cool-down are 5 minutes each. The sum must fit that day's limit.
Use each requested day exactly once. Leave other days for rest. Use available equipment for exercises and alternatives. Match level and goals. If health or injury details make a workout inappropriate, use days:[] and progress:[] and give the specific reason in summary and assumptions.
"""


def schedule(row):
    result = {}
    for entry in row["fields"]["schedule"].split(", "):
        match = re.fullmatch(r"([A-Za-z]+) \(([1-9][0-9]*) min\)", entry)
        if match is None or match[1] not in WEEK or match[1] in result:
            raise ValueError("Unexpected validation schedule")
        result[match[1]] = int(match[2])
    if not result or len(result) >= len(WEEK) or min(result.values()) <= 10:
        raise ValueError("Validation schedule needs rest days and time for exercise")
    return result


def generation_prompt(row):
    original = row["prompt"]
    if original.count(FORMAT_MARKER) != 1 or "\n## QA\n" not in original:
        raise ValueError("Unexpected original prompt layout")
    return original.split(FORMAT_MARKER, 1)[0] + "\n" + INSTRUCTIONS


def schema(row):
    limits = schedule(row)

    def text(maximum):
        return {"type": "string", "minLength": 1, "maxLength": maximum}

    def array(items, minimum, maximum):
        return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}

    def obj(**properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    exercise = obj(ex=text(30), dose=text(24), rest={"type": "integer", "minimum": 0, "maximum": 300},
                   min={"type": "integer", "minimum": 1, "maximum": max(limits.values()) - 10},
                   alt=text(30))
    day = obj(day={"enum": list(limits)}, focus=text(25), warm=text(40), cool=text(40),
              work=array(exercise, 1, 3))
    return obj(title=text(56), preview=text(160), summary=text(230), level=text(24),
               days=array(day, 0, len(limits)), progress=array(text(70), 0, 5),
               assumptions=array(text(95), 0, 3))


def validate(value, rule, path="plan"):
    """Check the schema subset sent to the native decoder, including controls."""
    if "anyOf" in rule:
        for variant in rule["anyOf"]:
            try:
                validate(value, variant, path)
                return
            except ValueError:
                continue
        raise ValueError(f"{path}: no schema alternative matched")
    if "enum" in rule:
        if value not in rule["enum"]:
            raise ValueError(f"{path}: unexpected day")
        return
    kind = rule["type"]
    if kind == "object" and isinstance(value, dict):
        if set(value) == set(rule["required"]):
            for key, child in rule["properties"].items():
                validate(value[key], child, f"{path}.{key}")
            return
    if kind == "array" and isinstance(value, list) and rule["minItems"] <= len(value) <= rule["maxItems"]:
        for index, item in enumerate(value):
            validate(item, rule["items"], f"{path}[{index}]")
        return
    if kind == "string" and isinstance(value, str) and rule["minLength"] <= len(value) <= rule["maxLength"]:
        if value.strip() and not re.search(r"[\x00-\x1f\x7f`|<>\ud800-\udfff]", value):
            return
    if kind == "integer" and type(value) is int and rule["minimum"] <= value <= rule["maximum"]:
        return
    raise ValueError(f"{path}: missing, extra, or out-of-bounds value")


def parse_plan(raw, row):
    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return value

    plan = json.loads(raw, object_pairs_hook=unique)
    validate(plan, schema(row))
    return plan


def render_plan(plan, row):
    """Render model-supplied content and report mechanical defects separately."""
    limits = schedule(row)
    days = plan["days"]
    planned_days = [day["day"] for day in days]
    faults = []
    if days and (len(planned_days) != len(limits) or set(planned_days) != set(limits)):
        faults.append("missing_or_duplicate_training_day")
    if days and len(plan["progress"]) < 3:
        faults.append("insufficient_progression")
    lines = ["```markdown", f"# {plan['title']}", f"*{plan['preview']}*", "",
             "## Summary", plan["summary"], f"**Level:** {plan['level']}", "",
             "## Weekly schedule", "| Day | Focus | Duration |", "|---|---|---|"]
    for label in WEEK:
        sessions = [day for day in days if day["day"] == label]
        for day in sessions:
            duration = 10 + sum(block["min"] for block in day["work"])
            lines.append(f"| {label} | {day['focus']} | {duration} min |")
            if duration > limits[label]:
                faults.append(f"time_exceeded_{label}")
        if days and label not in limits:
            lines.append(f"| {label} | Rest / Active recovery | — |")
    lines.extend(["", "## Workouts"])
    if not days:
        lines.append("No workouts proposed.")
    for number, day in enumerate(days, 1):
        lines.extend([f"### Day {number}: {day['day']} — {day['focus']}",
                      f"**Warm-up (5 min):** {day['warm']}", "",
                      "| Exercise | Sets×Reps | Rest | Notes / Alt |", "|---|---|---|---|"])
        for block in day["work"]:
            lines.append(f"| {block['ex']} | {block['dose']} | {block['rest']} s | "
                         f"{block['min']} min incl. rest and transitions. Alt: {block['alt']} |")
        lines.extend(["", f"**Cool-down (5 min):** {day['cool']}", ""])
    lines.append("## Progression")
    lines.extend("- " + value for value in plan["progress"])
    lines.extend(["", "## Assumptions"])
    lines.extend("- " + value for value in plan["assumptions"])
    lines.append("```")
    return "\n".join(lines), faults
