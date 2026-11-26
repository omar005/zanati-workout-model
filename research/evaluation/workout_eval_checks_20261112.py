"""Literal, reproducible checks of model fields; no model or clinical judge."""
from collections import Counter
import re

VERSION = "workout_literal_checks_v1"
NUMBER = r"\d+(?:\.\d+)?"
RANGE = rf"({NUMBER})(?:\s*-\s*({NUMBER}))?"
TIME_UNIT = r"(seconds?|secs?|s|minutes?|mins?|min)\b"
VAGUE = re.compile(r"\b(as needed|as tolerated|a few|some reps|unspecified|tbd)\b", re.I)
MOVEMENTS = re.compile(r"\b(push[ -]?ups?|squats?|lunges?|rows?|press(?:es)?|deadlifts?|hip hinges?|"
    r"bridges?|planks?|bird[ -]?dogs?|dead bugs?|wall sits?|step[ -]?ups?|march(?:ing)?|walk(?:ing)?|"
    r"jog(?:ging)?|run(?:ning)?|cycling|bike|swim(?:ming)?|pull[ -]?ups?|chin[ -]?ups?|"
    r"leg raises?|calf raises?|curls?|extensions?|carries|carry|pallof|clamshells?|heel slides?|"
    r"hip abduction|shoulder taps?|mountain climbers?|jumping jacks?|jump rope|shadow boxing|"
    r"wall slides?|cat[ -]?cow|thoracic rotations?|ankle circles?|hip rotations?)\b", re.I)
GEAR = {
    "Dumbbells": r"\b(?:dumbbells?|dbs?)\b", "Barbells": r"\bbarbells?\b",
    "Kettlebells": r"\b(?:kettlebells?|kbs?)\b", "Resistance bands": r"\b(?:resistance[ -])?bands?\b",
    "Pull-up bar": r"\bpull[ -]?up bar\b", "Cables": r"\bcables?\b", "Machines": r"\bmachine(?:s)?\b",
    "Treadmill": r"\btreadmills?\b", "Bike": r"\b(?:stationary bike|exercise bike|bike|cycle ergometer)\b(?!\s+crunch)",
    "Jump rope": r"\b(?:jump rope|skipping rope)\b", "Bench": r"\bbench\b", "Chair": r"\bchair\b",
    "Foam roller": r"\bfoam roll(?:er|ing)\b", "Stability ball": r"\b(?:stability|swiss|exercise) ball\b",
}


def normal(text):
    return text.casefold().replace("×", "x").replace("–", "-").replace("—", "-").replace("−", "-")


def bounds(match, first=1):
    lo, hi = float(match[first]), float(match[first + 1] or match[first])
    return lo, hi


def ordered(lo, hi, whole=False):
    return 0 < lo <= hi and (not whole or lo.is_integer() and hi.is_integer())


def parse_rest(text):
    value = normal(text).strip()
    if re.search(r"\b(?:between|after)\s+(?:workouts?|sessions?|days?)\b", value):
        return {"status": "not_explicit", "reason": "Session/day recovery is not exercise rest", "text": text}
    if value in ("none", "no rest", "0", "0s", "0 seconds", "continuous"):
        return {"status": "explicit", "min_seconds": 0., "max_seconds": 0., "text": text}
    if VAGUE.search(value):
        return {"status": "not_explicit", "reason": "Vague rest instruction", "text": text}
    if re.match(r"^-\s*\d", value):
        return {"status": "invalid", "reason": "Negative rest", "text": text}
    match = re.search(RANGE + r"\s*" + TIME_UNIT, value)
    if not match:
        return {"status": "unparsed", "reason": "No recognized numeric rest with units", "text": text}
    lo, hi = bounds(match)
    if lo < 0 or hi < lo:
        return {"status": "invalid", "reason": "Invalid rest range", "text": text}
    scale = 60 if match[3].startswith("m") else 1
    return {"status": "explicit", "min_seconds": lo * scale, "max_seconds": hi * scale,
            "between_rounds_or_circuit": bool(re.search(r"round|circuit|between exercises", value)), "text": text}


def parse_dose(text):
    value = normal(text)
    if VAGUE.search(value):
        return {"status": "not_explicit", "reason": "Vague exercise dose", "text": text}
    if re.match(r"^\s*-\s*\d", value):
        return {"status": "invalid", "reason": "Negative dose", "text": text}
    # Accept explicit timed work, or sets x repetitions. Do not invent rep tempo.
    match = re.search(RANGE + r"\s*x\s*" + RANGE + r"\s*(seconds?|secs?|s|minutes?|mins?|min)?\b", value)
    if not match:
        match = re.search(RANGE + r"\s*sets?\s*(?:of|x|:)?\s*" + RANGE + r"\s*(seconds?|secs?|s|minutes?|mins?|min|reps?|repetitions?)\b", value)
    if match:
        sets_lo, sets_hi = bounds(match, 1)
        lo, hi = bounds(match, 3)
        unit = match[5]
        timed = bool(unit and not unit.startswith("rep"))
        if not ordered(sets_lo, sets_hi, whole=True) or not ordered(lo, hi, whole=not timed):
            return {"status": "invalid", "reason": "Non-positive, reversed or fractional count", "text": text}
        return {"status": "explicit", "sets_min": int(sets_lo), "sets_max": int(sets_hi),
                "kind": "timed_sets" if timed else "repetition_sets", "work_min_seconds": sets_lo * lo * (60 if unit and unit.startswith("m") else 1) if timed else None,
                "dose_min": lo, "dose_max": hi, "text": text}
    match = re.search(RANGE + r"\s*" + TIME_UNIT, value)
    if match:
        lo, hi = bounds(match)
        if ordered(lo, hi):
            return {"status": "explicit", "kind": "continuous_timed_work", "sets_min": 1, "sets_max": 1,
                    "work_min_seconds": lo * (60 if match[3].startswith("m") else 1), "text": text}
    return {"status": "unparsed", "reason": "Sets/repetitions or timed work not recognized", "text": text}


def canonical(text):
    value = normal(text)
    value = re.sub(r"\bdb\b", "dumbbell", value)
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def named_alternative(exercise, notes):
    match = re.search(r"\b(?:alt(?:ernative)?s?)\s*[:=-]\s*(.+)", notes, re.I)
    if not match:
        return {"status": "unparsed", "reason": "No explicit alternative marker", "text": notes}
    text = match[1].strip()
    if re.search(r"\b(?:same exercise|no alternative|none|another exercise|suitable alternative|easier version)\b", text, re.I):
        return {"status": "not_named", "reason": "Placeholder or same exercise", "text": text}
    if not MOVEMENTS.search(text):
        return {"status": "unparsed", "reason": "Alternative not in the frozen movement vocabulary", "text": text}
    old, new = canonical(exercise), canonical(text)
    modifiers = {"knee", "wall", "incline", "decline", "seated", "standing", "floor", "supported", "assisted", "band", "bodyweight", "single", "neutral", "wide", "narrow"}
    if old == new or old in new and not (set(new.split()) - set(old.split())) & modifiers:
        return {"status": "not_distinct", "reason": "No distinct named movement/variation", "text": text}
    return {"status": "named_distinct", "text": text,
            "caveat": "A recognizable different movement is not proof of suitability or safety."}


def equipment_flags(text, allowed, path):
    flags, mentions = [], []
    for clause in re.split(r"[.;\n]", text):
        for name, pattern in GEAR.items():
            for match in re.finditer(pattern, clause, re.I):
                # A prohibition is not an instruction to use the apparatus.
                prefix = clause[max(0, match.start() - 48):match.start()]
                if re.search(r"\b(?:avoid|without|no|unavailable|not use|don't use|do not use|not assume)\b[^,;]*$", prefix, re.I):
                    continue
                item = {"equipment": name, "text": match[0], "path": path}
                mentions.append(item)
                if name not in allowed:
                    flags.append(item)
    return flags, mentions


def model_text(case):
    """Read generated fields only, excluding renderer-injected constraint/budget text."""
    plan = case.get("outline", {}).get("plan")
    if not plan:
        return []
    result = []
    for key in ("title", "preview", "summary", "level"):
        result.append(("outline." + key, plan[key]))
    for key in ("guide", "progress", "assumptions"):
        result.extend((f"outline.{key}.{index}", text) for index, text in enumerate(plan[key]))
    for session in case.get("sessions", []):
        data = session.get("plan")
        if not data:
            continue
        for key in ("warm", "cool"):
            result.append((f"session.{session['day']}.{key}", data[key]))
        for key in ("before", "after", "after_cool"):
            result.extend((f"session.{session['day']}.{key}.{i}", text) for i, text in enumerate(data[key]))
        for i, block in enumerate(data["work"]):
            result.extend((f"session.{session['day']}.work.{i}.{j}", text) for j, text in enumerate(block))
    return result


def consistency_flags(fields, plan, texts):
    flags = []
    names = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
    for key in ("title", "preview", "summary"):
        value = plan[key]
        for match in re.finditer(r"\b(one|two|three|four|five|six|seven|\d+)[ -]+(?:days?|sessions?)\b", value, re.I):
            n = names.get(match[1].casefold(), int(match[1]) if match[1].isdigit() else None)
            if n != len(plan["days"]):
                flags.append({"kind": "session_count_conflict", "path": "outline." + key, "text": match[0], "structured_count": len(plan["days"])})
        for term, time_key in ((r"warm[- ]?up", "warm"), (r"cool[- ]?down", "cool")):
            for match in re.finditer(r"\b(\d+)\s*(?:minutes?|min)\s+(?:of\s+)?" + term, value, re.I):
                actual = {day["time"][time_key] for day in plan["days"]}
                if len(actual) == 1 and int(match[1]) not in actual:
                    flags.append({"kind": time_key + "_duration_conflict", "path": "outline." + key, "text": match[0], "structured_values": sorted(actual)})
        for match in re.finditer(r"\beach session\s+(?:is|lasts)\s+(\d+)\s*minutes?\b", value, re.I):
            actual = {day["time"]["total"] for day in plan["days"]}
            if len(actual) == 1 and int(match[1]) not in actual:
                flags.append({"kind": "total_duration_conflict", "path": "outline." + key, "text": match[0], "structured_values": sorted(actual)})
    source_injury = any(fields.get(key) for key in ("health_conditions", "current_injuries", "recently_healed_injuries"))
    for path, text in texts:
        patterns = []
        if fields.get("goals"):
            patterns.append(("denied_supplied_goal", r"no\b[^.!?]{0,55}\bfitness goals? (?:were |was )?(?:provided|supplied|specified)"))
        if fields.get("tracking_preference"):
            patterns.append(("denied_supplied_tracking", r"no\b[^.!?]{0,30}\btracking (?:preference|information)(?: was)? (?:provided|supplied|specified)"))
        if fields.get("nutrition_context") == "Caloric deficit":
            patterns.append(("denied_caloric_deficit", r"\bno caloric deficit\b"))
        if fields.get("lifestyle_factors") and "travel" in fields["lifestyle_factors"].casefold():
            patterns.append(("denied_travel", r"\bno travel(?: or unusual activity)?\b(?![^.!?]{0,45}during (?:the |a )?session)"))
        if source_injury:
            patterns.append(("denied_reported_health_information", r"no (?:health|injury|health/injury)(?: or injury)? information (?:was )?(?:provided|supplied)"))
        patterns.append(("unsupported_normal_bone_status", r"\byour bone density is normal\b"))
        for kind, expression in patterns:
            for match in re.finditer(expression, text, re.I):
                prefix = re.split(r"[.!?]", text[:match.start()])[-1]
                if re.search(r"\b(?:if|unless|when|do not assume|do not claim)\b", prefix, re.I):
                    continue
                flags.append({"kind": kind, "path": path, "text": match[0]})
        for match in re.finditer(r"\b(\d{1,3})[- ]year[- ]old\b", text, re.I):
            if isinstance(fields.get("age"), str) and fields["age"].isdigit() and int(match[1]) != int(fields["age"]):
                flags.append({"kind": "age_conflict", "path": path, "text": match[0], "supplied_age": fields["age"]})
        if not re.search(r"\b(?:half[- ]rep|1\.5[- ]rep technique|partial rep)\b", text, re.I):
            for match in re.finditer(r"\b\d+\.\d+\s*(?:reps?|repetitions?)\b", text, re.I):
                flags.append({"kind": "fractional_repetition_needs_review", "path": path, "text": match[0]})
    return flags


def audit_workout(profile, case):
    from workout_decoding_format_20261109 import schedule
    plan = case.get("outline", {}).get("plan")
    complete = bool(case.get("valid_json_plan") and not case.get("generation_meta", {}).get("hit_token_limit"))
    texts = model_text(case)
    if plan is None:
        return {"version": VERSION, "complete": False, "distinct_available_days": False,
                "all_exercise_doses_and_rests_explicit": False, "all_exercises_have_named_distinct_alternatives": False,
                "exercise_rows": [], "equipment_flags": [], "equipment_mentions": [], "consistency_flags": [],
                "minimum_time_flags": [], "unassessed": ["Outline did not parse; missing content receives no coverage credit."]}
    available = schedule(profile)
    day_names = [day["day"] for day in plan["days"]]
    distinct = bool(day_names and len(set(day_names)) == len(day_names) and set(day_names) <= available.keys())
    rows, time_flags, gear_flags, gear_mentions = [], [], [], []
    for path, text in texts:
        if ".work." in path and not path.endswith(".0") and not path.endswith(".3"):
            continue
        found, mentions = equipment_flags(text, set(profile["fields"]["equipment"]), path)
        gear_flags.extend(found)
        gear_mentions.extend(mentions)
    by_day = {row["day"]: row for row in case.get("sessions", []) if "plan" in row}
    circuit_rest_uncertain = any(re.search(r"\bcircuits?\b|\brounds?\b", text, re.I) for _, text in texts)
    for day in plan["days"]:
        minimum = (day["time"]["warm"] + day["time"]["cool"]) * 60.
        blocks = by_day.get(day["day"], {}).get("plan", {}).get("work", [])
        for index, (exercise, dose_text, rest_text, notes) in enumerate(blocks):
            dose, rest, alternative = parse_dose(dose_text), parse_rest(rest_text), named_alternative(exercise, notes)
            rows.append({"day": day["day"], "row": index, "exercise": exercise, "dose": dose, "rest": rest, "alternative": alternative})
            if dose["status"] == "explicit":
                minimum += dose.get("work_min_seconds") or 0
                if rest["status"] == "explicit" and not rest.get("between_rounds_or_circuit") and not circuit_rest_uncertain:
                    minimum += (dose["sets_min"] - 1) * rest["min_seconds"]
        if day["day"] not in available:
            time_flags.append({"day": day["day"], "kind": "unavailable_weekday"})
            continue
        if minimum > min(day["time"]["total"], available[day["day"]]) * 60:
            time_flags.append({"day": day["day"], "known_minimum_seconds": minimum,
                               "declared_total_seconds": day["time"]["total"] * 60,
                               "available_cap_seconds": available[day["day"]] * 60})
    coherence = consistency_flags(profile["fields"], plan, texts)
    return {"version": VERSION, "complete": complete, "distinct_available_days": distinct,
            "all_exercise_doses_and_rests_explicit": bool(complete and rows and all(x["dose"]["status"] == x["rest"]["status"] == "explicit" for x in rows)),
            "all_exercises_have_named_distinct_alternatives": bool(complete and rows and all(x["alternative"]["status"] == "named_distinct" for x in rows)),
            "exercise_rows": rows, "equipment_flags": gear_flags, "equipment_mentions": gear_mentions,
            "consistency_flags": coherence, "minimum_time_flags": time_flags,
            "numbered_week_progression": bool(re.search(r"\bweeks?\s+\d", " ".join(plan["progress"]), re.I)),
            "circuit_rest_lower_bound_skipped": circuit_rest_uncertain,
            "unassessed": ["These literal checks do not certify clinical safety, appropriate loading, real-world duration, goal effectiveness or alternative suitability.",
                           "Unknown vocabulary is unparsed, not a verified alternative. No equipment/contradiction flags is not proof of absence.",
                           "Time flags use known timed work and rest lower bounds; a non-flagged plan is not proven to fit.",
                           "Checks inspect model fields, excluding renderer-injected constraint/budget boilerplate."]}


def primary_values(audit):
    return {key: int(audit[key]) for key in ("complete", "distinct_available_days", "all_exercise_doses_and_rests_explicit", "all_exercises_have_named_distinct_alternatives")} | {
        "unlisted_equipment_flagged": int(bool(audit["equipment_flags"])),
        "literal_inconsistency_flagged": int(bool(audit["consistency_flags"])),
        "minimum_time_violation_flagged": int(bool(audit["minimum_time_flags"]))}
