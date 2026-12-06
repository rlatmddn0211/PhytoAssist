"""Evaluation-only implementation of manuscript Eqs. (1)-(6), Table S1.

Recovered application code has no date rule. This is a new implementation,
not a claim about the deployed app, nor a physiological reference standard.
"""
from datetime import date, timedelta
from fractions import Fraction

# Exact table values; botanical categories retained solely to reproduce the paper.
PARAMETERS = {
    "관음죽": (7, "meso"), "금전수": (28, "xero"),
    "디펜바키아": (8, "hygro"), "몬스테라": (5, "hygro"),
    "벵갈고무나무": (10, "hygro"), "보스턴고사리": (8, "hygro"),
    "부레옥잠": (None, "aquatic"), "선인장": (21, "xero"),
    "스투키": (21, "xero"), "스파티필럼": (7, "meso"),
    "오렌지쟈스민": (7, "meso"), "올리브나무": (10, "xero"),
    "테이블야자": (10, "meso"), "호접란": (7, "meso"), "홍콩야자": (10, "meso"),
}
CATEGORY_MEANS = {
    category: Fraction(sum(t for t, c in PARAMETERS.values() if c == category),
                       sum(c == category for _, c in PARAMETERS.values()))
    for category in ["xero", "meso", "hygro"]
}
WEIGHTS = {c: value / sum(CATEGORY_MEANS.values()) for c, value in CATEGORY_MEANS.items()}


def postponement_days(species):
    interval, category = PARAMETERS[species]
    if interval is None:
        return None
    raw = interval * WEIGHTS[category]
    # Half-up rounding using exact fractions, not Python's ties-to-even round().
    return max(1, (2 * raw.numerator + raw.denominator) // (2 * raw.denominator))


def recommend(species, state, capture_date, last_watering_date):
    if species not in PARAMETERS:
        raise ValueError(f"Unknown plant class: {species}")
    state = "dry" if state == "underwatered" else state
    if state not in {"dry", "normal", "overwatered"}:
        raise ValueError(f"Unknown state: {state}")
    p = date.fromisoformat(capture_date) if isinstance(capture_date, str) else capture_date
    w = date.fromisoformat(last_watering_date) if isinstance(last_watering_date, str) else last_watering_date
    if not isinstance(p, date) or not isinstance(w, date) or w > p:
        raise ValueError("Dates must be valid and last watering cannot be in the future.")
    interval, category = PARAMETERS[species]
    if interval is None:
        return {"action": "aquatic_water_level_management", "next_date": None,
                "baseline_date": None, "delay_days": None, "date_rule_applicable": False}
    baseline = w + timedelta(days=interval)
    delay = postponement_days(species)
    if p < baseline:
        if state == "dry":
            action, next_date = "water_now", p
        elif state == "normal":
            action, next_date = "keep_baseline", baseline
        else:
            action, next_date = "reassess_at_baseline", baseline
    elif state in {"dry", "normal"}:
        action, next_date = "water_now", p
    else:
        action, next_date = "postpone_and_reassess", p + timedelta(days=delay)
    return {"action": action, "next_date": next_date.isoformat(),
            "baseline_date": baseline.isoformat(), "delay_days": delay,
            "date_rule_applicable": True}


def calendar_scenarios(true_species, capture_date):
    """Synthetic history: true-class due date is tomorrow, today, or yesterday."""
    p = date.fromisoformat(capture_date)
    interval, _ = PARAMETERS[true_species]
    if interval is None:
        return []
    return [{"scenario": name, "capture_date": p.isoformat(),
             "last_watering_date": (p + timedelta(days=offset-interval)).isoformat(),
             "history_is_synthetic": True}
            for name, offset in [("before_due", 1), ("on_due", 0), ("after_due", -1)]]


def verify_against_paper():
    # Independent expected values transcribed from Supplementary Table S1.
    expected = {"관음죽": 2, "금전수": 16, "디펜바키아": 2, "몬스테라": 1,
                "벵갈고무나무": 2, "보스턴고사리": 2, "부레옥잠": None,
                "선인장": 12, "스투키": 12, "스파티필럼": 2, "오렌지쟈스민": 2,
                "올리브나무": 6, "테이블야자": 2, "호접란": 2, "홍콩야자": 2}
    assert CATEGORY_MEANS == {"xero": Fraction(20), "meso": Fraction(8), "hygro": Fraction(31,4)}
    assert {s: postponement_days(s) for s in PARAMETERS} == expected
    assert recommend("금전수", "overwatered", "2026-03-10", "2026-03-01")["next_date"] == "2026-03-29"
    assert recommend("금전수", "overwatered", "2026-03-29", "2026-03-01")["next_date"] == "2026-04-14"
    assert recommend("금전수", "overwatered", "2026-03-31", "2026-03-01")["next_date"] == "2026-04-16"
    checks = 0
    for species, (interval, _) in PARAMETERS.items():
        if interval is None:
            assert calendar_scenarios(species, "2026-12-31") == []
            continue
        for scenario in calendar_scenarios(species, "2026-12-31"):
            p = scenario["capture_date"]
            w = scenario["last_watering_date"]
            for state in ["dry", "normal", "overwatered"]:
                out = recommend(species, state, p, w)
                assert date.fromisoformat(out["next_date"]) >= date.fromisoformat(p)
                if state == "dry":
                    assert out["action"] == "water_now" and out["next_date"] == p
                if scenario["scenario"] == "before_due" and state != "dry":
                    assert out["next_date"] == "2027-01-01"
                if scenario["scenario"] != "before_due" and state == "normal":
                    assert out["action"] == "water_now" and out["next_date"] == p
                checks += 1
    assert recommend("몬스테라", "normal", "2024-02-28", "2024-02-24")["next_date"] == "2024-02-29"
    return {"all_15_table_delays_match": True, "terrestrial_branch_checks": checks,
            "manuscript_zz_examples_match": True, "late_capture_anchor_verified": True,
            "year_boundary_and_leap_day_verified": True,
            "interpretation": "Reference-rule implementation checked, not irrigation efficacy."}


if __name__ == "__main__":
    import json
    print(json.dumps(verify_against_paper(), indent=2))
