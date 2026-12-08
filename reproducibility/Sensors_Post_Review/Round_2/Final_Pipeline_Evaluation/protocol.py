"""Freeze the publication evaluation and apply its gate to the archived route outputs."""

import argparse
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
from statistics import NormalDist
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "Independent_E2E"
sys.path.insert(0, str(ORIGINAL))
import evaluate as primary

TAU = 0.9942572116851808
LOCK = HERE / "protocol.json"
BASELINE = HERE / "location_holdout"
CALIBRATION = primary.CALIBRATION
PROJECT = primary.POST.parent


def frozen_write(path, value):
    if path.exists():
        if primary.read_json(path) != value:
            raise ValueError(f"Inputs differ from the frozen run in {path}")
    else:
        primary.write_json(path, value)


def calibration():
    old = primary.read_json(ORIGINAL / "rejection_calibration.json")
    samples = {r["id"]: r for r in primary.read_json(CALIBRATION)["records"]}
    scores = old["scores"]
    assert len(scores) == len({r["id"] for r in scores}) == len(samples) == 205
    screened, excluded = [], []
    for row in scores:
        ref = samples[row["id"]]
        assert ref["sha256"] == row["source_sha256"] and ref["group"] == row["group"]
        family = (ref["family"] or "").strip().casefold()
        genus = (ref["genus"] or "").strip().casefold()
        if row["group"] == "nontarget":
            assert family and genus
        if row["group"] == "nontarget" and (family == "cactaceae" or genus in {"dracaena", "sansevieria"}):
            excluded.append({**row, "genus": ref["genus"], "family": ref["family"], "species": ref["species"]})
        else:
            screened.append(row)
    negatives = sorted((r["score"] for r in screened if r["group"] == "nontarget"), reverse=True)
    positives = [r["score"] for r in screened if r["group"] == "target"]
    tolerated = (3 * len(negatives) - 1) // 100
    tau = math.nextafter(negatives[tolerated], math.inf)
    assert len(excluded) == 9 and len(negatives) == 92 and len(positives) == 104
    assert tau == TAU
    return {
        "source_manifest_sha256": primary.file_hash(CALIBRATION),
        "archived_score_receipt_sha256": primary.file_hash(ORIGINAL / "rejection_calibration.json"),
        "criterion": "maximise acceptance with fewer than 3% non-target false acceptances on calibration",
        "threshold": tau, "threshold_display": "0.99426",
        "excluded_non_targets": excluded, "excluded_genera": dict(Counter(x["genus"] for x in excluded)),
        "target_n": len(positives), "target_accepted": sum(x >= tau for x in positives),
        "non_target_n": len(negatives), "non_target_accepted": sum(x >= tau for x in negatives),
        "included_ids": sorted(r["id"] for r in screened),
    }


def freeze():
    old = primary.read_json(ORIGINAL / "evaluation_lock.json")
    plan = primary.settings(include_leaves=True)
    for key, value in plan.items():
        assert old[key] == value, key
    assert primary.file_hash(primary.OLD / "scheduling_reference.py") == old["rule_sha256"]
    test = list(primary.rows(primary.TEST))
    membership = primary.audit_new_development(test)
    from freeze_test import state_development_membership
    ids, crc, hashes, states = state_development_membership()
    assert len(states) == 30
    assert all(r["source_id"] not in ids and (r["image_bytes"], r["image_zip_crc"]) not in crc
               and r["image_sha256"] not in hashes for r in test)
    assert Counter(Counter(r["setup_group"] for r in test).values()) == {20: 90}
    assert Counter(r["treatment_fold"] for r in test) == {"L_to_B": 900, "B_to_L": 900}
    receipt = calibration()
    assert old["calibration_sha256"] == receipt["source_manifest_sha256"]
    assert old["calibration_receipt_sha256"] == receipt["archived_score_receipt_sha256"]
    frozen_write(HERE / "calibration.json", receipt)
    frozen_write(HERE / "development_audit.json", {
        "front_end": membership, "location_holdout_models": len(states),
        "location_holdout_test_overlaps": 0,
    })
    lock = {
        **plan, "tau": TAU, "rule_sha256": old["rule_sha256"],
        "previous_gate": old["tau"], "source_predictions_sha256": primary.file_hash(ORIGINAL / "predictions.jsonl"),
        "source_evaluation_lock_sha256": primary.file_hash(ORIGINAL / "evaluation_lock.json"),
        "calibration_receipt_sha256": primary.file_hash(HERE / "calibration.json"),
        "test_n": len(test), "outside_training_source_n": sum(r["outside_training_source"] for r in test),
    }
    frozen_write(LOCK, lock)
    print(f"Frozen {len(test)} photos, 47 verified checkpoints and gate {TAU}", flush=True)
    return lock


def rate(successes, total):
    if total == 0:
        return {"count": successes, "denominator": total, "rate": None, "wilson_95ci": None}
    z = NormalDist().inv_cdf(.975)
    p = successes / total
    divisor = 1 + z * z / total
    center = (p + z * z / (2 * total)) / divisor
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / divisor
    return {"count": successes, "denominator": total, "rate": p,
            "wilson_95ci": [max(0., center - half), min(1., center + half)]}


def species_metrics(rows):
    n = len(rows)
    passed = sum(r["accepted"] for r in rows)
    correct = sum(r["predicted_species"] == r["species_code"] for r in rows)
    both = sum(r["accepted"] and r["predicted_species"] == r["species_code"] for r in rows)
    return {
        "accuracy_before_gate": rate(correct, n), "acceptance": rate(passed, n),
        "accepted_and_correct_all_targets": rate(both, n), "accuracy_among_accepted": rate(both, passed),
        "incorrect_rejected": n - correct - (passed - both), "correct_rejected": correct - both,
    }


def apply_gate(lock):
    prior = ORIGINAL / "predictions.jsonl"
    assert lock["source_predictions_sha256"] == primary.file_hash(prior)
    old = primary.read_json(ORIGINAL / "evaluation_summary.json")
    assert old["predictions_sha256"] == lock["source_predictions_sha256"]
    records = list(primary.rows(prior))
    test = {r["source_id"]: r for r in primary.rows(primary.TEST)}
    assert len(records) == len(test) == len({r["source_id"] for r in records}) == 1800
    assert {r["source_id"] for r in records} == test.keys()
    assert primary.aggregate(records) == old["full"]
    assert TAU >= lock["previous_gate"]
    result = []
    for row in records:
        assert row["accepted"] == (row["score"] >= lock["previous_gate"])
        ref = test[row["source_id"]]
        assert all(row[k] == ref[k] for k in ("species_code", "label", "treatment_fold", "setup_group"))
        updated = deepcopy(row)
        if row["score"] < TAU:
            updated.update(accepted=False, usable_leaves=0, predicted_treatment=None, diagnosis_status="rejected")
            updated.pop("leaf_attempts", None)
            for calendar_case in updated["calendar"]:
                calendar_case["prediction"] = None
        result.append(updated)
    BASELINE.mkdir(exist_ok=True)
    output = BASELINE / "predictions.jsonl"
    content = "".join(primary.encode(row) + "\n" for row in result)
    if output.exists():
        assert output.read_text() == content
    else:
        from freeze_test import write_text_atomic
        write_text_atomic(output, content)
    cohorts = {"full": result,
               "outside_ts": [r for r in result if r["outside_training_source"]],
               "reserved_inside_ts": [r for r in result if not r["outside_training_source"]]}
    species = {}
    for code in primary.CODES:
        cohort = [r for r in result if r["species_code"] == code]
        assert len(cohort) == 120
        species[code] = {**primary.aggregate(cohort), "usable_crops": sum(r["usable_leaves"] for r in cohort),
                         "plant_identification": species_metrics(cohort)}
    summary = {
        "threshold": TAU, "test_sha256": lock["test_sha256"], "protocol_sha256": primary.file_hash(LOCK),
        "predictions_sha256": primary.file_hash(output),
        "method": "reapply the stricter fixed gate to archived scores and retain downstream outputs for surviving inputs",
        **{label: primary.aggregate(cohort) for label, cohort in cohorts.items()},
        "by_species": species,
        "by_place": {loc: primary.aggregate([r for r in result if r["place"] == loc]) for loc in ("B", "L")},
        "internal_plant_identification": {key: species_metrics(cohort) for key, cohort in cohorts.items()},
        "treatment_confusion_counts": {
            label: dict(Counter(r["predicted_treatment"] or "no_output" for r in result if r["label"] == label))
            for label in primary.STATE_ORDER},
        "diagnosis_status": dict(Counter(r["diagnosis_status"] for r in result)),
    }
    assert summary["full"]["accepted"] <= old["full"]["accepted"]
    assert summary["full"]["joint_match"] <= old["full"]["joint_match"]
    assert sum(summary["diagnosis_status"].values()) == 1800
    frozen_write(BASELINE / "summary.json", summary)
    print(primary.encode({k: summary[k] for k in ("full", "outside_ts", "diagnosis_status")}), flush=True)
    print("Parlour palm", primary.encode({k: species["04"][k] for k in (
        "inputs", "accepted", "usable_leaf", "usable_crops")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    arguments = parser.parse_args()
    settings = freeze()
    if not arguments.freeze_only:
        apply_gate(settings)
