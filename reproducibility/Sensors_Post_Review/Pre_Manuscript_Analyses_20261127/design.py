"""Freeze comparable training and testing memberships before the new fits."""

from collections import Counter, defaultdict
from datetime import date, timedelta
from importlib.metadata import version
from math import ceil
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
POST = HERE.parent
DESIGN = HERE / "design"
PLAN = DESIGN / "run_plan.json"
LATE_DAY = 28
LATE_CODES = ("08", "10", "15")
MASK_PYTHON = POST / "PlantCLEF_Evaluation_20261111/.venv/bin/python"
E6_SCRIPT = POST / "E6_Visible_Symptoms_Audit_20261124/prepare_samples.py"
sys.path.insert(0, str(POST / "E4_Lighting_Transfer_20261120"))
from e4_inputs import (CODES, DATA, FOLDS, LABELS, PYTHON, SOURCE_FIELDS, dataset, fixed_input_hashes,
                       read_json, sha, stamp, verify_folds, write)
from analyze_time import SENSOR, sensor_records


ROLES = ("train", "validation", "test")
CROP_FIELDS = (*SOURCE_FIELDS, "crop_id", "crop_path", "crop_png_sha256", "annotation_index", "annotation_title", "box_xyxy")


def late_groups(crops, buckets, code, direction):
    source, target = direction.split("_to_")
    eligible = {r["crop_id"] for r in crops if (r["species_code"], r["place"]) in buckets
                and date.fromisoformat(r["date"]) >= buckets[r["species_code"], r["place"]]}
    parts = {role: [] for role in ROLES}
    dates_by_setup = defaultdict(set)
    for row in crops:
        if row["crop_id"] in eligible and row["place"] == source:
            dates_by_setup[row["group"]].add(row["date"])
    assert len(dates_by_setup) == 3, (code, direction, dates_by_setup)
    cutoffs = {}
    for setup, values in dates_by_setup.items():
        dates = sorted(values)
        validation_start = date.fromisoformat(dates[-ceil(len(dates) / 5)])
        cutoffs[setup] = {"validation_start": validation_start.isoformat(),
                          "gap_date": (validation_start - timedelta(days=1)).isoformat()}
    gap_crops = 0
    for row in crops:
        if row["crop_id"] not in eligible:
            continue
        if row["place"] == target:
            parts["test"].append(row)
            continue
        cutoff = cutoffs[row["group"]]
        if row["date"] >= cutoff["validation_start"]:
            parts["validation"].append(row)
        elif row["date"] < cutoff["gap_date"]:
            parts["train"].append(row)
        else:
            gap_crops += 1
    assert sum(map(len, parts.values())) + gap_crops == len(eligible)
    return parts, {"first_eligible_date": {p: buckets[code, p].isoformat() for p in (source, target)},
                   "source_cutoffs_by_setup": cutoffs, "gap_crops": gap_crops}


def verify_parts(parts, protocol):
    photo_sets = {role: {row["source_id"] for row in part} for role, part in parts.items()}
    assert len(set.union(*photo_sets.values())) == sum(map(len, photo_sets.values()))
    if protocol == "holdout":
        site = {role: {row["place"] for row in part} for role, part in parts.items()}
        assert len(site["test"]) == len(site["train"]) == 1
        assert site["train"] == site["validation"] and site["train"].isdisjoint(site["test"])
        setup = {role: {row["group"] for row in part} for role, part in parts.items()}
        assert (setup["train"] | setup["validation"]).isdisjoint(setup["test"])
    counts = {}
    for role, part in parts.items():
        crops = [row["crop_id"] for row in part]
        assert len(crops) == len(set(crops))
        assert set(row["label"] for row in part) == set(LABELS), (protocol, role, Counter(row["label"] for row in part))
        first = {row["source_id"]: row for row in part}.values()
        counts[role] = {"crops": len(crops), "photos": len(photo_sets[role]),
                        "crop_label_counts": dict(Counter(row["label"] for row in part)),
                        "photo_label_counts": dict(Counter(row["label"] for row in first)),
                        "capture_dates": len({row["date"] for row in part})}
    return counts


def plan_job(kind, protocol, code, direction, parts, **extra):
    counts = verify_parts(parts, protocol)
    class_weights = {str(i): len(parts["train"]) / (len(LABELS) * counts["train"]["crop_label_counts"][label])
                     for i, label in enumerate(LABELS)}
    name = f"{kind}_{protocol}_{code}_{direction}"
    output = DESIGN / "jobs" / f"{name}.json"
    write(output, {role: [r["crop_id"] for r in parts[role]] for role in ROLES})
    return {"id": name, "variant": kind, "protocol": protocol, "species_code": code, "direction": direction,
            "plant_name": parts["train"][0]["plant_name"], "counts": counts, "class_weights": class_weights,
            "members_sha256": sha(output), **extra}


def prepare():
    assert Path(sys.prefix).resolve() == PYTHON.parent.parent.resolve(), f"Start with {PYTHON}"
    assert MASK_PYTHON.is_file()
    if PLAN.exists():
        return load_plan(check_inputs=True)
    records = sensor_records()
    anchors = {key: date.fromisoformat(value["thresholds"]["15"]["inferred_sensor_separation_date"])
               for key, value in records.items() if value["thresholds"]["15"]["type"] == "B"}
    eligible_species = tuple(code for code in CODES if all((code, place) in anchors for place in ("L", "B")))
    assert eligible_species == LATE_CODES
    buckets = {key: anchor + timedelta(days=LATE_DAY) for key, anchor in anchors.items()}
    existing = verify_folds()
    print("Verified 60 archived fits and matching held-out photo/crop memberships", flush=True)
    from e4_inputs import split_members
    source_rows, cohort_crops = dataset("holdout")
    source_rows = {r["source_id"]: r for r in source_rows}
    crops_by_species = {code: [r for r in cohort_crops if r["species_code"] == code] for code in CODES}
    jobs = []
    for code in LATE_CODES:
        for direction in FOLDS["holdout"]:
            parts, detail = late_groups(crops_by_species[code], buckets, code, direction)
            jobs.append(plan_job("late", "holdout", code, direction, parts, **detail))

    cohorts = {}
    for code, crops in crops_by_species.items():
        index = {}
        for row in crops:
            source = source_rows[row["source_id"]]
            details = {key: row[key] for key in CROP_FIELDS}
            for key in ("local_label_path", "label_sha256"):
                details[key] = source[key]
            index[row["crop_id"]] = details
        for row in index.values():
            assert Path(row["crop_path"]).is_file() and Path(row["local_label_path"]).is_file(), row["crop_id"]
        output = DESIGN / "cohorts" / f"{code}.json"
        write(output, index)
        cohorts[code] = {"sha256": sha(output), "crops": len(index)}
        for protocol in FOLDS:
            for direction in FOLDS[protocol]:
                parts, _, baseline = split_members(protocol, code, direction)
                job = plan_job("mask", protocol, code, direction, parts, baseline=baseline)
                assert job["class_weights"] == baseline["class_weights"]
                jobs.append(job)
        print(f"Locked input membership and polygon availability for class {code}", flush=True)

    assert len(jobs) == len({job["id"] for job in jobs}) == 66
    plan = {"created_utc": stamp(), "protocol_sha256": sha(HERE / "Protocol.md"),
            "sensor_sha256": sha(SENSOR), "baseline_hashes": fixed_input_hashes(), "e6_mask_code_sha256": sha(E6_SCRIPT),
            "keras_versions": {name: version(name) for name in ("tensorflow", "tensorflow-metal", "keras")},
            "checked_reference_folds": len(existing), "cohorts": cohorts, "jobs": jobs,
            "late_day": LATE_DAY, "late_codes": LATE_CODES, "seed": 42, "class_order": LABELS}
    write(PLAN, plan)
    print(f"Frozen {len(jobs)} new fits with SHA-256 {sha(PLAN)}", flush=True)
    return plan


def load_plan(check_inputs=False):
    plan = read_json(PLAN)
    assert plan["protocol_sha256"] == sha(HERE / "Protocol.md")
    if check_inputs:
        assert plan["sensor_sha256"] == sha(SENSOR) and plan["e6_mask_code_sha256"] == sha(E6_SCRIPT)
        assert plan["baseline_hashes"] == fixed_input_hashes()
        assert plan["keras_versions"] == {name: version(name) for name in plan["keras_versions"]}
    return plan


def load_index(code, plan):
    path = DESIGN / "cohorts" / f"{code}.json"
    assert sha(path) == plan["cohorts"][code]["sha256"]
    return read_json(path)


def load_parts(job, index):
    path = DESIGN / "jobs" / f'{job["id"]}.json'
    assert sha(path) == job["members_sha256"]
    return {role: [index[cid] for cid in ids] for role, ids in read_json(path).items()}


if __name__ == "__main__":
    prepare()
