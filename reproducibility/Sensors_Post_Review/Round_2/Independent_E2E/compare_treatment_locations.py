"""Replay only the treatment stage on the frozen 400-photo outside-TS cohort."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
import os
from pathlib import Path

import numpy as np

import evaluate as primary


ROOT = primary.ROOT
POST = primary.POST
OUT = ROOT / "mixed_location_control_400"
PRIMARY_LOCK = ROOT / "evaluation_lock.json"
PRIMARY_PREDICTIONS = ROOT / "predictions.jsonl"
FOLD_MATCH = {"L_to_B": "A_to_B", "B_to_L": "B_to_A"}


def checked_assets(photos):
    test_ids = {x["source_id"] for x in photos}
    test_hashes = {x["image_sha256"] for x in photos}
    test_origins = {(x["image_bytes"], x["image_zip_crc"]) for x in photos}
    assets, development_days = {}, {}
    for base, manifest in (
        (POST / "R1_Comment1_SixClass_RandomControl_20261112",
         POST / "R1_Comment1_SixClass_RandomControl_20261112" / "manifests"),
        (POST / "All15_Experiments_20261115" / "03_image_random_control",
         POST / "R1_Comment1_All15_Data_20261115" / "manifests"),
    ):
        lock = base / "run_lock.json"
        receipt_lock = primary.file_hash(lock)
        configuration = primary.read_json(lock)
        crops, sources = manifest / "crops.jsonl", manifest / "prepared_sources.jsonl"
        if "crop_manifest_sha256" in configuration:
            assert primary.file_hash(crops) == configuration["crop_manifest_sha256"]
            assert primary.file_hash(sources) == configuration["source_manifest_sha256"]
        else:
            assert primary.file_hash(crops) == configuration["input_hashes"]["manifests/crops.jsonl"]
            assert primary.file_hash(sources) == configuration["input_hashes"]["manifests/prepared_sources.jsonl"]
        parents = {x["crop_id"]: x["source_id"] for x in primary.rows(crops)}
        by_id = {x["source_id"]: x for x in primary.rows(sources)}
        for path in sorted((base / "models").glob("*/completed.json")):
            card = primary.read_json(path)
            name = card["name"]
            model = path.with_name("final.keras")
            assert name not in assets and card["run_lock_sha256"] == receipt_lock
            assert tuple(card["class_order"]) == primary.STATE_ORDER
            assert primary.file_hash(model) == card["model_sha256"]
            ids = {parents[x] for x in card["train_crop_ids"] + card["validation_crop_ids"]}
            dev = [by_id[x] for x in ids]
            assert not ids & test_ids, name
            assert not test_hashes & {x["image_sha256"] for x in dev}, name
            assert not test_origins & {(x["source_bytes"], x["source_zip_crc"]) for x in dev}, name
            development_days[name] = {(x["group"], x["date"].replace("-", "")) for x in dev}
            assets[name] = {"path": str(model), "sha256": card["model_sha256"],
                            "development_receipt_sha256": primary.file_hash(path)}
    expected = {f"{code}_{fold}" for code in primary.CODES for fold in FOLD_MATCH.values()}
    assert assets.keys() == expected
    assignment_overlap = sum(
        (x["setup_group"], x["capture_date"]) in
        development_days[f'{x["species_code"]}_{FOLD_MATCH[x["treatment_fold"]]}']
        for x in photos
    )
    all_dev_days = set().union(*development_days.values())
    audit = {"development_photo_overlaps_across_all_control_checkpoints": 0,
             "photos_sharing_setup_date_with_assigned_control_checkpoint": assignment_overlap,
             "photos_sharing_setup_date_with_any_control_checkpoint": sum(
                 (x["setup_group"], x["capture_date"]) in all_dev_days for x in photos)}
    return assets, audit


class PairedRoute(primary.IndependentRoute):
    """Score both treatment models on each batch of the exact same detected leaf crops."""

    def probabilities(self, species, inputs):
        held_out = super().probabilities(species, inputs)
        fold = self.fold
        self.fold = FOLD_MATCH[fold]
        try:
            self.control_scores.append(super().probabilities(species, inputs))
        finally:
            self.fold = fold
        return held_out

    def compare(self, photo, frame, baseline, names):
        self.fold = photo["treatment_fold"]
        self.control_scores = []
        species = baseline["predicted_species"]
        reproduced = self.diagnose(frame, species)
        observed = (reproduced["state"], reproduced["n_leaves"], reproduced["attempts"], reproduced["status"])
        recorded = (baseline["predicted_treatment"], baseline["usable_leaves"],
                    baseline["leaf_attempts"], baseline["diagnosis_status"])
        if observed != recorded:
            raise ValueError(f'Primary replay mismatch for {photo["source_id"]}: {observed!r} != {recorded!r}')
        control = dict(baseline)
        control["control_treatment_fold"] = FOLD_MATCH[self.fold]
        if not self.control_scores:
            assert reproduced["state"] is None
            return control
        scores = np.concatenate(self.control_scores, axis=0)
        assert len(scores) == baseline["usable_leaves"]
        mean = scores.mean(axis=0)
        state = primary.STATE_ORDER[int(mean.argmax())]
        control.update(predicted_treatment=state, control_probabilities=mean.tolist(),
                       replay_leaf_rgb_sha256=reproduced["leaf_rgb_sha256"])
        date = photo["capture_date"]
        iso_date = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        true_plant = names[photo["species_code"]]
        scenarios = primary.schedule.calendar_scenarios(true_plant, iso_date)
        assert len(scenarios) == len(baseline["calendar"])
        control["calendar"] = [
            {"reference": original["reference"],
             "prediction": primary.schedule.recommend(names[species], state, iso_date, scenario["last_watering_date"])}
            for scenario, original in zip(scenarios, baseline["calendar"])
        ]
        return control


def paired(baseline, control):
    transitions = Counter((primary.joint_match(a), primary.joint_match(b)) for a, b in zip(baseline, control))
    cluster = defaultdict(lambda: [0, 0])
    for a, b in zip(baseline, control):
        n, difference = cluster[a["place"], a["setup_group"]]
        cluster[a["place"], a["setup_group"]] = [n + 1, difference + int(primary.joint_match(b)) - int(primary.joint_match(a))]
    rng = np.random.default_rng(42)
    draws = np.zeros((5000, 2))
    for place in ("L", "B"):
        values = np.asarray([v for (loc, _), v in sorted(cluster.items()) if loc == place])
        if len(values):
            draws += values[rng.integers(len(values), size=(len(draws), len(values)))].sum(axis=1)
    added, lost = transitions[False, True], transitions[True, False]
    return {"photos": len(control), "both_correct": transitions[True, True], "only_control_correct": added,
            "only_heldout_correct": lost, "neither_correct": transitions[False, False],
            "control_minus_heldout": (added - lost) / len(control),
            "paired_setup_bootstrap_95ci_within_locations": np.quantile(draws[:, 1] / draws[:, 0], [.025, .975]).tolist()}


def run():
    primary.cv2.setNumThreads(1)
    lock = primary.read_json(PRIMARY_LOCK)
    summary = primary.read_json(ROOT / "evaluation_summary.json")
    assert lock["test_sha256"] == summary["frozen_test_sha256"] == primary.file_hash(primary.TEST)
    assert summary["predictions_sha256"] == primary.file_hash(PRIMARY_PREDICTIONS)
    photos = [x for x in primary.rows(primary.TEST) if x["outside_training_source"]]
    base = {x["source_id"]: x for x in primary.rows(PRIMARY_PREDICTIONS) if x["outside_training_source"]}
    assert len(photos) == len(base) == 400
    assert {x["source_id"] for x in photos} == base.keys()
    assert sum(x["accepted"] for x in base.values()) == 204
    assert sum(x["predicted_treatment"] is not None for x in base.values()) == 191
    assert sum(primary.joint_match(x) for x in base.values()) == 74
    assets, audit = checked_assets(photos)
    lock_new = {"primary_evaluation_lock_sha256": primary.file_hash(PRIMARY_LOCK),
                "primary_predictions_sha256": summary["predictions_sha256"],
                "frozen_manifest_sha256": lock["test_sha256"], "scope": "400 outside Training Source photographs",
                "primary_gate_threshold": lock["tau"], "fixed_front_end": "reuse primary species and gate outputs, replay frozen leaf detector",
                "matched_training_direction": FOLD_MATCH, "control_models": assets, "control_membership_audit": audit,
                "rule_sha256": lock["rule_sha256"], "harness_sha256": primary.file_hash(Path(__file__))}
    assert primary.file_hash(primary.OLD / "scheduling_reference.py") == lock["rule_sha256"]
    manifest = OUT / "protocol.json"
    if manifest.exists():
        assert primary.read_json(manifest) == lock_new
    else:
        primary.write_json(manifest, lock_new)
    plan = {**lock, "treatment_models": {**lock["treatment_models"], **assets}}
    seen_species = {x["predicted_species"] for x in base.values() if x["accepted"]}
    for key in seen_species:
        assert primary.file_hash(Path(lock["leaf_models"][key]["path"])) == lock["leaf_models"][key]["sha256"]
        for fold in FOLD_MATCH:
            asset = lock["treatment_models"][f"{key}_{fold}"]
            assert primary.file_hash(Path(asset["path"])) == asset["sha256"]
    journal = OUT / "predictions.jsonl"
    complete = list(primary.rows(journal)) if journal.exists() else []
    done = {x["source_id"] for x in complete}
    assert len(done) == len(complete) and done <= base.keys()
    print(primary.encode({"audit": audit, "replayed": len(done), "total": len(photos)}), flush=True)
    route = PairedRoute(plan, lock["tau"])
    with journal.open("a", buffering=1) as handle, ExitStack() as stack:
        reader = primary.ArchiveReader(primary.archive_entries(), stack)
        for photo in sorted(photos, key=lambda x: (x["species_code"], x["place"], x["source_id"])):
            sid = photo["source_id"]
            if sid in done:
                continue
            if (OUT / "pause.request").exists():
                raise SystemExit(75)
            primary.resource_check()
            baseline = base[sid]
            if baseline["accepted"]:
                payload = reader.read(photo["image_archive_id"], photo["image_member"])
                assert hashlib.sha256(payload).hexdigest() == photo["image_sha256"], sid
                result = route.compare(photo, primary.frame_bytes(payload), baseline, lock["names"])
            else:
                result = {**baseline, "control_treatment_fold": FOLD_MATCH[photo["treatment_fold"]]}
            handle.write(primary.encode(result) + "\n")
            complete.append(result)
            if len(complete) % 20 == 0:
                os.fsync(handle.fileno())
                status = {"completed": len(complete), "total": len(photos), "last_class": photo["species_code"]}
                primary.write_json(OUT / "progress.json", status)
                print(primary.encode(status), flush=True)
    assert {x["source_id"] for x in complete} == base.keys()
    baseline = [base[x["source_id"]] for x in complete]
    paired_output = [(a, b) for a,b in zip(baseline,complete) if a["predicted_treatment"] is not None]
    assert len(paired_output) == 191
    old_metrics, new_metrics = primary.aggregate(baseline), primary.aggregate(complete)
    assert old_metrics == summary["outside_ts"]
    for key in ("inputs", "species_correct", "accepted", "usable_leaf", "treatment_output", "calendar_scenarios"):
        assert old_metrics[key] == new_metrics[key], key
    result = {"heldout": old_metrics, "mixed_location": new_metrics,
              "paired_joint_all_inputs": paired(baseline, complete),
              "paired_joint_among_outputs": paired(*zip(*paired_output)), "audit": audit,
              "protocol_sha256": primary.file_hash(manifest), "predictions_sha256": primary.file_hash(journal)}
    primary.write_json(OUT / "summary.json", result)
    print(primary.encode(result), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "inference.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
