"""Calibrate the new route on development data and evaluate the frozen original photographs."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np

from freeze_test import ArchiveReader, CODES, POST, ROOT, archive_entries, encode, file_hash, read_json, rows, write_json
from train_species import resource_check


OLD = POST / "R1_Comment3_E2E_20261112"
CALIBRATION = POST / "R2_OOD_Comparison_15Class_20261114" / "calibration_manifest.json"
TEST = ROOT / "test_manifest.jsonl"
STATE_ORDER = ("normal", "overwatered", "underwatered")

sys.path.insert(0, str(OLD))
import scheduling_reference as schedule

spec = importlib.util.spec_from_file_location("prior_e2e", OLD / "run_e2e.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def validated_asset(receipt, path_key, hash_key):
    card = read_json(receipt)
    assert card["test_manifest_sha256"] == file_hash(TEST), receipt
    model = ROOT / card[path_key]
    assert file_hash(model) == card[hash_key], receipt
    return {"path": str(model), "sha256": card[hash_key]}


def audit_new_development(test_rows):
    test_ids = {row["source_id"] for row in test_rows}
    test_hashes = {row["image_sha256"] for row in test_rows}
    inputs = [("whole_plant_model", "development.jsonl", "development_manifest_sha256", "raw_sha256"),
              ("species_model", "crop_journal.jsonl", "crop_manifest_sha256", "original_sha256")]
    inputs.extend((f"leaf_models/{code}", "development.jsonl", "training_manifest_sha256", "original_sha256")
                  for code in CODES)
    audit = {}
    for directory, filename, receipt_key, hash_key in inputs:
        manifest = ROOT / directory / filename
        receipt = read_json(ROOT / directory / "completed.json")
        assert file_hash(manifest) == receipt[receipt_key]
        development = list(rows(manifest))
        assert not test_ids & {row["source_id"] for row in development}, directory
        assert not test_hashes & {row[hash_key] for row in development}, directory
        role_counts = Counter(row["role"] for row in development)
        assert set(role_counts) == {"train", "val"}
        audit[directory] = {"development_manifest_sha256": receipt[receipt_key], "role_counts": dict(role_counts),
                            "frozen_test_source_id_overlap": 0, "frozen_test_image_hash_overlap": 0}
    return audit


def settings(include_leaves):
    whole = validated_asset(ROOT / "whole_plant_model" / "completed.json", "checkpoint", "checkpoint_sha256")
    species = validated_asset(ROOT / "species_model" / "completed.json", "checkpoint", "checkpoint_sha256")
    class_to_name = {p["species_code"]: p["plant_name"] for p in rows(TEST)}
    frozen = read_json(ROOT / "test_freeze.json")
    assert frozen["manifest_sha256"] == file_hash(TEST)
    plan = {
        "test_sha256": frozen["manifest_sha256"], "whole_plant": whole, "species": species,
        "names": dict(sorted(class_to_name.items())), "inference_device": "cpu",
        "species_order": list(CODES), "state_order": list(STATE_ORDER),
        "plant_imgsz": 640, "species_input": 299, "state_input": 224, "leaf_imgsz": 1280,
        "leaf_conf_sequence": [0.18, 0.15, 0.10], "whole_plant_conf": 0.25,
        "calibration_sha256": file_hash(CALIBRATION),
    }
    if include_leaves:
        plan["leaf_models"] = {
            code: validated_asset(ROOT / "leaf_models" / code / "completed.json", "weights", "weights_sha256")
            for code in CODES
        }
        states = read_json(ROOT / "split_lock.json")["state_models"]
        for rec in states.values():
            assert tuple(rec["class_order"]) == STATE_ORDER
            assert file_hash(POST / rec["checkpoint"]) == rec["sha256"]
        plan["treatment_models"] = {key: {"path": str(POST / rec["checkpoint"]), "sha256": rec["sha256"]}
                                    for key, rec in states.items()}
    return plan


class IndependentRoute(legacy.Pipeline):
    """Apply the existing inference workflow with versioned independent model assets."""

    def __init__(self, protocol, tau):
        import setuptools  # TensorFlow 2.18 compatibility on Python 3.12.
        import tensorflow as tf
        import torch
        from ultralytics import YOLO

        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        torch.set_num_threads(2)
        self.cv2, self.np, self.tf, self.YOLO = cv2, np, tf, YOLO
        self.repo = ROOT
        self.detectors = OrderedDict()
        self.p = {"species_order": protocol["species_order"], "state_order": protocol["state_order"],
                  "species_classifier": {"tau": tau}, "leaf_detector": {"conf_sequence": protocol["leaf_conf_sequence"]}}
        self.det_specs = {"whole_plant": {**protocol["whole_plant"], "stored_overrides": {"imgsz": protocol["plant_imgsz"]}}}
        self.det_specs.update({code: {**rec, "stored_overrides": {"imgsz": protocol["leaf_imgsz"]}}
                               for code, rec in protocol.get("leaf_models", {}).items()})
        self.paths = {"plant_identifier": protocol["species"]["path"],
                      **{key: rec["path"] for key, rec in protocol.get("treatment_models", {}).items()}}
        self.models = OrderedDict()
        self.fold = None

    def detect(self, species, frame, conf):
        output = super().detect(species, frame, conf)
        self.detectors.move_to_end(species)
        while len(self.detectors) > 3:
            self.detectors.pop(next(key for key in self.detectors if key != "whole_plant"))
        return output

    def probabilities(self, species, inputs):
        key = species if species == "plant_identifier" else f"{species}_{self.fold}"
        if key not in self.models:
            self.models[key] = self.tf.keras.models.load_model(self.paths[key], compile=False)
        self.models.move_to_end(key)
        while len(self.models) > 5:
            self.models.pop(next(name for name in self.models if name != "plant_identifier"))
        values = self.models[key](self.tf.convert_to_tensor(inputs, self.tf.float32), training=False).numpy()
        if values.ndim != 2 or not np.isfinite(values).all() or not np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError(f"Invalid classifier output for {key}")
        return values


def frame_bytes(payload):
    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None:
        raise ValueError("An input that passed the frozen source audit could not be decoded")
    return frame


def calibrate():
    plan = settings(False)
    lock = ROOT / "rejection_calibration.json"
    if lock.exists():
        assert read_json(lock)["model_settings"] == plan
        print(encode(read_json(lock)["operating_point"]), flush=True)
        return
    manifest = read_json(CALIBRATION)
    forbidden_hashes = {r["image_sha256"] for r in rows(TEST)}
    forbidden_hashes.update(r["original_sha256"] for r in rows(ROOT / "species_model" / "crop_journal.jsonl"))
    scores = []
    route = IndependentRoute(plan, 0.0)
    for sample in manifest["records"]:
        resource_check()
        path = POST.parent / sample["image_path"]
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != sample["sha256"] or sha in forbidden_hashes:
            raise ValueError(f"Calibration source changed or is shared with the test/development photos: {sample['id']}")
        identification = route.identify(frame_bytes(data))
        scores.append({"id": sample["id"], "group": sample["group"], "source_sha256": sha,
                       "score": identification["max_softmax"]})
    negatives = sorted((r["score"] for r in scores if r["group"] == "nontarget"), reverse=True)
    positives = [r["score"] for r in scores if r["group"] == "target"]
    tolerated = (3 * len(negatives) - 1) // 100
    tau = float(np.nextafter(np.float64(negatives[tolerated]), np.inf))
    accepted_negative = sum(score >= tau for score in negatives)
    assert accepted_negative / len(negatives) < 0.03
    operating = {"tau": tau, "target_n": len(positives), "nontarget_n": len(negatives),
                 "accepted_targets": sum(score >= tau for score in positives), "accepted_nontargets": accepted_negative}
    write_json(lock, {"model_settings": plan, "operating_point": operating, "scores": scores})
    print(encode(operating), flush=True)


def evaluate_photo(photo, image, route, names):
    route.fold = photo["treatment_fold"]
    identity = route.identify(image)
    prediction = identity["species"]
    output = {k: photo[k] for k in ("source_id", "species_code", "setup_group", "label", "place", "outside_training_source",
                                    "prior_leaf_detector_test", "treatment_fold")}
    output.update(predicted_species=prediction, score=identity["max_softmax"], accepted=identity["accepted"],
                  plant_fallback=identity["full_image_fallback"], usable_leaves=0, predicted_treatment=None,
                  diagnosis_status="rejected")
    if identity["accepted"]:
        diagnosis = route.diagnose(image, prediction)
        output.update(usable_leaves=diagnosis["n_leaves"], predicted_treatment=diagnosis["state"],
                      diagnosis_status=diagnosis["status"], leaf_attempts=diagnosis["attempts"])
    date = photo["capture_date"]
    iso_date = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
    true_plant = names[photo["species_code"]]
    results = []
    for scenario in schedule.calendar_scenarios(true_plant, iso_date):
        history = scenario["last_watering_date"]
        ref = schedule.recommend(true_plant, photo["label"], iso_date, history)
        state = output["predicted_treatment"]
        pred = schedule.recommend(names[prediction], state, iso_date, history) if state is not None else None
        results.append({"reference": ref, "prediction": pred})
    output["calendar"] = results
    return output


def joint_match(row):
    return row["predicted_species"] == row["species_code"] and row["predicted_treatment"] == row["label"]


def aggregate(records):
    counts = Counter()
    groups = defaultdict(lambda: [0, 0])
    for row in records:
        counts["inputs"] += 1
        counts["outside_ts"] += row["outside_training_source"]
        counts["plant_fallback"] += row["plant_fallback"]
        counts["species_correct"] += row["predicted_species"] == row["species_code"]
        counts["accepted"] += row["accepted"]
        counts["usable_leaf"] += row["usable_leaves"] > 0
        counts["treatment_output"] += row["predicted_treatment"] is not None
        counts["joint_match"] += joint_match(row)
        counts["calendar_scenarios"] += len(row["calendar"])
        for outcome in row["calendar"]:
            expected, candidate = outcome["reference"], outcome["prediction"]
            action = candidate is not None and expected["action"] == candidate["action"]
            day = candidate is not None and expected["next_date"] == candidate["next_date"]
            counts["calendar_action_match"] += action
            counts["calendar_date_match"] += day
            counts["calendar_action_and_date_match"] += action and day
        groups[row["place"], row["setup_group"]][0] += 1
        groups[row["place"], row["setup_group"]][1] += joint_match(row)
    random = np.random.default_rng(42)
    replicates = np.zeros((5000, 2))
    for place in ("L", "B"):
        values = np.array([total for (setting, _), total in sorted(groups.items()) if setting == place])
        if len(values):
            replicates += values[random.integers(len(values), size=(len(replicates), len(values)))].sum(axis=1)
    ci = np.quantile(replicates[:, 1] / replicates[:, 0], [0.025, 0.975]).tolist()
    return {**dict(counts), "n_setups": len(groups), "joint_rate": counts["joint_match"] / counts["inputs"],
            "joint_ci95_within_observed_locations": ci}


def evaluate():
    threshold_run = read_json(ROOT / "rejection_calibration.json")
    assert threshold_run["model_settings"] == settings(False)
    plan = settings(True)
    test = list(rows(TEST))
    write_json(ROOT / "evaluation_development_audit.json", audit_new_development(test))
    plan.update(tau=threshold_run["operating_point"]["tau"], rule_sha256=file_hash(OLD / "scheduling_reference.py"),
                evaluator_sha256=file_hash(Path(__file__)), calibration_receipt_sha256=file_hash(ROOT / "rejection_calibration.json"))
    lock = ROOT / "evaluation_lock.json"
    if lock.exists():
        assert read_json(lock) == plan, "Frozen evaluation settings changed"
    else:
        write_json(lock, plan)
    known = {p["source_id"] for p in test}
    journal = ROOT / "predictions.jsonl"
    complete = list(rows(journal)) if journal.exists() else []
    done = {r["source_id"] for r in complete}
    assert done <= known and len(done) == len(complete)
    route = IndependentRoute(plan, plan["tau"])
    with journal.open("a", buffering=1) as handle:
        for code in CODES:
            with ExitStack() as stack:
                reader = ArchiveReader(archive_entries(), stack)
                for photo in test:
                    if photo["species_code"] != code or photo["source_id"] in done:
                        continue
                    resource_check()
                    payload = reader.read(photo["image_archive_id"], photo["image_member"])
                    assert hashlib.sha256(payload).hexdigest() == photo["image_sha256"], photo["source_id"]
                    result = evaluate_photo(photo, frame_bytes(payload), route, plan["names"])
                    handle.write(encode(result) + "\n")
                    complete.append(result)
            print(encode({"evaluated": len(complete), "frozen": len(test), "last_class": code}), flush=True)
    assert len(complete) == len(test) and {r["source_id"] for r in complete} == known
    subsets = {"full": complete, "outside_ts": [r for r in complete if r["outside_training_source"]],
               "reserved_inside_ts": [r for r in complete if not r["outside_training_source"]]}
    summary = {key: aggregate(records) for key, records in subsets.items()}
    summary["by_species"] = {code: aggregate([r for r in complete if r["species_code"] == code]) for code in CODES}
    summary["by_place"] = {place: aggregate([r for r in complete if r["place"] == place]) for place in ("B", "L")}
    summary["by_treatment"] = {label: aggregate([r for r in complete if r["label"] == label]) for label in STATE_ORDER}
    summary["treatment_confusion_counts"] = {
        label: dict(Counter(r["predicted_treatment"] or "no_output" for r in complete if r["label"] == label))
        for label in STATE_ORDER
    }
    summary["predictions_sha256"] = file_hash(journal)
    summary["frozen_test_sha256"] = plan["test_sha256"]
    write_json(ROOT / "evaluation_summary.json", summary)
    print(encode({key: summary[key] for key in subsets}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    args = parser.parse_args()
    with (ROOT / "inference.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cv2.setNumThreads(1)
        if args.stage == "calibrate":
            calibrate()
        else:
            evaluate()


if __name__ == "__main__":
    main()
