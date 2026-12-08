"""Recover validation, fallback, confusion, and epoch evidence from the fixed final run."""

from collections import Counter
import csv
import math
from pathlib import Path

from protocol import BASELINE, HERE, LOCK, ORIGINAL, TAU, frozen_write, primary, rate

OUT = HERE / "reviewer_metrics"
PAIRED = HERE / "paired_control"
SPLIT = primary.POST / "All15_Experiments_20261115"
LABELS = ("underwatered", "normal", "overwatered")
ABSTENTIONS = ("rejected", "no_leaf")


def stored_predictions(folder):
    path = folder / "predictions.jsonl"
    summary = primary.read_json(folder / "summary.json")
    assert primary.file_hash(path) == summary["predictions_sha256"]
    return list(primary.rows(path))


def fixed_workflow():
    base = stored_predictions(BASELINE)
    plus = stored_predictions(PAIRED)
    refs = {r["source_id"]: r for r in primary.rows(primary.TEST)}
    lookup = {r["source_id"]: r for r in plus}
    assert len(base) == len(plus) == len(lookup) == len(refs) == 1800
    assert {r["source_id"] for r in base} == refs.keys() == lookup.keys()
    control = [lookup[row["source_id"]] for row in base]
    for r, other in zip(base, control):
        ref = refs[r["source_id"]]
        for key in ("species_code", "label", "place", "outside_training_source", "setup_group"):
            assert r[key] == other[key] == ref[key], (r["source_id"], key)
        for key in ("score", "accepted", "predicted_species", "usable_leaves", "diagnosis_status",
                    "plant_fallback", "leaf_attempts"):
            assert r.get(key) == other.get(key), (r["source_id"], key)
        assert r["accepted"] == (r["score"] >= TAU)
    return base, control


def cohort_fallbacks(rows):
    routed = [r for r in rows if r["accepted"]]
    thresholds = Counter()
    attempted = 0
    for r in routed:
        attempts = r["leaf_attempts"]
        assert 1 <= len(attempts) <= 3 and [a["threshold"] for a in attempts] == [.18, .15, .10][:len(attempts)]
        attempted += len(attempts) > 1
        valid = next((a for a in reversed(attempts) if a["valid_crop_count"]), None)
        if valid:
            assert r["usable_leaves"] == valid["valid_crop_count"]
            thresholds[valid["threshold"]] += 1
        else:
            assert r["usable_leaves"] == 0 and r["diagnosis_status"] == "no_leaf"
    outputs = [r for r in routed if r["usable_leaves"] > 0]
    counts = {
        "inputs": len(rows), "routed_to_leaf_detection": len(routed), "treatment_outputs": len(outputs),
        "whole_photo_fallback": rate(sum(r["plant_fallback"] for r in rows), len(rows)),
        "species_gate_rejection": rate(len(rows) - len(routed), len(rows)),
        "leaf_confidence_relaxation_attempted": rate(attempted, len(routed)),
        "leaf_crop_selected_at_relaxed_confidence": rate(thresholds[.15] + thresholds[.10], len(routed)),
        "crop_selection_by_leaf_confidence": {f"{key:.2f}": thresholds[key] for key in (.18, .15, .10)},
        "no_usable_leaf": rate(len(routed) - len(outputs), len(routed)),
        "single_leaf": rate(sum(r["usable_leaves"] == 1 for r in outputs), len(outputs)),
        "multiple_leaves": rate(sum(r["usable_leaves"] >= 2 for r in outputs), len(outputs)),
        "total_usable_crops": sum(r["usable_leaves"] for r in outputs),
    }
    assert sum(thresholds.values()) == len(outputs)
    assert sum(counts[key]["count"] for key in ("single_leaf", "multiple_leaves")) == len(outputs)
    return counts


def find_epoch_rows(path):
    with path.open(newline="") as handle:
        rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    assert rows, path
    first = int(rows[0]["epoch"])
    assert first in (0, 1) and [int(r["epoch"]) for r in rows] == list(range(first, first + len(rows))), path
    return rows, first


def yolo_receipt(checkpoint, csv_log, weight_sha256):
    from ultralytics import YOLO

    assert primary.file_hash(checkpoint) == weight_sha256
    log, first = find_epoch_rows(csv_log)
    assert first == 1
    model = YOLO(str(checkpoint))
    saved = model.ckpt["train_metrics"]
    fields = [k for k in saved if k in log[0]]
    assert all(k in fields for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"))
    matching = [r for r in log if all(math.isclose(r[k], saved[k], abs_tol=1e-8, rel_tol=1e-8) for k in fields)]
    assert len(matching) == 1, (checkpoint, len(matching))
    return {
        "epochs_run": len(log), "checkpoint_epoch": int(matching[0]["epoch"]),
        "stage_checkpoint_sha256": weight_sha256, "training_csv_sha256": primary.file_hash(csv_log),
        "selection_criterion": "validation fitness", "imgsz": int(model.ckpt["train_args"]["imgsz"]),
        "validation_at_checkpoint": {k: saved[k] for k in
                                     ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")},
    }


def treatment_receipt(path, weights):
    raw = primary.read_json(path)
    assert raw["model_sha256"] == weights and tuple(raw["class_order"]) == primary.STATE_ORDER
    stages = raw["stages"]
    pairs = stages.items() if isinstance(stages, dict) else ((r["stage"], r) for r in stages)
    result = {}
    for label, item in pairs:
        n = item["epochs_run"]
        best = item.get("best_val_loss_epoch", item.get("best_validation_loss_epoch"))
        assert 1 <= best <= n <= 15
        assert len(item["history"]["val_loss"]) == n
        assert best == min(range(n), key=item["history"]["val_loss"].__getitem__) + 1
        result[label] = {"epochs_run": n, "checkpoint_epoch": best}
    assert set(result) == {"head", "fine"}
    return {"stages": result, "model_sha256": weights, "training_receipt_sha256": primary.file_hash(path)}


def training_details(lock):
    import torch
    torch.set_num_threads(1)

    whole = lock["whole_plant"]
    fit_path = ORIGINAL / "whole_plant_model" / "fit"
    plant = yolo_receipt(Path(whole["path"]), fit_path / "results.csv", whole["sha256"])
    records = list(primary.rows(ORIGINAL / "whole_plant_model" / "development.jsonl"))
    plant["development_photos"] = dict(Counter(row["role"] for row in records))
    assert plant["development_photos"] == {"train": 106, "val": 13}
    assert plant["imgsz"] == 640 and plant["epochs_run"] == 150
    identifier = {}
    for stage in ("head", "fine"):
        folder = ORIGINAL / "species_model" / stage
        log, start = find_epoch_rows(folder / "epochs.csv")
        best = min(log, key=lambda row: row["val_loss"])
        sha = primary.read_json(folder / "completed.json")["best_sha256"]
        assert primary.file_hash(folder / "best.weights.h5") == sha
        identifier[stage] = {"epochs_run": len(log), "checkpoint_epoch": int(best["epoch"]) + 1 - start,
                             "stage_checkpoint_sha256": sha, "training_csv_sha256": primary.file_hash(folder / "epochs.csv"),
                             "selection_criterion": "minimum validation loss"}
    assert primary.file_hash(Path(lock["species"]["path"])) == lock["species"]["sha256"]
    leaves = {}
    for code, asset in sorted(lock["leaf_models"].items()):
        folder = ORIGINAL / "leaf_models" / code
        stage_models = {}
        for stage in ("stage1", "stage2"):
            sha = primary.read_json(folder / f"{stage}_complete.json")["sha256"]
            stage_models[stage] = yolo_receipt(folder / stage / "weights" / "best.pt",
                                              folder / stage / "results.csv", sha)
        assert stage_models["stage2"]["stage_checkpoint_sha256"] == asset["sha256"]
        leaves[code] = stage_models
    holdout = {}
    for name, asset in sorted(lock["treatment_models"].items()):
        assert primary.file_hash(Path(asset["path"])) == asset["sha256"]
        holdout[name] = treatment_receipt(Path(asset["path"]).with_name("completed.json"), asset["sha256"])
    control = primary.read_json(PAIRED / "training_plan.json")
    fixed_models = primary.read_json(PAIRED / "paired_protocol.json")["control_models"]
    before, after = {}, {}
    for name, new in sorted(fixed_models.items()):
        old = control["control_fit_again"].get(name)
        new_path = Path(new["path"])
        assert primary.file_hash(new_path) == new["sha256"]
        after[name] = treatment_receipt(new_path.with_name("completed.json"), new["sha256"])
        if old:
            old_path = Path(old["prior_receipt"])
            assert old["prior_model_sha256"] == primary.file_hash(old_path.with_name("final.keras"))
            before[name] = treatment_receipt(old_path, old["prior_model_sha256"])
        else:
            before[name] = after[name]
    assert len(leaves) == 15 and len(holdout) == len(before) == len(after) == 30
    return {
        "whole_plant_detector": plant, "species_identifier": identifier, "leaf_detectors": leaves,
        "treatment_location_holdout": holdout, "treatment_photo_random_24705": before,
        "treatment_photo_random_1800": after,
    }


def treatment_metrics(rows, key, with_abstention):
    headings = LABELS + ABSTENTIONS if with_abstention else LABELS
    matrix = {label: dict.fromkeys(headings, 0) for label in LABELS}
    for row in rows:
        prediction = row[key]
        if prediction is None:
            assert with_abstention
            prediction = row["diagnosis_status"]
        matrix[row["label"]][prediction] += 1
    results = {}
    for label in LABELS:
        true_positive = matrix[label][label]
        annotated = sum(matrix[label].values())
        predicted = sum(r[label] for r in matrix.values())
        denom = annotated + predicted
        assert denom > 0 and annotated > 0
        results[label] = {"true_positive": true_positive, "reference_count": annotated, "prediction_count": predicted,
                          "precision": true_positive / predicted if predicted else 0.,
                          "recall": true_positive / annotated, "f1": (2 * true_positive) / denom}
    return {
        "truth_labels": list(LABELS), "prediction_labels": list(headings), "rows": len(rows),
        "matrix": [list(matrix[label].values()) for label in LABELS], "by_treatment": results,
        "accuracy": rate(sum(matrix[label][label] for label in LABELS), len(rows)),
        "macro_f1": sum(r["f1"] for r in results.values()) / len(LABELS),
        "overwatered_as_normal": rate(matrix["overwatered"]["normal"], sum(matrix["overwatered"].values())),
    }


def split_results():
    sources = {role: SPLIT / folder / "results" / "all_source_predictions.jsonl"
               for role, folder in (("location_holdout", "02_environment_holdout"), ("photo_random", "03_image_random_control"))}
    general = {role: list(primary.rows(path)) for role, path in sources.items()}
    base = {r["source_id"]: r for r in general["location_holdout"]}
    control = {r["source_id"]: r for r in general["photo_random"]}
    assert len(base) == len(control) == len(general["location_holdout"]) == len(general["photo_random"]) == 24705
    assert base.keys() == control.keys()
    for sid, row in base.items():
        assert all(row[k] == control[sid][k] for k in ("species_code", "group", "place", "label", "leaf_crops"))
    report = {}
    for role, rows in general.items():
        for r in rows:
            assert r["label"] == primary.STATE_ORDER[r["label_index"]]
            assert r["prediction"] == primary.STATE_ORDER[r["prediction_index"]]
        report[role] = {"prediction_sha256": primary.file_hash(sources[role]),
                        "full": treatment_metrics(rows, "prediction", False),
                        "by_species": {code: treatment_metrics([r for r in rows if r["species_code"] == code],
                                                              "prediction", False) for code in primary.CODES}}
    assert report["photo_random"]["full"]["accuracy"]["count"] == 23625
    assert report["location_holdout"]["full"]["accuracy"]["count"] == 9981
    return report


def workflow_results(base, control):
    report = {}
    for role, rows in (("location_holdout", base), ("photo_random", control)):
        output = [r for r in rows if r["predicted_treatment"] is not None]
        external = [r for r in rows if r["outside_training_source"]]
        assert len(output) == 938 and len(external) == 400
        assert all(r["species_code"] == r["predicted_species"] for r in output)
        report[role] = {
            "all_inputs": treatment_metrics(rows, "predicted_treatment", True),
            "all_treatment_outputs": treatment_metrics(output, "predicted_treatment", False),
            "outside_ts_all_inputs": treatment_metrics(external, "predicted_treatment", True),
            "outside_ts_treatment_outputs": treatment_metrics(
                [r for r in external if r["predicted_treatment"] is not None], "predicted_treatment", False),
            "by_species": {code: treatment_metrics([r for r in rows if r["species_code"] == code],
                                                   "predicted_treatment", True) for code in primary.CODES},
        }
    assert report["photo_random"]["all_inputs"]["accuracy"]["count"] == 798
    assert report["location_holdout"]["all_inputs"]["accuracy"]["count"] == 403
    return report


def main():
    OUT.mkdir(exist_ok=True)
    lock = primary.read_json(LOCK)
    assert lock["tau"] == TAU and lock["test_sha256"] == primary.file_hash(primary.TEST)
    base, control = fixed_workflow()
    fallback = {
        "full": cohort_fallbacks(base),
        "outside_ts": cohort_fallbacks([r for r in base if r["outside_training_source"]]),
        "by_species": {code: cohort_fallbacks([r for r in base if r["species_code"] == code])
                       for code in primary.CODES},
        "prediction_sha256": primary.file_hash(BASELINE / "predictions.jsonl"), "species_gate": TAU,
    }
    frozen_write(OUT / "fallbacks.json", fallback)
    confusion = {
        "paired_partition_evaluation_24705": split_results(),
        "paired_pipeline_1800": workflow_results(base, control),
        "abstention_f1_policy": "Species rejection and no usable leaf are reported as separate confusion columns. "
                               "On the all-input denominator, each abstention contributes a reference-class false negative.",
        "test_sha256": lock["test_sha256"],
    }
    frozen_write(OUT / "treatment_f1_and_confusion.json", confusion)
    print("Verified fallback counts and confusion/F1 for both comparisons", flush=True)
    epoch = training_details(lock)
    frozen_write(OUT / "training_epochs.json", epoch)
    frozen_write(OUT / "whole_plant_detector.json", epoch["whole_plant_detector"])
    print(primary.encode(epoch["whole_plant_detector"]), flush=True)


if __name__ == "__main__":
    main()
