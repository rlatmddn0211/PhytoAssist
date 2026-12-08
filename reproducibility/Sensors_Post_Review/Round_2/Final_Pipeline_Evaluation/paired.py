"""Apply the matched treatment checkpoints to the same 1,800 photos and leaf crops."""

from contextlib import ExitStack
import fcntl
import hashlib
import os
from pathlib import Path

from protocol import BASELINE, HERE, LOCK, TAU, frozen_write, primary
from compare_treatment_locations import FOLD_MATCH, PairedRoute, paired

OUT = HERE / "paired_control"


def control_checkpoints(settings):
    plan_path = OUT / "training_plan.json"
    plan = primary.read_json(plan_path)
    assert primary.file_hash(LOCK) == plan["evaluation_protocol_sha256"]
    assert plan["test_sha256"] == settings["test_sha256"]
    assert plan["fold_match"] == FOLD_MATCH
    assets = dict(plan["control_reuse"])
    for name, spec in plan["control_fit_again"].items():
        source_receipt = OUT / "models" / name / "completed.json"
        fit = primary.read_json(source_receipt)
        assert fit["test_sha256"] == settings["test_sha256"] and tuple(fit["class_order"]) == primary.STATE_ORDER
        assert fit["development_sha256"] == spec["development_sha256"]
        assert primary.file_hash(Path(spec["development_path"])) == fit["development_sha256"]
        assert fit["training_plan_sha256"] == primary.file_hash(plan_path)
        assert fit["saved_model_development_prediction_parity"]
        assert fit["train_crop_n"] == plan["membership_audit"][name]["n_train_crops"]
        assert fit["validation_crop_n"] == plan["membership_audit"][name]["n_validation_crops"]
        assets[name] = {"path": fit["path"], "sha256": fit["model_sha256"],
                        "development_receipt_sha256": primary.file_hash(source_receipt)}
    assert set(assets) == {f"{c}_{fold}" for c in primary.CODES for fold in FOLD_MATCH.values()}
    for asset in assets.values():
        assert primary.file_hash(Path(asset["path"])) == asset["sha256"]
    return assets


def run():
    primary.cv2.setNumThreads(1)
    settings = primary.read_json(LOCK)
    assert settings["tau"] == TAU
    summary = primary.read_json(BASELINE / "summary.json")
    assert summary["test_sha256"] == primary.file_hash(primary.TEST) == settings["test_sha256"]
    assert summary["predictions_sha256"] == primary.file_hash(BASELINE / "predictions.jsonl")
    assert summary["threshold"] == TAU
    assert primary.file_hash(primary.OLD / "scheduling_reference.py") == settings["rule_sha256"]
    photos = sorted(primary.rows(primary.TEST), key=lambda p: (p["species_code"], p["place"], p["source_id"]))
    reference = {r["source_id"]: r for r in primary.rows(BASELINE / "predictions.jsonl")}
    assert len(photos) == len(reference) == 1800 and {p["source_id"] for p in photos} == reference.keys()
    assert primary.aggregate(reference.values()) == summary["full"]
    assets = control_checkpoints(settings)
    frozen_write(OUT / "paired_protocol.json", {
        "test_sha256": settings["test_sha256"], "primary_predictions_sha256": summary["predictions_sha256"],
        "evaluation_protocol_sha256": primary.file_hash(LOCK), "training_plan_sha256": primary.file_hash(OUT / "training_plan.json"),
        "paired_code_sha256": primary.file_hash(Path(__file__)), "gate": TAU, "inputs": len(photos),
        "control_models": assets, "matched_training_direction": FOLD_MATCH, "fixed_rule_sha256": settings["rule_sha256"],
        "comparison": "An identical species route and leaf tensor is shared by both treatment classifiers on each photo.",
    })
    plan = {**settings, "treatment_models": {**settings["treatment_models"], **assets}}
    journal = OUT / "predictions.jsonl"
    complete = list(primary.rows(journal)) if journal.exists() else []
    done = {r["source_id"] for r in complete}
    assert len(done) == len(complete) and done <= reference.keys()
    for row in complete:
        old = reference[row["source_id"]]
        assert all(row[key] == old[key] for key in ("score", "accepted", "usable_leaves", "predicted_species", "label"))
    if len(complete) < len(photos):
        route = PairedRoute(plan, TAU)
        with journal.open("a", buffering=1) as handle, ExitStack() as stack:
            reader = primary.ArchiveReader(primary.archive_entries(), stack)
            for photo in photos:
                sid = photo["source_id"]
                if sid in done:
                    continue
                if (HERE / "pause.request").exists():
                    raise SystemExit(75)
                primary.resource_check()
                baseline = reference[sid]
                if baseline["accepted"]:
                    payload = reader.read(photo["image_archive_id"], photo["image_member"])
                    assert hashlib.sha256(payload).hexdigest() == photo["image_sha256"], sid
                    result = route.compare(photo, primary.frame_bytes(payload), baseline, settings["names"])
                else:
                    result = {**baseline, "control_treatment_fold": FOLD_MATCH[photo["treatment_fold"]]}
                handle.write(primary.encode(result) + "\n")
                complete.append(result)
                if len(complete) % 25 == 0 or len(complete) == len(photos):
                    os.fsync(handle.fileno())
                    progress = {"completed": len(complete), "total": len(photos), "last_class": photo["species_code"]}
                    primary.write_json(OUT / "inference_progress.json", progress)
                    print("Paired", primary.encode(progress), flush=True)
    assert len(complete) == 1800 and {r["source_id"] for r in complete} == reference.keys()
    baseline = [reference[r["source_id"]] for r in complete]
    available = [(a, b) for a, b in zip(baseline, complete) if a["predicted_treatment"] is not None]
    old_metrics, control_metrics = primary.aggregate(baseline), primary.aggregate(complete)
    assert old_metrics == summary["full"]
    for key in ("inputs", "species_correct", "accepted", "usable_leaf", "treatment_output", "calendar_scenarios"):
        assert old_metrics[key] == control_metrics[key], key
    result = {"gate": TAU, "location_holdout": old_metrics, "photo_random": control_metrics,
              "paired_joint_all_inputs": paired(baseline, complete),
              "paired_joint_shared_treatment_outputs": paired(*zip(*available)),
              "protocol_sha256": primary.file_hash(OUT / "paired_protocol.json"),
              "predictions_sha256": primary.file_hash(journal)}
    frozen_write(OUT / "summary.json", result)
    print(primary.encode(result), flush=True)


if __name__ == "__main__":
    with (OUT / "inference.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
