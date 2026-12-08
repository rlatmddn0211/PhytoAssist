"""Compare probability averaging with the largest unpadded leaf on fixed workflow inputs."""

from contextlib import ExitStack
import fcntl
import hashlib
import os
from pathlib import Path

from protocol import BASELINE, HERE, LOCK, TAU, frozen_write, primary, rate
from compare_treatment_locations import paired

OUT = HERE / "reviewer_metrics" / "soft_voting"
PAIRED = HERE / "paired_control"


def largest_index(boxes):
    def area(box):
        left, top, right, bottom = box["xyxy"]
        return (right - left) * (bottom - top)

    return max(range(len(boxes)), key=lambda i: area(boxes[i]))


def check_sources(lock):
    original_path = BASELINE / "predictions.jsonl"
    paired_path = PAIRED / "predictions.jsonl"
    result = primary.read_json(BASELINE / "summary.json")
    control_result = primary.read_json(PAIRED / "summary.json")
    assert primary.file_hash(original_path) == result["predictions_sha256"]
    assert primary.file_hash(paired_path) == control_result["predictions_sha256"]
    assert result["test_sha256"] == lock["test_sha256"] == primary.file_hash(primary.TEST)
    assert result["threshold"] == control_result["gate"] == lock["tau"] == TAU
    refs = list(primary.rows(primary.TEST))
    reference = {r["source_id"]: r for r in refs}
    base = {r["source_id"]: r for r in primary.rows(original_path)}
    control = {r["source_id"]: r for r in primary.rows(paired_path)}
    assert len(base) == len(control) == len(refs) == len(reference) == 1800
    assert base.keys() == control.keys() == reference.keys()
    photos = []
    for ref in refs:
        sid = ref["source_id"]
        source, other = base[sid], control[sid]
        assert all(source[key] == other[key] for key in
                   ("predicted_species", "accepted", "usable_leaves", "score", "leaf_attempts", "diagnosis_status")
                   if key in source)
        assert source["accepted"] == (source["score"] >= TAU)
        if source["usable_leaves"] >= 2:
            assert source["accepted"] and source["predicted_species"] == ref["species_code"]
            assert len(other["replay_leaf_rgb_sha256"]) == source["usable_leaves"]
            photos.append(ref)
    assert len(photos) == 880
    assert sum(r["usable_leaves"] == 1 for r in base.values()) == 58
    frozen_write(OUT / "protocol.json", {
        "evaluation_protocol_sha256": primary.file_hash(LOCK),
        "implementation_sha256": primary.file_hash(Path(__file__)),
        "test_sha256": lock["test_sha256"], "location_holdout_predictions_sha256": result["predictions_sha256"],
        "previous_crop_replay_sha256": control_result["predictions_sha256"], "species_gate": TAU,
        "input_photographs": 1800, "treatment_outputs": 938, "eligible_multiple_crops": 880,
        "classifier": "frozen opposite-location treatment classifiers",
        "comparison": "Mean class probabilities versus a single largest valid detection by unpadded area",
        "tie_break": "first detection in the original inference order",
    })
    return base, control, photos


def replay(lock, base, control, photos):
    journal = OUT / "predictions.jsonl"
    done = {r["source_id"]: r for r in primary.rows(journal)} if journal.exists() else {}
    assert done.keys() <= {x["source_id"] for x in photos}
    assert all(done[sid]["voting_treatment"] == base[sid]["predicted_treatment"]
               and done[sid]["crop_hashes"] == control[sid]["replay_leaf_rgb_sha256"] for sid in done)
    if len(done) == len(photos):
        return done
    for key in ("leaf_models", "treatment_models"):
        for asset in lock[key].values():
            assert primary.file_hash(Path(asset["path"])) == asset["sha256"]
    primary.cv2.setNumThreads(1)
    route = primary.IndependentRoute(lock, TAU)
    print(f"Soft voting replay {len(done)}/{len(photos)}", flush=True)
    with ExitStack() as stack, journal.open("a", buffering=1) as handle:
        reader = primary.ArchiveReader(primary.archive_entries(), stack)
        for photo in sorted(photos, key=lambda r: (r["species_code"], r["place"], r["source_id"])):
            sid = photo["source_id"]
            if sid in done:
                continue
            if (HERE / "pause.request").exists():
                raise SystemExit(75)
            primary.resource_check()
            raw = reader.read(photo["image_archive_id"], photo["image_member"])
            assert hashlib.sha256(raw).hexdigest() == photo["image_sha256"], sid
            old = base[sid]
            route.fold = photo["treatment_fold"]
            prediction = route.diagnose(primary.frame_bytes(raw), old["predicted_species"])
            assert prediction["status"] == old["diagnosis_status"] == "ok", sid
            assert prediction["n_leaves"] == old["usable_leaves"], sid
            assert prediction["attempts"] == old["leaf_attempts"], sid
            assert prediction["state"] == old["predicted_treatment"], sid
            assert prediction["leaf_rgb_sha256"] == control[sid]["replay_leaf_rgb_sha256"], sid
            chosen = largest_index(prediction["leaf_boxes"])
            probabilities = prediction["leaf_probabilities"][chosen]
            label = primary.STATE_ORDER[max(range(len(probabilities)), key=probabilities.__getitem__)]
            row = {"source_id": sid, "setup_group": photo["setup_group"], "place": photo["place"],
                   "species_code": photo["species_code"], "treatment_label": photo["label"],
                   "usable_crops": prediction["n_leaves"], "crop_hashes": prediction["leaf_rgb_sha256"],
                   "largest_crop_index": chosen, "largest_crop_unpadded_xyxy": prediction["leaf_boxes"][chosen]["xyxy"],
                   "largest_crop_scores": probabilities, "voting_scores": prediction["state_probabilities"],
                   "largest_crop_treatment": label, "voting_treatment": prediction["state"]}
            handle.write(primary.encode(row) + "\n")
            done[sid] = row
            if len(done) % 25 == 0 or len(done) == len(photos):
                os.fsync(handle.fileno())
                progress = {"checked": len(done), "total": len(photos), "last_species": photo["species_code"]}
                primary.write_json(OUT / "progress.json", progress)
                print("Soft voting", primary.encode(progress), flush=True)
    assert len(done) == len(photos)
    return done


def summary(base, replays):
    joint = primary.joint_match
    scopes = {
        "multiple_crops": [r for r in base.values() if r["usable_leaves"] >= 2],
        "all_treatment_outputs": [r for r in base.values() if r["predicted_treatment"] is not None],
        "all_inputs": list(base.values()),
    }
    output = {}
    for name, voting in scopes.items():
        largest = [
            {**r, "predicted_treatment": replays[r["source_id"]]["largest_crop_treatment"]}
            if r["source_id"] in replays else r
            for r in voting
        ]
        stats = paired(largest, voting)
        output[name] = {
            "voting": rate(sum(joint(r) for r in voting), len(voting)),
            "largest_crop": rate(sum(joint(r) for r in largest), len(voting)),
            "voting_minus_largest": stats["control_minus_heldout"],
            "difference_setup_bootstrap_95ci": stats["paired_setup_bootstrap_95ci_within_locations"],
            "voting_only_correct": stats["only_control_correct"],
            "largest_only_correct": stats["only_heldout_correct"],
            "both_correct": stats["both_correct"], "neither_correct": stats["neither_correct"],
        }
    assert output["all_inputs"]["voting"]["count"] == 403
    output.update(protocol_sha256=primary.file_hash(OUT / "protocol.json"),
                  predictions_sha256=primary.file_hash(OUT / "predictions.jsonl"))
    frozen_write(OUT / "summary.json", output)
    print(primary.encode(output), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = primary.read_json(LOCK)
        baseline, match, cohort = check_sources(settings)
        summary(baseline, replay(settings, baseline, match, cohort))
