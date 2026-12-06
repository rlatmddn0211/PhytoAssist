"""Repeat the frozen workflow's Boston-fern leaf route with the revision detector."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from hashlib import sha256
from importlib import metadata
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
POST = ROOT.parent
SUITE = POST / "All15_Experiments_20261115"
OLD = SUITE / "01_e2e"
LEGACY = POST / "R1_Comment3_E2E_20261112"
REVISION = POST / "R2_Boston_Resolution_20261116"
MANIFEST = POST / "R1_Comment1_All15_Data_20261115/e2e/evaluation_manifest.jsonl"
OUT = ROOT / "results"
BOSTON = "보스턴고사리"

sys.path.insert(0, str(SUITE / "scripts"))
sys.path.insert(0, str(LEGACY))
from shared import read_rows, sha, stamp, write
from scheduling_reference import recommend

spec = spec_from_file_location("original_workflow", LEGACY / "run_e2e.py")
workflow = module_from_spec(spec)
spec.loader.exec_module(workflow)


def load(path):
    return json.loads(path.read_text())


def write_rows(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def routes_to_boston(row):
    ident = row["identification"] or {}
    return ident.get("accepted") and ident.get("species") == BOSTON


def overlap_by_split(photos):
    overlap = {}
    for split in ("train", "val"):
        development = read_rows(REVISION / f"manifests/{split}.jsonl")
        ids = {r["source_id"] for r in development}
        fingerprints = {(r["image_bytes"], r["image_zip_crc"]) for r in development}
        by_id = {r["source_id"] for r in photos if r["source_id"] in ids}
        by_file = {
            r["source_id"] for r in photos
            if (r["source_bytes"], r["source_zip_crc"]) in fingerprints
        }
        assert by_id == by_file
        overlap[split] = sorted(by_id)
    assert set(overlap["train"]).isdisjoint(overlap["val"])
    return overlap


def evaluate_photo(row, source, pipeline, archive, checkpoint_sha):
    started = time.monotonic()
    info = archive.getinfo(source["image_member"])
    assert info.CRC == source["source_zip_crc"] and info.file_size == source["source_bytes"]
    raw = archive.read(info)
    assert sha256(raw).hexdigest() == row["source_sha256"], row["source_id"]
    cv, np = pipeline.cv2, pipeline.np
    frame = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    assert frame is not None and list(frame.shape) == row["original_shape"]
    diagnosis = pipeline.diagnose(frame, BOSTON)
    result = deepcopy(row)
    if routes_to_boston(row):
        result["diagnosis"] = diagnosis
        state = diagnosis["state"]
        result["status"] = "complete" if state else "no_leaf"
        for case in result["calendar"]:
            case["prediction"] = recommend(BOSTON, state, case["capture_date"],
                                           case["last_watering_date"]) if state else None
    if row["true_species"] == BOSTON:
        result["oracle_species_diagnosis"] = diagnosis
    result["boston_revision_sha256"] = checkpoint_sha
    result["elapsed_seconds_including_oracle"] = time.monotonic() - started
    return result


def voting_comparison(rows, states):
    counts = Counter()
    for row in rows:
        diag = row["diagnosis"]
        if row["status"] != "complete" or diag["n_leaves"] < 2:
            continue
        def unpadded_area(index):
            x1, y1, x2, y2 = diag["leaf_boxes"][index]["xyxy"]
            return (x2 - x1) * (y2 - y1)
        index = max(range(diag["n_leaves"]), key=unpadded_area)
        probabilities = diag["leaf_probabilities"][index]
        state = states[max(range(len(states)), key=probabilities.__getitem__)]
        vote_ok = diag["state"] == row["true_state"]
        single_ok = state == row["true_state"]
        counts[vote_ok, single_ok] += 1
    return {
        "photos": sum(counts.values()), "voting_correct": counts[True, True] + counts[True, False],
        "largest_crop_correct": counts[True, True] + counts[False, True],
        "voting_only": counts[True, False], "largest_crop_only": counts[False, True],
        "both_correct": counts[True, True], "both_wrong": counts[False, False],
    }


def main():
    OUT.mkdir(exist_ok=True)
    lock = (ROOT / "process.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original_protocol = load(OLD / "protocol.json")
    baseline_meta = load(OLD / "metadata.json")
    assert baseline_meta["complete"]
    assert sha(OLD / "predictions.jsonl") == baseline_meta["predictions_sha256"]
    assert sha(MANIFEST) == original_protocol["manifest_sha256"] == baseline_meta["manifest_sha256"]
    assert sha(OLD / "protocol.json") == baseline_meta["protocol_sha256"]
    assert sha(LEGACY / "scheduling_reference.py") == original_protocol["rule_source_hashes"]["implementation"]
    runtime = {package: metadata.version(package) for package in baseline_meta["packages"]}
    assert runtime == baseline_meta["packages"], (runtime, baseline_meta["packages"])
    sources = read_rows(MANIFEST)
    baseline = read_rows(OLD / "predictions.jsonl")
    assert len(sources) == len(baseline) == 1572
    assert [r["source_id"] for r in sources] == [r["source_id"] for r in baseline]
    pairs = [(r, s) for r, s in zip(baseline, sources)
             if r["true_species"] == BOSTON or routes_to_boston(r)]
    assert len(pairs) == 112
    assert sum(bool(routes_to_boston(r)) for r, _ in pairs) == 108
    overlap = overlap_by_split([s for _, s in pairs])
    model = REVISION / "runs/stage2_1280/weights/best.pt"
    model_sha = sha(model)
    revision = load(REVISION / "summary.json")["comparisons"][0]
    assert model_sha == revision["model_sha256"] and revision["inference_size"] == 1280

    audit_file = LEGACY / "evidence/runtime_asset_audit.json"
    assert sha(audit_file) == original_protocol["model_asset_audit_sha256"]
    audit = load(audit_file)
    detector = next(r for r in audit["detectors"] if r["name"] == BOSTON)
    detector.update(path=str(model), sha256=model_sha)
    detector["stored_overrides"]["imgsz"] = 1280
    classifier = next(r for r in audit["saved_models"] if r["name"] == BOSTON)
    for relative, expected in classifier["file_sha256"].items():
        assert sha(LEGACY / "repository" / classifier["path"] / relative) == expected

    protocol = deepcopy(original_protocol)
    protocol["name"] = "Fixed 15-class end-to-end cohort with the 1280 px revision Boston fern detector"
    protocol["model_policy"] = "Original plant detection, species classification, state classification and calendar rule. Update the Boston fern leaf detector to the 1280 px revision checkpoint, with other leaf detectors retained."
    protocol["leaf_detector"]["imgsz"] = "1280 px for all 15 classes"
    protocol["boston_replacement"] = {"checkpoint": str(model.relative_to(POST)), "sha256": model_sha,
        "photos": len(pairs), "accepted_routed_photos": 108, "development_overlap": overlap}
    protocol["independence"] = ("Integration evaluation of the fixed AI Hub cohort. "
        f'{len(overlap["train"])} Boston fern inputs appeared in the updated detector training split and '
        f'{len(overlap["val"])} appeared in its checkpoint-selection split.')
    write(OUT / "protocol.json", protocol)
    record_dir = OUT / "records"
    record_dir.mkdir(exist_ok=True)
    recalculated = {}
    with ExitStack() as stack:
        archives = {}
        pipeline = None
        for i, (row, source) in enumerate(pairs, start=1):
            source_id = row["source_id"]
            path = record_dir / f"{source_id}.json"
            if path.exists():
                result = load(path)
                assert result["source_sha256"] == row["source_sha256"]
                assert result["identification"] == row["identification"]
                assert result["boston_revision_sha256"] == model_sha
            else:
                archive_path = source["image_archive"]
                if archive_path not in archives:
                    archives[archive_path] = stack.enter_context(ZipFile(archive_path))
                if pipeline is None:
                    pipeline = workflow.Pipeline(protocol, audit)
                result = evaluate_photo(row, source, pipeline, archives[archive_path], model_sha)
                write(path, result)
            recalculated[source_id] = result
            if i == 1 or i % 8 == 0 or i == len(pairs):
                print(f"Boston fern: {i}/{len(pairs)}", flush=True)
            write(ROOT / "progress.json", {"state": "evaluating", "completed": i, "total": len(pairs), "updated_utc": stamp()})
    rows = [recalculated.get(r["source_id"], r) for r in baseline]
    assert sum(r != old for r, old in zip(rows, baseline)) == 112
    assert all(r["identification"] == old["identification"] for r, old in zip(rows, baseline))
    write_rows(OUT / "predictions.jsonl", rows)
    write(OUT / "metadata.json", {"complete": True, "n_records": len(rows), "finished_utc": stamp(),
        "original_predictions_sha256": baseline_meta["predictions_sha256"], "runtime": runtime,
        "predictions_sha256": sha(OUT / "predictions.jsonl"), "protocol_sha256": sha(OUT / "protocol.json"),
        "manifest_sha256": sha(MANIFEST), "revision_weights_sha256": model_sha})

    import summarize_e2e
    summarize_e2e.BASE = MANIFEST.parent
    sys.argv = [str(Path(summarize_e2e.__file__)), str(OUT)]
    summarize_e2e.main()
    summary = load(OUT / "summary.json")
    summary["uncertainty"]["interpretation"] = (
        "Descriptive intervals conditional on the fitted models, repeated observations and "
        "label mapping in this fixed cohort."
    )
    write(OUT / "summary.json", summary)
    verification = load(OUT / "verification.json")
    verification["summary_sha256"] = sha(OUT / "summary.json")
    write(OUT / "verification.json", verification)
    prior_votes = voting_comparison(baseline, protocol["state_order"])
    assert (prior_votes["photos"], prior_votes["voting_correct"], prior_votes["largest_crop_correct"]) == (1416, 1330, 1320)
    new_votes = voting_comparison(rows, protocol["state_order"])
    excluded = set(overlap["train"]) | set(overlap["val"])
    source_key = "source_id"
    aggregate = summarize_e2e.aggregate
    before_subset = [r for r in baseline if r[source_key] not in excluded]
    after_subset = [r for r in rows if r[source_key] not in excluded]
    assert len(before_subset) == len(after_subset) == len(rows) - len(excluded)
    write(OUT / "comparison.json", {"boston_photographs": len(pairs), "baseline_voting": prior_votes,
        "voting": new_votes, "updated_detector_development_overlap": overlap,
        "development_overlap_excluded": {"photos": len(after_subset), "baseline": aggregate(before_subset),
            "revision": aggregate(after_subset)}})
    write(ROOT / "progress.json", {"state": "complete", "completed": 112, "total": 112, "updated_utc": stamp()})
    print("Verified 1,572 outputs and both voting methods.", flush=True)


if __name__ == "__main__":
    main()
