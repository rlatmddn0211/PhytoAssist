"""Read the archived split memberships and verify the prepared E4 inputs."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
POST = HERE.parent
BASELINE = POST / "All15_Experiments_20261115"
LEGACY = POST / "R1_Comment1_SixClass_LOEO_20261112"
PYTHON = LEGACY / ".venv/bin/python"
INITIAL_WEIGHTS = LEGACY / ".cache/keras/models/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5"
sys.path.insert(0, str(BASELINE / "scripts"))
sys.path.insert(0, str(LEGACY / "scripts"))
from classification_inputs import CODES, DATA, FOLDS, LABELS, STAGES, assert_frozen, model_location, select, sources_and_crops
from shared import read_rows, sha, stamp, write

SOURCE_FIELDS = ("source_id", "species_code", "plant_name", "group", "place", "date", "view", "label", "label_index")
SUMMARY_COUNT = {"selected": 24729, "scorable": 24705, "crops": 49323, "setups": 90}


def read_json(path):
    return json.loads(path.read_text())


def ids_digest(rows, key):
    return hashlib.sha256("\n".join(row[key] for row in rows).encode()).hexdigest()


@lru_cache(maxsize=2)
def dataset(protocol):
    return sources_and_crops(protocol)


def reference_path(protocol, filename):
    return BASELINE / STAGES[protocol] / "results" / filename


def split_members(protocol, code, direction):
    sources, crops = dataset(protocol)
    partitions = {role: select(crops, protocol, code, direction, role) for role in ("train", "validation", "test")}
    photos = {role: select(sources, protocol, code, direction, role) for role in partitions}
    prior_path = model_location(protocol, code, direction) / "completed.json"
    prior = read_json(prior_path)
    assert prior["status"] == "complete" and prior["seed"] == 42 and prior["class_order"] == LABELS
    for role in ("train", "validation"):
        current = {row["crop_id"]: row for row in partitions[role]}
        recorded = prior[f"{role}_crop_ids"]
        assert set(recorded) == current.keys() and len(recorded) == len(current), (protocol, code, direction, role)
        # Retain the training and validation ordering used by the unadjusted fit.
        partitions[role] = [current[identifier] for identifier in recorded]
    source_sets = {role: {row["source_id"] for row in batch} for role, batch in photos.items()}
    assert sum(map(len, source_sets.values())) == len(set.union(*source_sets.values()))
    if protocol == "holdout":
        development = {row["group"] for role in ("train", "validation") for row in photos[role]}
        assert not development.intersection(row["group"] for row in photos["test"])
    counts = Counter(row["label_index"] for row in partitions["train"])
    assert set(counts) == set(range(len(LABELS)))
    weights = {str(index): len(partitions["train"]) / (len(LABELS) * count) for index, count in sorted(counts.items())}
    assert weights == prior["class_weight"], (protocol, code, direction)
    fingerprint = {
        "protocol": protocol, "species_code": code, "direction": direction,
        "baseline_fit_sha256": sha(prior_path), "class_weights": weights,
        "partitions": {
            role: {
                "photos": len(photos[role]), "crops": len(partitions[role]),
                "photo_id_sha256": ids_digest(photos[role], "source_id"),
                "ordered_crop_id_sha256": ids_digest(partitions[role], "crop_id"),
            } for role in partitions
        },
    }
    return partitions, photos, fingerprint


def verify_folds():
    designs = []
    for protocol in STAGES:
        assert_frozen(protocol)
        sources, crops = dataset(protocol)
        assert len(sources) == SUMMARY_COUNT["selected"] and len(crops) == SUMMARY_COUNT["crops"]
        assert len({row["source_id"] for row in sources}) == len(sources)
        assert len({row["crop_id"] for row in crops}) == len(crops)
        source_by_fold = defaultdict(set)
        crop_by_fold = defaultdict(set)
        for row in read_rows(reference_path(protocol, "all_source_predictions.jsonl")):
            source_by_fold[(row["species_code"], row["fold"])].add(row["source_id"])
        for row in read_rows(reference_path(protocol, "all_crop_predictions.jsonl")):
            crop_by_fold[(row["species_code"], row["fold"])].add(row["crop_id"])
        assert len(source_by_fold) == len(crop_by_fold) == 30
        for code in CODES:
            for direction in FOLDS[protocol]:
                splits, _, info = split_members(protocol, code, direction)
                assert {r["source_id"] for r in splits["test"]} == source_by_fold[(code, direction)]
                assert {r["crop_id"] for r in splits["test"]} == crop_by_fold[(code, direction)]
                designs.append(info)
    return designs


def verify_crop_files():
    _, crops = dataset("holdout")

    def verify(row):
        path = Path(row["crop_path"])
        assert sha(path) == row["crop_png_sha256"], f"Prepared crop hash mismatch: {path}"
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as workers:
        size = sum(workers.map(verify, crops))
    return {"verified_crop_files": len(crops), "verified_crop_bytes": size}


def fixed_input_hashes():
    files = [
        INITIAL_WEIGHTS, LEGACY / "scripts/common.py", LEGACY / "scripts/evaluate_all.py",
        DATA / "manifests/prepared_sources.jsonl", DATA / "manifests/crops.jsonl",
        DATA / "protocol.json", BASELINE / STAGES["random"] / "assignments.jsonl",
        BASELINE / STAGES["random"] / "results/comparison.json",
    ]
    for protocol in STAGES:
        files.append(BASELINE / STAGES[protocol] / "run_lock.json")
        files.extend(reference_path(protocol, name) for name in (
            "all_source_predictions.jsonl", "all_crop_predictions.jsonl", "summary.json",
        ))
    return {str(path.relative_to(POST)): sha(path) for path in files}
