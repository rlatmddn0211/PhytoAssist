"""Freeze independent original photographs without extracting image files."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from zipfile import ZipFile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
POST = ROOT.parent.parent
SUITE = POST / "All15_Experiments_20261115"
CATALOG = POST / "All15_Data_Preparation_20261115" / "dataset"
INVENTORY = POST / "Reviewer1_Comments1_3_DataAudit_20261112" / "dataset_inventory.sqlite"
PRIOR_TEST = POST / "R2_Boston_E2E_1280_20261126" / "results" / "predictions.jsonl"
LEAF_TEST = SUITE / "04_leaf_detector_test" / "manifest.jsonl"
SIX = POST / "R1_Comment1_SixClass_LOEO_20261112"
ALL = POST / "R1_Comment1_All15_Data_20261115"
PLAN = ROOT.parent / "R2_Independent_E2E_Experimental_Design_KO.md"
SALT = "sensors-4698023-r2-v1"
TARGET_PER_CELL = 20
LABELS = {"1": "underwatered", "2": "normal", "3": "overwatered"}
LABEL_ORDER = ("normal", "overwatered", "underwatered")
CODES = tuple(f"{i:02}" for i in range(1, 16))
PLACES = ("L", "B")
MODEL_SOURCES = (
    (SIX / "models", SIX / "manifests", SIX / "run_lock.json"),
    (SUITE / "02_environment_holdout" / "models", ALL / "manifests", SUITE / "02_environment_holdout" / "run_lock.json"),
)


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write_text_atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def write_json(path, value):
    write_text_atomic(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def relative(path):
    return str(path.relative_to(POST))


def photo_fingerprint(row):
    return row["image_bytes"], row["image_zip_crc"]


def state_development_membership():
    source_ids = set()
    fingerprints = set()
    hashes = set()
    receipts = {}
    for model_dir, manifest_dir, lock in MODEL_SOURCES:
        input_lock = read_json(lock)
        version = file_hash(lock)
        crop_path = manifest_dir / "crops.jsonl"
        source_path = manifest_dir / "prepared_sources.jsonl"
        if "crop_manifest_sha256" in input_lock:
            assert file_hash(crop_path) == input_lock["crop_manifest_sha256"]
        else:
            assert file_hash(crop_path) == input_lock["input_hashes"]["manifests/crops.jsonl"]
            assert file_hash(source_path) == input_lock["input_hashes"]["manifests/prepared_sources.jsonl"]
        crop_parent = {row["crop_id"]: row["source_id"] for row in rows(crop_path)}
        photos = {row["source_id"]: row for row in rows(source_path)}
        for path in sorted(model_dir.glob("*/completed.json")):
            receipt = read_json(path)
            model_path = path.with_name("final.keras")
            name = receipt["name"]
            assert name not in receipts
            training = {crop_parent[crop] for crop in receipt["train_crop_ids"]}
            validation = {crop_parent[crop] for crop in receipt["validation_crop_ids"]}
            train_place = receipt["fold"].split("_to_")[0]
            assert not training & validation
            assert receipt["run_lock_sha256"] == version
            assert receipt["model_sha256"] == file_hash(model_path)
            assert len(receipt["train_crop_ids"]) == receipt["n_train_crops"]
            assert len(receipt["validation_crop_ids"]) == receipt["n_validation_crops"]
            for sid in training | validation:
                photo = photos[sid]
                assert photo["place"] == train_place and photo["species_code"] == receipt["species_code"]
                fingerprints.add((photo["source_bytes"], photo["source_zip_crc"]))
                hashes.add(photo["image_sha256"])
            source_ids.update(training | validation)
            receipts[name] = {
                "checkpoint": relative(model_path), "sha256": receipt["model_sha256"],
                "receipt": relative(path), "receipt_sha256": file_hash(path),
                "class_order": receipt["class_order"], "training_place": train_place,
                "training_photos": len(training), "validation_photos": len(validation),
            }
    expected = {f"{code}_{a}_to_{b}" for code in CODES for a, b in (("L", "B"), ("B", "L"))}
    assert set(receipts) == expected
    return source_ids, fingerprints, hashes, receipts


def training_catalogue():
    query = """SELECT DISTINCT stem, m.bytes, crc FROM members m JOIN archives USING (archive_id)
               WHERE kind = 'TS' AND extension = '.jpg'"""
    with sqlite3.connect(f"file:{INVENTORY}?mode=ro", uri=True) as connection:
        records = connection.execute(query).fetchall()
    return {record[0] for record in records}, {(record[1], record[2]) for record in records}


def archive_entries():
    archives = read_json(CATALOG / "archives.json")
    result = {}
    for key, archive in archives.items():
        path = Path(archive["path"])
        if not path.is_file():
            raise FileNotFoundError(f"MGTEC archive is not available: {path}")
        if path.stat().st_size != archive["bytes"]:
            raise ValueError(f"Archive size changed: {path}")
        result[int(key)] = path
    return result


class ArchiveReader:
    def __init__(self, paths, stack):
        self.paths = paths
        self.handles = {}
        self.stack = stack

    def read(self, archive_id, member):
        if archive_id not in self.handles:
            self.handles[archive_id] = self.stack.enter_context(ZipFile(self.paths[archive_id]))
        return self.handles[archive_id].read(member)


def salt_order(photo):
    return hashlib.sha256(f"{SALT}|{photo['source_id']}".encode()).digest()


def schedule(rows_for_cell, previous_leaf_ids):
    """Visit dates across the observation window, prioritizing unscored original inputs."""
    tiers = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for photo in rows_for_cell:
        tier = (not photo["outside_training_source"], photo["source_id"] in previous_leaf_ids)
        tiers[tier][photo["capture_time"][:8]][photo["view"]].append(photo)
    for daymap in (tiers[tier] for tier in sorted(tiers)):
        dates = sorted(daymap)
        count = min(len(dates), TARGET_PER_CELL)
        spaced = [dates[(2 * i + 1) * len(dates) // (2 * count)] for i in range(count)]
        sampled_days = set(spaced)
        date_order = spaced + [date for date in dates if date not in sampled_days]
        by_date = {
            date: deque(deque(sorted(items, key=salt_order)) for items in daymap[date].values())
            for date in date_order
        }
        active_dates = deque(date_order)
        while active_dates:
            date = active_dates.popleft()
            views = by_date[date]
            group = views.popleft()
            yield group.popleft()
            if group:
                views.append(group)
            if views:
                active_dates.append(date)


def structural_check(reader, row):
    photo = reader.read(row["image_archive_id"], row["image_member"])
    metadata_bytes = reader.read(row["label_archive_id"], row["label_member"])
    meta = json.loads(metadata_bytes)
    info = meta["info"]
    filename = meta["picInfo"]["ImageName"]
    if len(photo) != row["image_bytes"] or not photo.startswith(b"\xff\xd8"):
        raise ValueError("jpeg_structure_or_catalogued_size")
    if info["ClassID"] != row["setup_group"]:
        raise ValueError("annotation_setting_conflict")
    if Path(filename).stem.casefold() != row["source_id"].casefold():
        raise ValueError("annotation_filename_conflict")
    if info["GetDateTime"][:8] != row["capture_time"][:8]:
        raise ValueError("annotation_capture_date_conflict")
    if LABELS[info["ClassID"].split("-")[-1]] != row["label"]:
        raise ValueError("annotation_treatment_conflict")
    decoded = cv2.imdecode(np.frombuffer(photo, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if decoded is None:
        raise ValueError("jpeg_decode_failure")
    return {
        "image_sha256": hashlib.sha256(photo).hexdigest(),
        "label_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "decoded_pixel_sha256": hashlib.sha256(memoryview(decoded)).hexdigest(),
        "height": decoded.shape[0], "width": decoded.shape[1],
        "capture_date": row["capture_time"][:8],
        "treatment_code": info["ClassID"].split("-")[-1],
    }


def inputs(catalog_paths, archives, state_models):
    files = [Path(__file__).resolve(), PLAN, CATALOG / "archives.json", INVENTORY, PRIOR_TEST, LEAF_TEST]
    return {
        "selector": SALT, "target_per_cell": TARGET_PER_CELL,
        "input_hashes": {relative(path): file_hash(path) for path in files + catalog_paths},
        "archive_sizes": {key: path.stat().st_size for key, path in archives.items()},
        "state_models": state_models,
    }


def key_for(row):
    return row["species_code"], row["place"], row["label"]


def candidate_cells(path, prior_ids, state_ids, state_pairs, ts_ids, ts_pairs):
    groups = defaultdict(list)
    for row in rows(path):
        sid = row["source_id"]
        fingerprint = photo_fingerprint(row)
        if row["quality_flags"] or sid in prior_ids or sid in state_ids or fingerprint in state_pairs:
            continue
        if row["place"] not in PLACES or row["label"] not in LABEL_ORDER:
            raise ValueError(f"Unknown location or treatment in {sid}")
        row["outside_training_source"] = sid not in ts_ids and fingerprint not in ts_pairs
        groups[key_for(row)].append(row)
    return groups


def update_progress(counts, stats, cells_completed):
    free = shutil.disk_usage(ROOT).free
    state = {"accepted": sum(counts.values()), "target": 90 * TARGET_PER_CELL,
             "cells_completed": cells_completed, "rejections": dict(stats), "free_bytes": free}
    write_json(ROOT / "progress.json", state)
    print(encode(state), flush=True)
    if (ROOT / "pause.request").exists():
        raise SystemExit(75)
    if free < 4 * (1024 ** 3):
        raise OSError("Mac disk space fell below the reserve for this run")


def freeze():
    cv2.setNumThreads(1)
    species_paths = sorted(CATALOG.glob("*/sources.jsonl"))
    archives = archive_entries()
    state_ids, state_pairs, state_hashes, models = state_development_membership()
    ts_ids, ts_pairs = training_catalogue()
    this_lock = inputs(species_paths, archives, models)
    lock = ROOT / "split_lock.json"
    if lock.exists():
        assert read_json(lock) == json.loads(encode(this_lock)), "Rollback to the recorded selector and input versions to resume"
    else:
        write_json(lock, this_lock)
    prior_ids, banned_hashes = set(), set(state_hashes)
    for row in rows(PRIOR_TEST):
        prior_ids.add(row["source_id"])
        banned_hashes.add(row["source_sha256"])
    prior_leaf_ids = {row["source_id"] for row in rows(LEAF_TEST)}
    journal = ROOT / "selection_journal.jsonl"
    processed = set()
    accepted, pixel_hashes = [], set()
    counts, stats, outside_counts = Counter(), Counter(), Counter()

    def record(entry):
        assert entry["source_id"] not in processed
        processed.add(entry["source_id"])
        if "reason" in entry:
            stats[entry["reason"]] += 1
            return
        row = entry["photo"]
        assert row["image_sha256"] not in banned_hashes
        assert row["decoded_pixel_sha256"] not in pixel_hashes
        assert row["source_id"] not in prior_ids | state_ids and photo_fingerprint(row) not in state_pairs
        banned_hashes.add(row["image_sha256"])
        pixel_hashes.add(row["decoded_pixel_sha256"])
        accepted.append(row)
        counts[key_for(row)] += 1
        outside_counts[key_for(row)] += row["outside_training_source"]

    if journal.exists():
        for entry in rows(journal):
            record(entry)
    with journal.open("a", buffering=1) as log:
        cells_completed = 0
        for path in species_paths:
            with ExitStack() as stack:
                reader = ArchiveReader(archives, stack)
                groups = candidate_cells(path, prior_ids, state_ids, state_pairs, ts_ids, ts_pairs)
                for cell, candidates in sorted(groups.items()):
                    for row in schedule(candidates, prior_leaf_ids):
                        if counts[cell] >= TARGET_PER_CELL:
                            break
                        if row["source_id"] in processed:
                            continue
                        entry = {"source_id": row["source_id"]}
                        try:
                            row.update(structural_check(reader, row))
                            if row["image_sha256"] in banned_hashes or row["decoded_pixel_sha256"] in pixel_hashes:
                                raise ValueError("development_or_test_duplicate")
                            row["prior_leaf_detector_test"] = row["source_id"] in prior_leaf_ids
                            row["treatment_fold"] = "B_to_L" if row["place"] == "L" else "L_to_B"
                            entry["photo"] = row
                        except (ValueError, KeyError) as error:
                            entry["reason"] = str(error)
                        log.write(encode(entry) + "\n")
                        record(entry)
                    cells_completed += 1
                    if cells_completed % 3 == 0 or (ROOT / "pause.request").exists():
                        update_progress(counts, stats, cells_completed)

    expected_cells = {(code, place, label) for code in CODES for place in PLACES for label in LABEL_ORDER}
    ordered = sorted(accepted, key=lambda row: (*key_for(row), row["capture_time"], row["source_id"]))
    manifest = ROOT / "test_manifest.jsonl"
    write_text_atomic(manifest, "".join(encode(row) + "\n" for row in ordered))
    summary = {
        "manifest_sha256": file_hash(manifest), "selector": SALT, "n_images": len(ordered),
        "outside_ts": sum(outside_counts.values()), "inside_ts": len(ordered) - sum(outside_counts.values()),
        "n_cells": len(counts), "outside_ts_cells": sum(n > 0 for n in outside_counts.values()),
        "outside_ts_classes": sorted({cell[0] for cell, n in outside_counts.items() if n}),
        "prior_leaf_test_included": sum(row["prior_leaf_detector_test"] for row in ordered),
        "previous_workflow_overlap": 0, "known_treatment_development_overlap": 0,
        "structural_rejections": dict(stats), "state_model_receipts": len(models),
        "local_images_written": 0, "checkpoint_membership_needed": ["whole_plant", "species", "leaf"],
        "cells": [{"species_code": cell[0], "place": cell[1], "state": cell[2], "n": counts[cell],
                   "outside_ts": outside_counts[cell]} for cell in sorted(expected_cells)],
    }
    write_json(ROOT / "test_freeze.json", summary)
    print(encode({k: v for k, v in summary.items() if k != "cells"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with (ROOT / "process.lock").open("a") as acquired:
        fcntl.flock(acquired, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = ROOT / "test_freeze.json"
        if summary.exists():
            assert read_json(summary)["manifest_sha256"] == file_hash(ROOT / "test_manifest.jsonl")
            print("Verified existing frozen test manifest.")
            return
        freeze()


if __name__ == "__main__":
    main()
