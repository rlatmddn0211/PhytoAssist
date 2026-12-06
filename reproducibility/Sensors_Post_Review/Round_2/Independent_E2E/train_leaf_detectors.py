"""Fit leaf detectors on newly audited development photos, one species at a time."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from freeze_test import (ArchiveReader, CATALOG, CODES, ROOT, archive_entries, encode, file_hash,
                         read_json, rows, schedule, write_json, write_text_atomic)


TRAIN_PER_CELL = 64
VALIDATION_PER_CELL = 16
CACHE_LIMIT = 192 * 1024 ** 2
DISK_RESERVE = 8 * 1024 ** 3
BASE_WEIGHTS = ROOT / "yolo11n.pt"
RUNS = ROOT / "leaf_models"


def fingerprint(photo):
    return photo["image_bytes"], photo["image_zip_crc"]


def setting_day(photo):
    return photo["setup_group"], photo["capture_time"][:8]


def test_exclusions():
    manifest = ROOT / "test_manifest.jsonl"
    freeze = read_json(ROOT / "test_freeze.json")
    assert file_hash(manifest) == freeze["manifest_sha256"]
    test = list(rows(manifest))
    return {
        "test_manifest_sha256": freeze["manifest_sha256"],
        "ids": {row["source_id"] for row in test},
        "fingerprints": {fingerprint(row) for row in test},
        "sha256": {row["image_sha256"] for row in test},
        "pixel_hashes": {row["decoded_pixel_sha256"] for row in test},
        "setting_days": {setting_day(row) for row in test},
    }


def development_cells(code, exclusions):
    paths = list(CATALOG.glob(f"{code}_*/sources.jsonl"))
    assert len(paths) == 1
    cells = defaultdict(list)
    for row in rows(paths[0]):
        if (row["quality_flags"] or row["annotation_count"] < 1 or row["source_id"] in exclusions["ids"]
                or fingerprint(row) in exclusions["fingerprints"] or setting_day(row) in exclusions["setting_days"]):
            continue
        cells[row["setup_group"]].append(row)
    for cell, photos in sorted(cells.items()):
        dates = sorted({p["capture_time"][:8] for p in photos})
        if len(dates) < 2:
            continue
        validation_cutoff = dates[-max(1, len(dates) // 5)]
        training = [p for p in photos if p["capture_time"][:8] < validation_cutoff]
        validation = [p for p in photos if p["capture_time"][:8] >= validation_cutoff]
        yield cell, "train", training, TRAIN_PER_CELL
        yield cell, "val", validation, VALIDATION_PER_CELL


def leaf_labels(meta, width, height):
    labels = []
    for entry in meta.get("annotations", []):
        polygon = entry.get("plant_polygon", [])
        if len(polygon) < 6 or len(polygon) % 2:
            continue
        xy = np.asarray(polygon, dtype=float).reshape(-1, 2)
        if not np.isfinite(xy).all():
            continue
        left, upper = np.clip(xy.min(axis=0), [0, 0], [width, height])
        right, lower = np.clip(xy.max(axis=0), [0, 0], [width, height])
        if right <= left or lower <= upper:
            continue
        labels.append(((left + right) / (2 * width), (upper + lower) / (2 * height),
                       (right - left) / width, (lower - upper) / height))
    return labels


def load_training_photo(reader, photo, exclusions, seen):
    sid = photo["source_id"]
    meta_bytes = reader.read(photo["label_archive_id"], photo["label_member"])
    meta = json.loads(meta_bytes)
    if (meta["info"]["ClassID"] != photo["setup_group"]
            or Path(meta["picInfo"]["ImageName"]).stem.casefold() != sid.casefold()):
        return None
    data = reader.read(photo["image_archive_id"], photo["image_member"])
    original_hash = hashlib.sha256(data).hexdigest()
    if original_hash in exclusions["sha256"] or original_hash in seen:
        return None
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        return None
    pixels = hashlib.sha256(memoryview(image)).hexdigest()
    if pixels in exclusions["pixel_hashes"] or pixels in seen:
        return None
    h, w = image.shape[:2]
    boxes = leaf_labels(meta, w, h)
    if not boxes:
        return None
    ratio = min(1.0, 1280 / max(h, w))
    if ratio < 1:
        image = cv2.resize(image, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    seen.update((original_hash, pixels))
    return jpg, boxes, original_hash, hashlib.sha256(meta_bytes).hexdigest()


def check_space():
    if shutil.disk_usage(ROOT).free < DISK_RESERVE:
        raise OSError("Storage reserve reached. Saved weights can be used to resume.")


def check_training_controls(trainer):
    check_space()
    if (ROOT / "pause.request").exists():
        raise SystemExit(75)


def prepare_species(code, target, scratch, exclusions):
    check_space()
    for role in ("train", "val"):
        for kind in ("images", "labels"):
            (scratch / kind / role).mkdir(parents=True, exist_ok=True)
    out, seen, size = [], set(), 0
    with ExitStack() as stack:
        reader = ArchiveReader(archive_entries(), stack)
        for cell, role, candidates, quota in development_cells(code, exclusions):
            count = 0
            for photo in candidates:
                photo["outside_training_source"] = False
            for photo in schedule(candidates, set()):
                result = load_training_photo(reader, photo, exclusions, seen)
                if result is None:
                    continue
                jpg, boxes, original_hash, annotation_hash = result
                sid = photo["source_id"]
                image = scratch / "images" / role / f"{sid}.jpg"
                label = scratch / "labels" / role / f"{sid}.txt"
                size += jpg.nbytes
                if size > CACHE_LIMIT:
                    raise OSError("The per-species resized image cache exceeded 192 MiB")
                image.write_bytes(jpg.tobytes())
                label.write_text("\n".join("0 " + " ".join(f"{value:.7f}" for value in box) for box in boxes) + "\n")
                out.append({"source_id": sid, "setup_group": cell, "date": photo["capture_time"][:8], "role": role,
                            "original_sha256": original_hash, "annotation_sha256": annotation_hash,
                            "training_jpeg_sha256": file_hash(image), "label_sha256": file_hash(label)})
                count += 1
                if count == quota:
                    break
            check_space()
    training = [p for p in out if p["role"] == "train"]
    validation = [p for p in out if p["role"] == "val"]
    if not training or not validation:
        raise ValueError(f"No independent training or validation photographs for {code}")
    assert not {(p["setup_group"], p["date"]) for p in training} & {(p["setup_group"], p["date"]) for p in validation}
    manifest = target / "development.jsonl"
    content = "".join(encode(p) + "\n" for p in out)
    if manifest.exists():
        assert manifest.read_text() == content, "Development photos changed since checkpoint creation"
    else:
        write_text_atomic(manifest, content)
    data = target / "data.yaml"
    write_text_atomic(data, f"path: {json.dumps(str(scratch), ensure_ascii=False)}\ntrain: images/train\nval: images/val\nnames:\n  0: leaf\n")
    return data, {"training_photos": len(training), "validation_photos": len(validation), "cache_bytes": size,
                  "training_manifest_sha256": file_hash(manifest)}


def train_stage(stage, initial, data, target, device, resolution, epochs, batch):
    directory = target / stage
    best, last = directory / "weights" / "best.pt", directory / "weights" / "last.pt"
    receipt = target / f"{stage}_complete.json"
    if receipt.exists():
        assert file_hash(best) == read_json(receipt)["sha256"]
        return best
    last_check = 0

    def check_free_space_during_batch(trainer):
        nonlocal last_check
        now = time.monotonic()
        if now - last_check > 10:
            last_check = now
            check_space()

    if last.exists():
        model = YOLO(str(last))
        model.add_callback("on_train_epoch_start", check_training_controls)
        model.add_callback("on_train_batch_start", check_free_space_during_batch)
        model.train(resume=True, data=str(data), device=device, batch=batch, workers=0, cache=False)
    else:
        model = YOLO(str(initial))
        model.add_callback("on_train_epoch_start", check_training_controls)
        model.add_callback("on_train_batch_start", check_free_space_during_batch)
        model.train(data=str(data), imgsz=resolution, epochs=epochs, batch=batch, device=device, workers=0,
                    project=str(target), name=stage, exist_ok=True, cache=False, amp=False, plots=False,
                    seed=42, deterministic=True, save_period=-1, verbose=True)
    if not best.is_file():
        raise RuntimeError(f"No selection checkpoint saved for {stage}")
    write_json(receipt, {"sha256": file_hash(best), "imgsz": resolution, "epochs_requested": epochs})
    return best


def train_species(code, exclusions, device, batch):
    target = RUNS / code
    target.mkdir(parents=True, exist_ok=True)
    finished = target / "completed.json"
    scratch = ROOT / "leaf_image_cache" / code
    if finished.exists():
        saved = read_json(finished)
        assert exclusions["test_manifest_sha256"] == saved["test_manifest_sha256"]
        assert file_hash(ROOT / saved["weights"]) == saved["weights_sha256"]
        return
    if (ROOT / "pause.request").exists():
        raise SystemExit(75)
    settings = {"test_manifest_sha256": exclusions["test_manifest_sha256"], "base_sha256": file_hash(BASE_WEIGHTS),
                "device": device, "batch": batch, "train_per_cell": TRAIN_PER_CELL,
                "validation_per_cell": VALIDATION_PER_CELL, "scratch_cap_bytes": CACHE_LIMIT}
    lock = target / "settings.json"
    if lock.exists():
        assert read_json(lock) == settings, "Existing checkpoint has different locked settings"
    else:
        write_json(lock, settings)
    data, counts = prepare_species(code, target, scratch, exclusions)
    print(encode({"species": code, **counts}), flush=True)
    stage1 = train_stage("stage1", BASE_WEIGHTS, data, target, device, 960, 15, batch)
    if (ROOT / "pause.request").exists():
        raise SystemExit(75)
    best = train_stage("stage2", stage1, data, target, device, 1280, 10, max(1, batch // 2))
    write_json(finished, {**settings, **counts, "species": code, "weights": str(best.relative_to(ROOT)),
                          "weights_sha256": file_hash(best), "inference_imgsz": 1280})
    shutil.rmtree(scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=CODES, default=CODES)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if not BASE_WEIGHTS.is_file():
        raise FileNotFoundError("Expected the public YOLO11n initialization at yolo11n.pt")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    selected_device = "cpu" if args.cpu else "mps"
    if selected_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available. Re-run explicitly with --cpu if needed.")
    exclusions = test_exclusions()
    with (ROOT / "train_leaf.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for code in args.species:
            train_species(code, exclusions, selected_device, args.batch)


if __name__ == "__main__":
    main()
