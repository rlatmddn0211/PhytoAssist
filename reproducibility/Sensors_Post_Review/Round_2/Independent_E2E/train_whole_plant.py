"""Recover whole-plant boxes from the original caches and fit a disjoint detector."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import cv2
import numpy as np

from freeze_test import ArchiveReader, CATALOG, ROOT, archive_entries, encode, file_hash, read_json, rows, write_json, write_text_atomic


TARGET = ROOT / "whole_plant_model"
SCRATCH = ROOT / "whole_plant_image_cache"
BASE = ROOT / "public_yolov8n.pt"
ORIGINAL = {"train": ROOT / "whole_plant_train_labels.cache", "val": ROOT / "whole_plant_val_labels.cache"}
CACHE_LIMIT = 100 * 1024 ** 2
DISK_RESERVE = 8 * 1024 ** 3


class LabelCacheReader(pickle.Unpickler):
    """Decode NumPy arrays in the cache without importing arbitrary pickle globals."""

    def find_class(self, module, name):
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError(f"Unexpected global in Ultralytics label cache: {module}.{name}")


def label_cache(path):
    if path.stat().st_size > 2 * 1024 ** 2:
        raise ValueError(f"Unexpected label cache size for {path.name}")
    with path.open("rb") as handle:
        version = np.lib.format.read_magic(handle)
        shape, _, dtype = np.lib.format._read_array_header(handle, version)
        if shape != () or not dtype.hasobject:
            raise ValueError(f"Unexpected label cache format for {path.name}")
        value = LabelCacheReader(handle).load().item()
    return value


def resized_image(data, cached_shape):
    source = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(source, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        return None
    if image.shape[:2] != tuple(cached_shape):
        image = cv2.imdecode(source, cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != tuple(cached_shape):
        return None
    return image


def plan_development():
    manifest = ROOT / "test_manifest.jsonl"
    freeze = read_json(ROOT / "test_freeze.json")
    if file_hash(manifest) != freeze["manifest_sha256"]:
        raise ValueError("Frozen test manifest hash does not match")
    test = list(rows(manifest))
    test_ids = {p["source_id"] for p in test}
    test_hashes = {p["image_sha256"] for p in test}
    test_pixels = {p["decoded_pixel_sha256"] for p in test}
    test_origins = {(p["image_bytes"], p["image_zip_crc"]) for p in test}
    test_days = {(p["setup_group"], p["capture_time"][:8]) for p in test}
    labels_by_role = {role: label_cache(path)["labels"] for role, path in ORIGINAL.items()}
    original_ids = {role: {Path(p["im_file"]).stem for p in items} for role, items in labels_by_role.items()}
    known_original_ids = set.union(*original_ids.values())
    index = {p["source_id"]: p for path in sorted(CATALOG.glob("*/sources.jsonl")) for p in rows(path)
             if p["source_id"] in known_original_ids}
    if shutil.disk_usage(ROOT).free < DISK_RESERVE:
        raise OSError("Storage reserve reached before staging whole-plant training images")
    TARGET.mkdir(exist_ok=True)
    write_json(TARGET / "original_membership.json", {
        role: {"paths_in_original_cache": len(items), "cache_sha256": file_hash(ORIGINAL[role]),
               "indexed_ai_hub_originals": len(original_ids[role] & index.keys()),
               "test_source_id_matches": sorted(original_ids[role] & test_ids)}
        for role, items in labels_by_role.items()
    })
    selected, counts, seen = [], Counter(), set()
    development_days = {role: set() for role in labels_by_role}
    cache_bytes = 0
    with ExitStack() as stack:
        reader = ArchiveReader(archive_entries(), stack)
        for role, labels in labels_by_role.items():
            for part in ("images", "labels"):
                (SCRATCH / part / role).mkdir(parents=True, exist_ok=True)
            for label in labels:
                source_id = Path(label["im_file"]).stem
                if source_id not in index or source_id in seen:
                    counts[f"{role}_not_an_unused_indexed_photo"] += 1
                    continue
                photo = index[source_id]
                origin = photo["image_bytes"], photo["image_zip_crc"]
                day = photo["setup_group"], photo["capture_time"][:8]
                if source_id in test_ids or origin in test_origins or day in test_days:
                    counts[f"{role}_held_out_photo_or_capture_date"] += 1
                    continue
                other_role = "val" if role == "train" else "train"
                if day in development_days[other_role]:
                    counts[f"{role}_same_date_as_other_development_partition"] += 1
                    continue
                if label.get("bbox_format") != "xywh" or not label.get("normalized") or photo["quality_flags"]:
                    counts[f"{role}_unsupported_annotation"] += 1
                    continue
                boxes = np.asarray(label["bboxes"])
                if (not len(boxes) or boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
                        or np.any(boxes < 0) or np.any(boxes > 1) or np.any(boxes[:, 2:] <= 0)
                        or not np.all(np.asarray(label["cls"]) == 0)):
                    counts[f"{role}_invalid_box"] += 1
                    continue
                jpeg = reader.read(photo["image_archive_id"], photo["image_member"])
                if len(jpeg) != origin[0]:
                    raise ValueError(f"Source size mismatch for {source_id}")
                original_hash = hashlib.sha256(jpeg).hexdigest()
                if original_hash in test_hashes or original_hash in seen:
                    counts[f"{role}_image_hash_match"] += 1
                    continue
                image = resized_image(jpeg, label["shape"])
                if image is None:
                    counts[f"{role}_cache_original_shape_mismatch"] += 1
                    continue
                pixel_hash = hashlib.sha256(memoryview(image)).hexdigest()
                if pixel_hash in test_pixels or pixel_hash in seen:
                    counts[f"{role}_image_hash_match"] += 1
                    continue
                h, w = image.shape[:2]
                ratio = min(1.0, 640 / max(h, w))
                if ratio < 1:
                    image = cv2.resize(image, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
                ok, derived = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError(f"Could not encode {source_id}")
                cache_bytes += derived.nbytes
                if cache_bytes > CACHE_LIMIT or shutil.disk_usage(ROOT).free < DISK_RESERVE:
                    raise OSError("Whole-plant development cache reached the storage limit")
                image_path = SCRATCH / "images" / role / f"{source_id}.jpg"
                label_path = SCRATCH / "labels" / role / f"{source_id}.txt"
                image_path.write_bytes(derived.tobytes())
                label_path.write_text("\n".join("0 " + " ".join(f"{value:.7f}" for value in box) for box in boxes) + "\n")
                selected.append({"source_id": source_id, "species_code": photo["species_code"], "role": role,
                                 "setup_group": day[0], "capture_date": day[1], "raw_sha256": original_hash,
                                 "training_jpeg_sha256": file_hash(image_path), "label_sha256": file_hash(label_path)})
                seen.update((source_id, original_hash, pixel_hash))
                development_days[role].add(day)
                counts[role] += 1
    if not counts["train"] or not counts["val"]:
        raise ValueError("No annotated development partition could be reconstructed")
    assert not development_days["train"] & development_days["val"]
    development = TARGET / "development.jsonl"
    content = "".join(encode(item) + "\n" for item in selected)
    if development.exists():
        if development.read_text() != content:
            raise ValueError("The restored development inputs do not match the prior run")
    else:
        write_text_atomic(development, content)
    yaml_file = TARGET / "data.yaml"
    write_text_atomic(yaml_file,
                      f"path: {json.dumps(str(SCRATCH), ensure_ascii=False)}\ntrain: images/train\nval: images/val\nnames:\n  0: plant\n")
    result = {"test_manifest_sha256": freeze["manifest_sha256"], "initial_weights_sha256": file_hash(BASE),
              "development_manifest_sha256": file_hash(development), "counts": dict(counts),
              "species_coverage": {r: sorted({x["species_code"] for x in selected if x["role"] == r}) for r in ORIGINAL},
              "image_cache_bytes": cache_bytes, "data_yaml": str(yaml_file)}
    write_json(TARGET / "prepared.json", result)
    print(encode(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    finished = TARGET / "completed.json"
    if finished.exists():
        receipt = read_json(finished)
        assert file_hash(ROOT / receipt["checkpoint"]) == receipt["checkpoint_sha256"]
        print("Verified existing independent whole-plant checkpoint.")
        return
    prep = TARGET / "prepared.json"
    if not prep.exists() or not SCRATCH.is_dir():
        result = plan_development()
    else:
        result = read_json(prep)
        assert file_hash(ROOT / "test_manifest.jsonl") == result["test_manifest_sha256"]
        assert file_hash(BASE) == result["initial_weights_sha256"]
        assert file_hash(TARGET / "development.jsonl") == result["development_manifest_sha256"]
    if args.train:
        from train_leaf_detectors import train_stage
        import torch

        device = "cpu" if args.cpu else "mps"
        torch.set_num_threads(2)
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Metal is unavailable in this execution environment")
        checkpoint = train_stage("fit", BASE, Path(result["data_yaml"]), TARGET, device, 640, 150, 4)
        write_json(finished, {**result, "checkpoint_sha256": file_hash(checkpoint),
                              "checkpoint": str(checkpoint.relative_to(ROOT)), "imgsz": 640})
        shutil.rmtree(SCRATCH)


if __name__ == "__main__":
    main()
