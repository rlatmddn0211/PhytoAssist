"""Evaluate the 15 final leaf detectors with the same AP protocol on validation and test."""

import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shutil
import tempfile

from protocol import HERE, LOCK, ORIGINAL, frozen_write, primary
from freeze_test import CATALOG, write_text_atomic
from train_leaf_detectors import load_training_photo

OUT = HERE / "leaf_detectors"
INFERENCE = {"imgsz": 1280, "conf": .001, "iou": .70, "max_det": 300,
             "half": False, "rect": False, "augment": False, "batch": 4}
DISK_RESERVE = 8 * 1024 ** 3


def check_controls():
    if (HERE / "pause.request").exists():
        raise SystemExit(75)
    if shutil.disk_usage(HERE).free < DISK_RESERVE:
        raise OSError("Insufficient space for the per-species validation cache")


def development_photos(code, settings):
    files = list(CATALOG.glob(f"{code}_*/sources.jsonl"))
    assert len(files) == 1
    by_id = {r["source_id"]: r for r in primary.rows(files[0])}
    model_dir = ORIGINAL / "leaf_models" / code
    manifest = model_dir / "development.jsonl"
    receipt = primary.read_json(model_dir / "completed.json")
    assert receipt["test_manifest_sha256"] == settings["test_sha256"]
    assert receipt["training_manifest_sha256"] == primary.file_hash(manifest)
    out = []
    for ref in primary.rows(manifest):
        if ref["role"] == "val":
            raw = by_id[ref["source_id"]]
            assert ref["setup_group"] == raw["setup_group"]
            assert ref["date"] == raw["capture_time"][:8]
            out.append((raw, ref))
    assert out and len(out) == len({r["source_id"] for r, _ in out})
    return out


def prepare(reader, cohort, directory, role, settings):
    from hashlib import sha256

    images, labels = directory / "images", directory / "labels"
    images.mkdir()
    labels.mkdir()
    seen = set()
    receipt = []
    bytes_written = 0
    exclusions = {"sha256": set(), "pixel_hashes": set()}
    for photo, expected in cohort:
        check_controls()
        name = photo["source_id"]
        loaded = load_training_photo(reader, photo, exclusions, seen)
        if loaded is None:
            if role == "validation":
                raise ValueError(f"Previously audited validation source could not be reconstructed: {name}")
            receipt.append({"source_id": name, "scorable": False, "setup_group": photo["setup_group"],
                            "image_sha256": photo["image_sha256"], "label_sha256": photo["label_sha256"]})
            continue
        jpeg, boxes, original_hash, annotation_hash = loaded
        expected_raw = expected["original_sha256"] if role == "validation" else photo["image_sha256"]
        expected_label = expected["annotation_sha256"] if role == "validation" else photo["label_sha256"]
        if (original_hash, annotation_hash) != (expected_raw, expected_label):
            raise ValueError(f"Frozen image or annotation changed: {name}")
        jpeg_hash = sha256(jpeg).hexdigest()
        if role == "validation" and jpeg_hash != expected["training_jpeg_sha256"]:
            raise ValueError(f"Validation JPEG is not identical to the checkpoint development input: {name}")
        annotation = "\n".join("0 " + " ".join(f"{v:.7f}" for v in box) for box in boxes) + "\n"
        if role == "validation" and sha256(annotation.encode()).hexdigest() != expected["label_sha256"]:
            raise ValueError(f"Validation box conversion differs from the training conversion: {name}")
        bytes_written += jpeg.nbytes
        assert bytes_written < 192 * 1024 ** 2
        (images / f"{name}.jpg").write_bytes(jpeg.tobytes())
        (labels / f"{name}.txt").write_text(annotation)
        receipt.append({"source_id": name, "scorable": True, "setup_group": photo["setup_group"],
                        "image_sha256": original_hash, "label_sha256": annotation_hash, "eval_jpeg_sha256": jpeg_hash,
                        "designated_boxes": len(boxes), "outside_training_source": photo.get("outside_training_source")})
    assert len(receipt) == len(cohort)
    yaml = directory / "dataset.yaml"
    yaml.write_text("path: " + json.dumps(str(directory)) + "\ntrain: images\nval: images\nnames:\n  0: leaf\n")
    return yaml, receipt


def run_role(reader, cohort, model, code, role, device, settings):
    directory = OUT / code / role
    directory.mkdir(parents=True, exist_ok=True)
    freeze = directory / "summary.json"
    if freeze.exists():
        prior = primary.read_json(freeze)
        assert prior["device"] == device
        assert prior["test_sha256"] == settings["test_sha256"]
        assert prior["input_list_sha256"] == primary.file_hash(directory / "inputs.jsonl")
        assert prior["model_sha256"] == settings["leaf_models"][code]["sha256"]
        return prior
    with tempfile.TemporaryDirectory(dir=OUT, prefix=f"cache-{code}-{role}-") as tmp:
        yaml, refs = prepare(reader, cohort, Path(tmp), role, settings)
        valid = [r for r in refs if r["scorable"]]
        assert valid
        metrics = model.val(data=str(yaml), split="val", device=device, **INFERENCE,
                            project=str(directory), name="validator", exist_ok=True,
                            workers=0, plots=False, verbose=False, save_json=False, save_txt=False,
                            cache=False)
    input_list = directory / "inputs.jsonl"
    write_text_atomic(input_list, "".join(primary.encode(ref) + "\n" for ref in refs))
    out = {
        "plant_class": code, "scope": role, "model_sha256": settings["leaf_models"][code]["sha256"],
        "test_sha256": settings["test_sha256"], "input_list_sha256": primary.file_hash(input_list),
        "images_selected": len(refs), "images_scored": len(valid),
        "designated_ground_truth_boxes": sum(r["designated_boxes"] for r in valid),
        "images_without_valid_annotation": [r["source_id"] for r in refs if not r["scorable"]],
        "device": device, "inference": INFERENCE,
        "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
        "speed_ms_per_photo": {k: float(v) for k, v in metrics.speed.items()},
    }
    frozen_write(freeze, out)
    print("Leaf detector", code, role, primary.encode(out), flush=True)
    return out


def main(device):
    from ultralytics import YOLO
    import torch

    primary.cv2.setNumThreads(1)
    torch.set_num_threads(4)
    settings = primary.read_json(LOCK)
    assert primary.file_hash(primary.TEST) == settings["test_sha256"]
    assert settings["leaf_imgsz"] == INFERENCE["imgsz"]
    frozen_write(OUT / "protocol.json", {
        "evaluation_protocol_sha256": primary.file_hash(LOCK), "implementation_sha256": primary.file_hash(Path(__file__)),
        "inference": INFERENCE, "device": device,
        "ground_truth": "Bounding boxes of valid designated-leaf polygons; exact matching preprocessing in validation and test.",
        "validation": "Recorded validation photos for the stage-2 checkpoint.",
        "test": "Fixed source-image test; both detector metrics and annotations use the reference species.",
    })
    test = list(primary.rows(primary.TEST))
    results = {}
    with ExitStack() as stack:
        reader = primary.ArchiveReader(primary.archive_entries(), stack)
        for code in primary.CODES:
            check_controls()
            path = Path(settings["leaf_models"][code]["path"])
            assert primary.file_hash(path) == settings["leaf_models"][code]["sha256"]
            model = YOLO(str(path))
            model.add_callback("on_val_batch_end", lambda _: check_controls())
            frozen = [(p, None) for p in test if p["species_code"] == code]
            assert len(frozen) == 120
            results[code] = {
                "validation": run_role(reader, development_photos(code, settings), model, code, "validation", device, settings),
                "test": run_role(reader, frozen, model, code, "test", device, settings),
            }
            primary.write_json(OUT / "progress.json", {"completed_species": list(results), "total_species": 15})
    means = {}
    for role in ("validation", "test"):
        runs = [entry[role] for entry in results.values()]
        means[role] = {
            "selected_photos": sum(r["images_selected"] for r in runs),
            "scored_photos": sum(r["images_scored"] for r in runs),
            "designated_ground_truth_boxes": sum(r["designated_ground_truth_boxes"] for r in runs),
            "species_macro_means": {key: sum(r["metrics"][key] for r in runs) / len(runs) for key in runs[0]["metrics"]},
        }
    frozen_write(OUT / "summary.json", {"per_species": results, "aggregate": means,
                                       "protocol_sha256": primary.file_hash(OUT / "protocol.json")})
    print("Leaf detector evaluation complete", primary.encode(means), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.device)
