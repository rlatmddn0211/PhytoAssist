"""Train an independent 15-class classifier on crops from the new plant detector."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent / "All15_Experiments_20261115" / "scripts"))
from shared import CODES, read_rows as rows, sha as file_hash, write as write_json

TARGET = ROOT / "species_model"
CACHE = ROOT / "species_crop_cache"
RECEIPT = ROOT / "whole_plant_model" / "completed.json"
PRETRAINED = ROOT / "public_mobilenetv2_no_top.h5"
CAP = 256 * 1024 ** 2
RESERVE = 8 * 1024 ** 3
SIZE = 299


def read_json(path):
    return json.loads(path.read_text())


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def plant_crop(image, detector, device):
    """Preserve the first-box, padded-crop and full-image fallback policy."""
    boxes = detector.predict(image, imgsz=640, conf=0.25, iou=0.7, max_det=300, rect=True,
                             device=device, verbose=False, save=False)[0].boxes
    if boxes is None or not len(boxes):
        return image, True
    h, w = image.shape[:2]
    left, top, right, bottom = [int(v) for v in boxes.xyxy[0].cpu().tolist()]
    pad_x, pad_y = int(0.1 * (right - left)), int(0.1 * (bottom - top))
    crop = image[max(0, top - pad_y):min(h, bottom + pad_y), max(0, left - pad_x):min(w, right + pad_x)]
    return (crop, False) if crop.size else (image, True)


def resource_check():
    if (ROOT / "pause.request").exists():
        raise SystemExit(75)
    if shutil.disk_usage(ROOT).free < RESERVE:
        raise OSError("Mac storage reserve reached during species classifier work")


def prepare():
    import cv2
    from ultralytics import YOLO
    import torch
    from freeze_test import ArchiveReader, archive_entries, schedule
    from train_leaf_detectors import development_cells, test_exclusions

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    exclusions = test_exclusions()
    detector_receipt = read_json(RECEIPT)
    detector_path = ROOT / detector_receipt["checkpoint"]
    assert file_hash(detector_path) == detector_receipt["checkpoint_sha256"]
    assert detector_receipt["test_manifest_sha256"] == exclusions["test_manifest_sha256"]
    TARGET.mkdir(exist_ok=True)
    lock = TARGET / "prepare_lock.json"
    device = read_json(lock)["device"] if lock.exists() else ("mps" if torch.backends.mps.is_available() else "cpu")
    snapshot = {"test_manifest_sha256": exclusions["test_manifest_sha256"],
                "detector_sha256": detector_receipt["checkpoint_sha256"], "device": device}
    if lock.exists():
        assert read_json(lock) == snapshot
    else:
        write_json(lock, snapshot)
    detector = YOLO(str(detector_path))
    journal = TARGET / "crop_journal.jsonl"
    seen = set()
    cached_bytes = 0
    already = Counter()
    for rec in rows(journal) if journal.exists() else []:
        assert file_hash(ROOT / rec["image_path"]) == rec["crop_sha256"]
        seen.update((rec["source_id"], rec["original_sha256"], rec["pixel_sha256"]))
        cached_bytes += rec["crop_bytes"]
        already[rec["setup_group"], rec["role"]] += 1

    with journal.open("a", buffering=1) as log:
        for code in CODES:
            resource_check()
            with ExitStack() as stack:
                reader = ArchiveReader(archive_entries(), stack)
                for group, role, candidate_rows, quota in development_cells(code, exclusions):
                    for row in candidate_rows:
                        row["outside_training_source"] = False
                    for row in schedule(candidate_rows, set()):
                        if already[group, role] == quota:
                            break
                        sid = row["source_id"]
                        if sid in seen:
                            continue
                        meta = json.loads(reader.read(row["label_archive_id"], row["label_member"]))
                        if meta["info"]["ClassID"] != group or Path(meta["picInfo"]["ImageName"]).stem.casefold() != sid.casefold():
                            continue
                        original = reader.read(row["image_archive_id"], row["image_member"])
                        original_hash = hashlib.sha256(original).hexdigest()
                        if original_hash in exclusions["sha256"] or original_hash in seen:
                            continue
                        image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                        if image is None:
                            continue
                        pixel_hash = hashlib.sha256(memoryview(image)).hexdigest()
                        if pixel_hash in exclusions["pixel_hashes"] or pixel_hash in seen:
                            continue
                        crop, fallback = plant_crop(image, detector, device)
                        small = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                        success, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        if not success:
                            raise RuntimeError(f"Could not encode the classifier crop for {sid}")
                        cached_bytes += jpeg.nbytes
                        if cached_bytes > CAP:
                            raise OSError("Species crop cache exceeded 256 MiB")
                        path = CACHE / role / code / f"{sid}.jpg"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(jpeg.tobytes())
                        log.write(encode({"source_id": sid, "setup_group": group, "species_code": code, "role": role,
                                          "capture_date": row["capture_time"][:8], "original_sha256": original_hash,
                                          "pixel_sha256": pixel_hash, "crop_sha256": file_hash(path), "crop_bytes": jpeg.nbytes,
                                          "whole_image_fallback": fallback, "image_path": str(path.relative_to(ROOT))}) + "\n")
                        seen.update((sid, original_hash, pixel_hash))
                        already[group, role] += 1
                        if already[group, role] % 10 == 0:
                            resource_check()
                    resource_check()
            print(encode({"species": code, "ready_crops": sum(already.values()), "cache_bytes": cached_bytes}), flush=True)
    records = list(rows(journal))
    counts = Counter((r["role"], r["species_code"]) for r in records)
    assert all(counts[role, code] for code in CODES for role in ("train", "val"))
    write_json(TARGET / "prepared.json", {"test_manifest_sha256": exclusions["test_manifest_sha256"],
                                          "detector_sha256": detector_receipt["checkpoint_sha256"],
                                          "crop_manifest_sha256": file_hash(journal),
                                          "counts": {"/".join(key): val for key, val in sorted(counts.items())},
                                          "cache_bytes": cached_bytes, "class_order": CODES})


def training_dataset(tf, records, role):
    paths, labels = zip(*[(str(ROOT / row["image_path"]), CODES.index(row["species_code"]))
                         for row in records if row["role"] == role])
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if role == "train":
        ds = ds.shuffle(min(len(paths), 1024), seed=42)

    def read(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.ensure_shape(tf.cast(img, tf.float32), [SIZE, SIZE, 3]), label

    ds = ds.map(read, num_parallel_calls=2).batch(8)
    if role == "train":
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.2), tf.keras.layers.RandomContrast(0.2),
        ])
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=1)
    return ds.map(lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y),
                  num_parallel_calls=1).prefetch(1)


def fit():
    import setuptools  # Load the distutils compatibility layer before TensorFlow 2.18.
    import tensorflow as tf

    resource_check()
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Metal GPU is unavailable in this process")
    saved = read_json(TARGET / "prepared.json")
    assert saved["test_manifest_sha256"] == file_hash(ROOT / "test_manifest.jsonl")
    assert saved["crop_manifest_sha256"] == file_hash(TARGET / "crop_journal.jsonl")
    records = list(rows(TARGET / "crop_journal.jsonl"))
    for record in records:
        assert file_hash(ROOT / record["image_path"]) == record["crop_sha256"]
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42)
    training = training_dataset(tf, records, "train")
    validation = training_dataset(tf, records, "val")
    backbone = tf.keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False,
                                                weights=str(PRETRAINED))
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(SIZE, SIZE, 3))
    features = tf.keras.layers.GlobalAveragePooling2D()(backbone(inputs))
    features = tf.keras.layers.Dense(128, activation="relu")(features)
    features = tf.keras.layers.Dropout(0.5)(features)
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(len(CODES), activation="softmax")(features))

    class Controls(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            resource_check()

        def on_train_batch_begin(self, batch, logs=None):
            if batch % 16 == 0:
                resource_check()

    for stage, learning_rate in (("head", 0.001), ("fine", 0.00001)):
        path = TARGET / stage
        path.mkdir(exist_ok=True)
        best = path / "best.weights.h5"
        done = path / "completed.json"
        if stage == "fine":
            backbone.trainable = True
            for layer in backbone.layers[:100]:
                layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
        if done.exists():
            assert file_hash(best) == read_json(done)["best_sha256"]
        else:
            model.fit(training, validation_data=validation, epochs=15, verbose=2, callbacks=[
                Controls(), tf.keras.callbacks.ModelCheckpoint(best, monitor="val_loss", save_best_only=True,
                                                               save_weights_only=True),
                tf.keras.callbacks.CSVLogger(path / "epochs.csv", append=True),
                tf.keras.callbacks.BackupAndRestore(path / "backup"),
            ])
            write_json(done, {"best_sha256": file_hash(best)})
        model.load_weights(best)
    model_path = TARGET / "final.keras"
    inference = tf.keras.models.clone_model(model)
    inference.set_weights(model.get_weights())
    inference.save(model_path)
    write_json(TARGET / "completed.json", {**saved, "checkpoint": str(model_path.relative_to(ROOT)),
                                           "checkpoint_sha256": file_hash(model_path),
                                           "public_initialization_sha256": file_hash(PRETRAINED)})
    shutil.rmtree(CACHE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    args = parser.parse_args()
    with (ROOT / "species_process.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (TARGET / "completed.json").exists():
            result = read_json(TARGET / "completed.json")
            assert file_hash(ROOT / result["checkpoint"]) == result["checkpoint_sha256"]
            print("Verified the newly trained species checkpoint.")
        elif args.stage == "prepare":
            done = TARGET / "prepared.json"
            if done.exists():
                prepared = read_json(done)
                assert prepared["test_manifest_sha256"] == file_hash(ROOT / "test_manifest.jsonl")
                assert prepared["crop_manifest_sha256"] == file_hash(TARGET / "crop_journal.jsonl")
                assert CACHE.is_dir()
                print("Verified the existing classifier development crop manifest.")
            else:
                prepare()
        else:
            fit()


if __name__ == "__main__":
    main()
