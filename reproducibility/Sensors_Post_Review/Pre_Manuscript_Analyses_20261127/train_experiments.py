"""Fit the six late-window models and sixty masked comparisons from frozen manifests."""

import argparse
from collections import defaultdict
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from design import (CODES, LABELS, LATE_CODES, MASK_PYTHON, PLAN, SOURCE_FIELDS, HERE, ROLES,
                    load_index, load_parts, load_plan, read_json, sha, stamp, write)
from evaluate_all import confusion, metrics
from evaluate_classification import dump
from run_e4 import verify_input_bytes
from shared import check_space
import common as original


PAUSE = HERE / "pause.request"
PROGRESS = HERE / "progress.json"
CACHE = HERE / ".cache"


def output(job):
    return HERE / "runs" / job["id"]


def progress(state, **details):
    payload = {"state": state, "updated_utc": stamp(), **details}
    write(PROGRESS, payload)
    print(payload, flush=True)


def pause_if_requested(**details):
    if PAUSE.exists():
        progress("paused", **details)
        while PAUSE.exists():
            time.sleep(1)
        progress("resumed", **details)


def tensorflow():
    import setuptools  # Python 3.12 compatibility for TensorFlow 2.18.

    tf = original.configure_tf()
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("Metal GPU is unavailable for the matched training run")
    return tf, [d.name for d in devices]


def done(job, phase):
    path = output(job)
    marker = path / ("fitted.json" if phase == "fit" else "evaluated.json")
    if not marker.exists():
        return False
    row = read_json(marker)
    assert row["job_id"] == job["id"] and row["plan_sha256"] == sha(PLAN), marker
    assert row["model_sha256"] == sha(path / "final.keras"), marker
    if phase == "evaluate":
        for file, expected in row["prediction_hashes"].items():
            assert sha(path / file) == expected, file
    return True


def training_count(plan):
    return sum((output(job) / "fitted.json").exists() for job in plan["jobs"])


def fit(job, parts, plan):
    for role in ("train", "validation"):
        verify_input_bytes(parts[role])
    tf, devices = tensorflow()
    train = original.training_generator(tf, parts["train"], True)
    valid = original.training_generator(tf, parts["validation"], False)
    assert train.samples == job["counts"]["train"]["crops"]
    assert valid.samples == job["counts"]["validation"]["crops"]
    base, model = original.build_model(tf)
    weights = {int(index): value for index, value in job["class_weights"].items()}
    path = output(job)
    attempt = path / "attempts" / str(time.time_ns())
    attempt.mkdir(parents=True)
    details = {"job_id": job["id"], "plant": job["plant_name"], "worker_pid": os.getpid(), "gpu": devices,
               "dataset": job["counts"], "completed_fits": training_count(plan), "total_fits": len(plan["jobs"])}
    started = time.monotonic()
    write(attempt / "started.json", {**details, "started_utc": stamp(), "runner_sha256": sha(__file__)})

    class EpochLog(tf.keras.callbacks.Callback):
        def __init__(self, stage):
            super().__init__()
            self.stage = stage

        def on_epoch_begin(self, epoch, logs=None):
            self.info = {**details, "stage": self.stage, "epoch": epoch + 1, "max_stage_epochs": 15}
            self.start = time.monotonic()
            pause_if_requested(**self.info)
            progress("training", **self.info)

        def on_train_batch_end(self, batch, logs=None):
            pause_if_requested(**self.info, batch=batch + 1)

        def on_epoch_end(self, epoch, logs=None):
            values = {name: float(value) for name, value in logs.items()}
            assert all(math.isfinite(value) for value in values.values()), values
            elapsed = time.monotonic() - self.start
            write(attempt / f"{self.stage}_{epoch + 1:02d}.json", {"epoch": epoch + 1, "seconds": elapsed, **values})
            print(f'{job["id"]} {self.stage} epoch {epoch + 1}: {elapsed:.1f}s {values}', flush=True)

    stages = []
    for stage in ("head", "fine"):
        original.compile_stage(tf, base, model, stage)
        best = attempt / f"{stage}_best.weights.h5"
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                     tf.keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss", save_best_only=True, save_weights_only=True),
                     tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3), EpochLog(stage)]
        history = model.fit(train, validation_data=valid, class_weight=weights, epochs=15, callbacks=callbacks, verbose=0)
        loss = history.history["val_loss"]
        stages.append({"stage": stage, "epochs": len(loss), "best_epoch": int(np.argmin(loss)) + 1,
                       "best_val_loss": float(min(loss)), "history": history.history})
        write(attempt / "stages.json", stages)

    sample = valid[0][0][:4]
    expected = model(sample, training=False).numpy()
    model.load_weights(attempt / "fine_best.weights.h5")
    np.testing.assert_allclose(model(sample, training=False).numpy(), expected, atol=1e-5, rtol=1e-5)
    inference = tf.keras.models.clone_model(model)
    inference.set_weights(model.get_weights())
    candidate = attempt / "final.keras"
    inference.save(candidate)
    reloaded = tf.keras.models.load_model(candidate, compile=False)
    np.testing.assert_allclose(reloaded(sample, training=False).numpy(), expected, atol=1e-5, rtol=1e-5)
    target = path / "final.keras"
    candidate.replace(target)
    write(path / "fitted.json", {**details, "stages": stages, "finished_utc": stamp(),
                                 "elapsed_seconds": time.monotonic() - started, "plan_sha256": sha(PLAN),
                                 "model_sha256": sha(target), "runner_sha256": sha(__file__), "reload_parity": True})
    for stage in ("head", "fine"):
        (attempt / f"{stage}_best.weights.h5").unlink()
    progress("fit_complete", **{**details, "completed_fits": training_count(plan)})


def evaluate(job, parts, plan):
    assert done(job, "fit")
    test = parts["test"]
    verify_input_bytes(test)
    tf, _ = tensorflow()
    path = output(job)
    model = tf.keras.models.load_model(path / "final.keras", compile=False)

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
    def predict(images):
        return model(images, training=False)

    progress("evaluating", job_id=job["id"], test_crops=len(test), completed_fits=training_count(plan), total_fits=len(plan["jobs"]))
    crop_predictions, by_photo = [], defaultdict(list)
    for start in range(0, len(test), 32):
        pause_if_requested(job_id=job["id"], test_crops_processed=start)
        batch = test[start:start + 32]
        images = []
        for row in batch:
            with Image.open(row["crop_path"]) as image:
                images.append(np.asarray(image.convert("RGB"), dtype=np.float32))
        probabilities = predict(np.stack(images)).numpy().astype(float)
        assert probabilities.shape == (len(batch), len(LABELS)) and np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)
        for row, values in zip(batch, probabilities, strict=True):
            info = {field: row[field] for field in SOURCE_FIELDS}
            info.update(crop_id=row["crop_id"], fold=job["direction"], probabilities=values.tolist(),
                        prediction_index=int(values.argmax()))
            crop_predictions.append(info)
            by_photo[row["source_id"]].append(info)
    sources = []
    for source_id, leaves in sorted(by_photo.items()):
        values = np.mean([row["probabilities"] for row in leaves], axis=0)
        info = {field: leaves[0][field] for field in SOURCE_FIELDS}
        info.update(fold=job["direction"], leaf_crops=len(leaves), probabilities=values.tolist(),
                    prediction_index=int(values.argmax()))
        assert info["source_id"] == source_id
        sources.append(info)
    assert len(sources) == job["counts"]["test"]["photos"]
    files = {"source_predictions.jsonl": sources, "crop_predictions.jsonl": crop_predictions}
    for file, rows in files.items():
        dump(path / file, rows)
    result = metrics(confusion(sources))
    write(path / "evaluated.json", {"job_id": job["id"], "evaluated_utc": stamp(), "plan_sha256": sha(PLAN),
                                    "model_sha256": sha(path / "final.keras"), "photo_metrics": result,
                                    "crop_metrics": metrics(confusion(crop_predictions)),
                                    "prediction_hashes": {name: sha(path / name) for name in files}})
    print(f'{job["id"]} accuracy={result["accuracy"]:.4f} macro_F1={result["macro_f1"]:.4f}', flush=True)


def worker(job, phase, plan, mask_cache):
    path = output(job)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if done(job, phase):
            return
        index = load_index(job["species_code"], plan)
        if job["variant"] == "mask":
            assert mask_cache
            masks = read_json(mask_cache / "masks.json")["crops"]
            assert masks.keys() == index.keys()
            index = {cid: {**row, **masks[cid]} for cid, row in index.items()}
        parts = load_parts(job, index)
        for role in ROLES:
            assert len(parts[role]) == job["counts"][role]["crops"]
        action = fit if phase == "fit" else evaluate
        action(job, parts, plan)


def execute(batch, phases, mask_cache=None):
    for phase in phases:
        for job in batch:
            if done(job, phase):
                continue
            pause_if_requested(job_id=job["id"], phase=phase)
            check_space()
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", job["id"], "--phase", phase]
            if mask_cache:
                command.extend(["--mask-cache", str(mask_cache)])
            subprocess.run(command, check=True)


def queue(plan, scope):
    from summarize_training import summarize_late, summarize_mask

    CACHE.mkdir(exist_ok=True)
    with (HERE / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        details = {"queue_pid": os.getpid(), "scope": scope, "plan_sha256": sha(PLAN), "total_fits": len(plan["jobs"])}
        progress("starting", **details, completed_fits=training_count(plan))
        try:
            if scope in ("all", "late"):
                late = [job for job in plan["jobs"] if job["variant"] == "late"]
                execute(late, ("fit", "evaluate"))
                summarize_late(late)
            if scope in ("all", "mask"):
                masks = [job for job in plan["jobs"] if job["variant"] == "mask"]
                for code in CODES:
                    batch = [job for job in masks if job["species_code"] == code]
                    if all(done(job, "evaluate") for job in batch):
                        continue
                    pause_if_requested(species_code=code)
                    check_space(1)
                    with tempfile.TemporaryDirectory(prefix=f"leaf-{code}-", dir=CACHE) as scratch:
                        progress("masking", species_code=code, completed_fits=training_count(plan), **details)
                        subprocess.run([str(MASK_PYTHON), str(HERE / "mask_inputs.py"), code, scratch], check=True)
                        cache = Path(scratch)
                        area = [row["leaf_fraction"] for row in read_json(cache / "masks.json")["crops"].values()]
                        write(HERE / "results/mask_inputs" / f"{code}.json", {"crops": len(area), "leaf_fraction_mean": float(np.mean(area)),
                                                                             "min": min(area), "max": max(area),
                                                                             "percentiles": np.percentile(area, [5, 50, 95]).tolist()})
                        execute(batch, ("fit", "evaluate"), cache)
                summarize_mask(masks)
        except BaseException as error:
            progress("interrupted", **details, completed_fits=training_count(plan), error=repr(error))
            raise
        progress("complete", **details, completed_fits=training_count(plan))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("all", "late", "mask"), default="all")
    parser.add_argument("--worker")
    parser.add_argument("--phase", choices=("fit", "evaluate"))
    parser.add_argument("--mask-cache", type=Path)
    options = parser.parse_args()
    plan = load_plan(check_inputs=not options.worker)
    if options.worker:
        job, = [job for job in plan["jobs"] if job["id"] == options.worker]
        worker(job, options.phase, plan, options.mask_cache)
    else:
        queue(plan, options.scope)


if __name__ == "__main__":
    main()
