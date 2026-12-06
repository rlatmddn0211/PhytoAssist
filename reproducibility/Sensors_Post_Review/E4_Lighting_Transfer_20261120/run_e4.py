"""Prepare and run the 120 fixed E4 fits in separate, restartable jobs."""

import argparse
from collections import defaultdict
import fcntl
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from e4_inputs import (
    HERE, INITIAL_WEIGHTS, LABELS, POST, PYTHON, SOURCE_FIELDS, SUMMARY_COUNT, fixed_input_hashes,
    read_json, sha, split_members, stamp, verify_crop_files, verify_folds, write,
)
from e4_metrics import summarize_run, verify_metric_replay
from lighting import METHODS, PARAMETERS, attach_transform, augmentation_seed, input_transform
import common as original
from shared import check_space

PLAN = HERE / "run_plan.json"
STATUS = HERE / "progress.json"
PAUSE = HERE / "pause.request"
BATCH_SIZE = 32


def report(state, **fields):
    result = {"state": state, "updated_utc": stamp(), **fields}
    write(STATUS, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def runtime_versions():
    assert Path(sys.prefix).resolve() == PYTHON.parent.parent.resolve(), f"Use the existing runtime at {PYTHON}"
    packages = {name: version(name) for name in ("tensorflow", "tensorflow-metal", "keras", "numpy", "pandas", "pillow")}
    assert (packages["tensorflow"], packages["tensorflow-metal"]) == ("2.18.1", "1.2.0"), packages
    return packages


def tensorflow(cpu=False):
    import setuptools  # Import before TensorFlow for distutils compatibility on Python 3.12.

    os.environ["MPLCONFIGDIR"] = str(HERE / ".cache/matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(HERE / ".cache/xdg")
    tf = original.configure_tf(cpu)
    if not cpu and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("The original Metal GPU environment is required for matching E4 training")
    return tf


def code_hashes():
    names = ("Protocol.md", "lighting.py", "e4_inputs.py", "e4_metrics.py", "run_e4.py")
    return {name: sha(HERE / name) for name in names}


def job_directory(job):
    return HERE / "runs" / job["method"] / job["protocol"] / f"{job['species_code']}_{job['direction']}"


def validation_probe():
    """Exercise the real loader, both branches and one forward pass without fitting."""
    tf = tensorflow(cpu=True)
    splits, _, _ = split_members("holdout", "01", "L_to_B")
    probe = {}
    for role in ("train", "validation"):
        probe[role] = [
            row for label in LABELS for row in [r for r in splits[role] if r["label"] == label][:3]
        ]
        assert len(probe[role]) == 9
    seed = augmentation_seed("holdout", "01", "L_to_B")
    forward_input = None
    for role, rows in probe.items():
        training = role == "train"
        raw, labels = original.training_generator(tf, rows, training)[0]
        assert raw.shape == (9, 224, 224, 3) and labels.shape == (9, 3)
        for method in METHODS:
            generator = attach_transform(original.training_generator(tf, rows, training), method, training, seed)
            images, same_labels = generator[0]
            transform = input_transform(method, training, seed)
            expected = np.stack([transform(image) for image in raw]) if transform else raw
            np.testing.assert_allclose(images, expected, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(same_labels, labels)
            assert np.isfinite(images).all() and 0 <= images.min() <= images.max() <= 255
        if training:
            assert not np.array_equal(images, raw)
        else:
            forward_input = raw[:1]
            np.testing.assert_array_equal(images, raw)
    assert INITIAL_WEIGHTS.is_file()
    _, model = original.build_model(tf)
    probabilities = model(forward_input, training=False).numpy()
    assert probabilities.shape == (1, 3) and np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    return {"real_train_crops_checked": 9, "real_validation_crops_checked": 9, "inference_probe": True,
            "cached_initial_weights_sha256": sha(INITIAL_WEIGHTS)}


def prepare():
    versions = runtime_versions()
    folds = verify_folds()
    print(f"Verified {len(folds)} unadjusted folds and archived test memberships", flush=True)
    files = verify_crop_files()
    print(f"Verified {files['verified_crop_files']} crop hashes", flush=True)
    baseline = verify_metric_replay()
    probe = validation_probe()
    jobs = [
        {**fold, "method": method, "id": f"{method}/{fold['protocol']}/{fold['species_code']}_{fold['direction']}"}
        for method in METHODS for fold in folds
    ]
    assert len({job["id"] for job in jobs}) == len(jobs) == 120
    plan = {
        "runtime": versions, "input_hashes": fixed_input_hashes(), "code_hashes": code_hashes(),
        "counts": SUMMARY_COUNT, "lighting_parameters": PARAMETERS, "jobs": jobs,
    }
    if PLAN.exists() and any(HERE.glob("runs/*/*/*/completed.json")):
        assert read_json(PLAN) == plan, "The existing completed E4 fits belong to a different plan"
    write(PLAN, plan)
    write(HERE / "preflight.json", {
        "verified_utc": stamp(), "status": "passed", "plan_sha256": sha(PLAN), "job_count": len(jobs),
        "baseline_folds_verified": len(folds), "baseline_replay_metrics": baseline,
        "input_files": files, "loader_probe": probe, "new_fits_started_by_preflight": 0,
    })
    report("prepared", completed_fits=count_records(jobs, "completed.json"), total_fits=len(jobs))


def load_plan():
    plan = read_json(PLAN)
    assert plan["code_hashes"] == code_hashes(), "E4 code or protocol changed after preparation"
    assert plan["runtime"] == runtime_versions(), "The prepared runtime differs from the current runtime"
    return plan


def count_records(jobs, name):
    return sum((job_directory(job) / name).is_file() for job in jobs)


def verified_partitions(job):
    parts, _, frozen = split_members(job["protocol"], job["species_code"], job["direction"])
    assert all(job[key] == value for key, value in frozen.items()), job["id"]
    return parts


def verify_input_bytes(rows):
    for row in rows:
        assert sha(row["crop_path"]) == row["crop_png_sha256"], row["crop_id"]


def verify_fit(job, directory):
    record = read_json(directory / "completed.json")
    assert record["job_id"] == job["id"] and record["plan_sha256"] == sha(PLAN), directory
    assert sha(directory / "final.keras") == record["model_sha256"], directory
    return record


def train(job, parts, directory):
    training, validation = parts["train"], parts["validation"]
    for rows in (training, validation):
        verify_input_bytes(rows)
    tf = tensorflow()
    rng_seed = augmentation_seed(job["protocol"], job["species_code"], job["direction"])
    train_gen = attach_transform(original.training_generator(tf, training, True), job["method"], True, rng_seed)
    validation_gen = attach_transform(original.training_generator(tf, validation, False), job["method"], False)
    weights = {int(label): weight for label, weight in job["class_weights"].items()}
    attempt = directory / "attempts" / str(time.time_ns())
    attempt.mkdir(parents=True)
    write(attempt / "started.json", {"job_id": job["id"], "started_utc": stamp(), "pid": os.getpid()})
    base, model = original.build_model(tf)
    stages = []

    class EpochLog(tf.keras.callbacks.Callback):
        def __init__(self, stage):
            super().__init__()
            self.stage = stage

        def on_epoch_end(self, epoch, logs=None):
            stats = {key: float(value) for key, value in (logs or {}).items()}
            assert all(math.isfinite(v) for v in stats.values()), (job["id"], self.stage, epoch)
            row = {"job_id": job["id"], "stage": self.stage, "epoch": epoch + 1, "metrics": stats}
            with (attempt / "epochs.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

    for stage in ("head", "fine"):
        started = time.monotonic()
        best = attempt / f"{stage}_best.weights.h5"
        original.compile_stage(tf, base, model, stage)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss", save_best_only=True, save_weights_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0),
            EpochLog(stage),
        ]
        history = model.fit(train_gen, validation_data=validation_gen, epochs=15, class_weight=weights,
                            callbacks=callbacks, verbose=0)
        stages.append({"stage": stage, "epochs_run": len(history.epoch),
                       "best_validation_loss": float(np.min(history.history["val_loss"])),
                       "best_validation_loss_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                       "elapsed_seconds": time.monotonic() - started})
        write(attempt / "stages.json", stages)

    examples = validation_gen[0][0][:4]
    reference = model(examples, training=False).numpy()
    model.load_weights(attempt / "fine_best.weights.h5")
    np.testing.assert_allclose(model(examples, training=False).numpy(), reference, rtol=1e-5, atol=1e-5)
    saved_model = tf.keras.models.clone_model(model)
    saved_model.set_weights(model.get_weights())
    staged_model = attempt / "final.keras"
    saved_model.save(staged_model)
    reloaded = tf.keras.models.load_model(staged_model, compile=False)
    np.testing.assert_allclose(reloaded(examples, training=False).numpy(), reference, rtol=1e-5, atol=1e-5)
    final = directory / "final.keras"
    staged_model.replace(final)
    write(directory / "completed.json", {
        "job_id": job["id"], "plan_sha256": sha(PLAN), "model_sha256": sha(final),
        "completed_utc": stamp(), "stages": stages, "augmentation_seed": rng_seed,
        "attempt": str(attempt.relative_to(HERE)),
    })
    for stage in ("head", "fine"):
        (attempt / f"{stage}_best.weights.h5").unlink()


def evaluate(job, parts, directory):
    fit = verify_fit(job, directory)
    test = parts["test"]
    verify_input_bytes(test)
    tf = tensorflow()
    model = tf.keras.models.load_model(directory / "final.keras", compile=False)
    transform = input_transform(job["method"], False)

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
    def predict(batch):
        return model(batch, training=False)

    by_photo = defaultdict(list)
    crop_output = directory / "crop_predictions.tmp"
    with crop_output.open("w", encoding="utf-8") as output:
        for offset in range(0, len(test), BATCH_SIZE):
            batch = test[offset : offset + BATCH_SIZE]
            arrays = []
            for row in batch:
                with Image.open(row["crop_path"]) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
                assert rgb.shape == (224, 224, 3), row["crop_id"]
                arrays.append(transform(rgb) if transform else rgb)
            scores = predict(np.stack(arrays)).numpy().astype(float)
            assert scores.shape == (len(batch), len(LABELS)) and np.isfinite(scores).all()
            np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-5)
            for row, prob in zip(batch, scores, strict=True):
                record = {key: row[key] for key in SOURCE_FIELDS}
                record.update(crop_id=row["crop_id"], fold=job["direction"],
                              probabilities=prob.tolist(), prediction_index=int(prob.argmax()))
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                by_photo[row["source_id"]].append(record)
    crop_output.replace(directory / "crop_predictions.jsonl")

    photo_output = directory / "source_predictions.tmp"
    with photo_output.open("w", encoding="utf-8") as output:
        for _, leaves in sorted(by_photo.items()):
            record = {key: leaves[0][key] for key in SOURCE_FIELDS}
            probabilities = np.mean([r["probabilities"] for r in leaves], axis=0)
            record.update(fold=job["direction"], leaf_crops=len(leaves),
                          probabilities=probabilities.tolist(), prediction_index=int(probabilities.argmax()))
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    photo_output.replace(directory / "source_predictions.jsonl")
    write(directory / "evaluated.json", {
        "job_id": job["id"], "plan_sha256": sha(PLAN), "model_sha256": fit["model_sha256"],
        "source_predictions_sha256": sha(directory / "source_predictions.jsonl"),
        "crop_predictions_sha256": sha(directory / "crop_predictions.jsonl"),
        "test_photos_scored": len(by_photo), "test_crops_scored": len(test), "completed_utc": stamp(),
    })


def worker(job, phase):
    directory = job_directory(job)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if committed(job, phase):
            return
        parts = verified_partitions(job)
        (train if phase == "training" else evaluate)(job, parts, directory)


def committed(job, phase):
    directory = job_directory(job)
    if phase == "training":
        if not (directory / "completed.json").is_file():
            return False
        verify_fit(job, directory)
        return True
    if not (directory / "evaluated.json").is_file():
        return False
    record = read_json(directory / "evaluated.json")
    fit = verify_fit(job, directory)
    assert record["model_sha256"] == fit["model_sha256"] and record["plan_sha256"] == fit["plan_sha256"]
    assert record["job_id"] == job["id"]
    for kind in ("crop", "source"):
        assert sha(directory / f"{kind}_predictions.jsonl") == record[f"{kind}_predictions_sha256"]
    return True


def queue(resume):
    with (HERE / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            PAUSE.unlink(missing_ok=True)
        plan = load_plan()
        assert read_json(HERE / "preflight.json")["plan_sha256"] == sha(PLAN)
        assert plan["input_hashes"] == fixed_input_hashes(), "Original data, weights or reference outputs changed"
        jobs = plan["jobs"]
        for phase in ("training", "evaluation"):
            for job in jobs:
                counts = {"completed_fits": count_records(jobs, "completed.json"),
                          "completed_evaluations": count_records(jobs, "evaluated.json"), "total_fits": len(jobs)}
                if PAUSE.exists():
                    report("paused", **counts)
                    return
                if committed(job, phase):
                    continue
                check_space()
                directory = job_directory(job)
                directory.mkdir(parents=True, exist_ok=True)
                log = directory / f"{phase}.log"
                report(phase, current_job=job["id"], log=str(log), **counts)
                command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "_worker", "--phase", phase,
                           "--job", job["id"]]
                with log.open("a", encoding="utf-8") as handle:
                    result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, cwd=POST.parent)
                if result.returncode:
                    report("error", current_job=job["id"], log=str(log), exit_code=result.returncode, **counts)
                    raise SystemExit(result.returncode)
                assert committed(job, phase), job["id"]
        if PAUSE.exists():
            report("paused", completed_fits=len(jobs), completed_evaluations=len(jobs), total_fits=len(jobs))
            return
        summary = summarize_run(plan, job_directory)
        report("complete", completed_fits=len(jobs), completed_evaluations=len(jobs), total_fits=len(jobs), summary=str(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "status", "start", "pause", "resume", "_worker"))
    parser.add_argument("--phase", choices=("training", "evaluation"))
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.action == "prepare":
        with (HERE / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare()
    elif args.action == "status":
        snapshot = read_json(STATUS) if STATUS.exists() else {"state": "not_prepared"}
        if PLAN.is_file():
            jobs = read_json(PLAN)["jobs"]
            snapshot.update(completed_fits=count_records(jobs, "completed.json"),
                            completed_evaluations=count_records(jobs, "evaluated.json"),
                            pause_requested=PAUSE.exists())
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    elif args.action == "pause":
        PAUSE.write_text(stamp() + "\n")
        print("Pause requested. The queue will finish the current model or evaluation before pausing.", flush=True)
    elif args.action == "_worker":
        plan = load_plan()
        job, = [job for job in plan["jobs"] if job["id"] == args.job]
        assert args.phase
        worker(job, args.phase)
    else:
        queue(resume=args.action == "resume")


if __name__ == "__main__":
    main()
