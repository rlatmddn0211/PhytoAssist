"""Fit the ten corrected random-control checkpoints with the original matched training recipe."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / "paired_control"
POST = HERE.parents[1]
RECIPE = POST / "R1_Comment1_SixClass_LOEO_20261112" / "scripts"
PAUSE = HERE / "pause.request"
MIN_FREE = 8 * 1024 ** 3


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open("rb") as handler:
        return hashlib.file_digest(handler, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def check_space():
    if shutil.disk_usage(HERE).free < MIN_FREE:
        raise OSError("Free disk space reached the evaluation reserve; completed models are intact")


def fit(plan, name):
    import numpy as np
    import setuptools
    sys.path.insert(0, str(RECIPE))
    import common as recipe

    folder = OUT / "models" / name
    old_plan = plan["control_fit_again"][name]
    development = Path(old_plan["development_path"])
    assert digest(development) == old_plan["development_sha256"]
    done, save = folder / "completed.json", folder / "final.keras"
    with (folder / "fit.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if done.exists():
            assert read(done)["model_sha256"] == digest(save)
            assert read(done)["development_sha256"] == digest(development)
            return
        check_space()
        if PAUSE.exists():
            raise SystemExit(75)
        manifest = read(development)
        assert recipe.LABELS == manifest["class_order"]
        train = manifest["source_membership"]["train"]
        validation = manifest["source_membership"]["validation"]
        train_ids, val_ids = ({r["source_id"] for r in group} for group in (train, validation))
        assert train_ids.isdisjoint(val_ids)
        for row in train + validation:
            assert recipe.LABELS[row["label_index"]] == row["label"]
            assert digest(row["crop_path"]) == row["crop_png_sha256"], row["crop_id"]
        frequencies = Counter(row["label_index"] for row in train)
        class_weights = {label: len(train) / (3 * n) for label, n in frequencies.items()}
        attempt = folder / str(time.time_ns())
        attempt.mkdir()
        tf = recipe.configure_tf(False)
        if not tf.config.list_physical_devices("GPU"):
            raise RuntimeError("The matched training runtime could not initialise TensorFlow Metal")
        generator = recipe.training_generator(tf, train, augment=True)
        validator = recipe.training_generator(tf, validation, augment=False)
        assert generator.samples == len(train) and validator.samples == len(validation)
        assert generator.class_indices == dict(zip(recipe.LABELS, range(3)))
        started = time.monotonic()

        class Progress(tf.keras.callbacks.Callback):
            def __init__(self, stage):
                super().__init__()
                self.stage = stage
                self.epoch = 0
                self.updated = 0

            def update(self, batch):
                self.updated = time.monotonic()
                write(folder / "progress.json", {"status": "fitting", "model": name, "stage": self.stage,
                      "epoch": self.epoch, "batch": batch, "batches_per_epoch": math.ceil(len(train) / 32),
                      "elapsed_seconds": self.updated - started, "pid": os.getpid(), "at_utc": stamp()})

            def pause(self, batch):
                if PAUSE.exists():
                    write(folder / "progress.json", {"status": "paused", "model": name, "stage": self.stage,
                          "epoch": self.epoch, "batch": batch, "pid": os.getpid(), "at_utc": stamp()})
                    while PAUSE.exists():
                        os.kill(os.getpid(), signal.SIGSTOP)
                    self.update(batch)

            def on_epoch_begin(self, epoch, logs=None):
                self.epoch = epoch + 1
                self.update(0)
                self.pause(0)

            def on_train_batch_end(self, batch, logs=None):
                if logs and not np.isfinite(logs["loss"]):
                    raise RuntimeError("Non-finite training loss")
                self.pause(batch + 1)
                if time.monotonic() - self.updated >= 15:
                    self.update(batch + 1)

            def on_epoch_end(self, epoch, logs=None):
                check_space()
                values = {key: float(value) for key, value in logs.items()}
                assert all(np.isfinite(value) for value in values.values())
                row = {"model": name, "stage": self.stage, "epoch": epoch + 1, **values}
                with (attempt / "epochs.jsonl").open("a") as handler:
                    handler.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)

        base, model = recipe.build_model(tf)
        stages = {}
        for stage in ("head", "fine"):
            recipe.compile_stage(tf, base, model, stage)
            path = attempt / f"{stage}_best.weights.h5"
            callbacks = [
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                                   save_weights_only=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=3, verbose=0),
                Progress(stage),
            ]
            history = model.fit(generator, validation_data=validator, epochs=15, class_weight=class_weights,
                                callbacks=callbacks, verbose=0).history
            stages[stage] = {
                "epochs_run": len(history["loss"]), "best_val_loss_epoch": int(np.argmin(history["val_loss"])) + 1,
                "history": {k: [float(x) for x in v] for k, v in history.items()},
            }
        sample = validator[0][0][:4]
        reference = model(sample, training=False).numpy()
        model.load_weights(attempt / "fine_best.weights.h5")
        np.testing.assert_allclose(model(sample, training=False).numpy(), reference, atol=1e-5, rtol=1e-5)
        inference = tf.keras.models.clone_model(model)
        inference.set_weights(model.get_weights())
        tmp = folder / "final.tmp.keras"
        inference.save(tmp)
        verified = tf.keras.models.load_model(tmp, compile=False)
        np.testing.assert_allclose(verified(sample, training=False).numpy(), reference, atol=1e-5, rtol=1e-5)
        tmp.replace(save)
        write(done, {"name": name, "path": str(save), "model_sha256": digest(save),
              "development_sha256": digest(development), "training_plan_sha256": digest(OUT / "training_plan.json"),
              "common_training_implementation_sha256": digest(RECIPE / "common.py"),
              "train_source_n": len(train_ids), "validation_source_n": len(val_ids), "train_crop_n": len(train),
              "validation_crop_n": len(validation), "class_weights": class_weights, "class_order": recipe.LABELS,
              "test_sha256": manifest["test_sha256"], "training_and_validation_seed": 42,
              "stages": stages, "saved_model_development_prediction_parity": True,
              "elapsed_seconds": time.monotonic() - started, "completed_at_utc": stamp()})
        for stage in ("head", "fine"):
            (attempt / f"{stage}_best.weights.h5").unlink()
        write(folder / "progress.json", {"status": "complete", "model": name, "at_utc": stamp()})
        print("FOLD_COMPLETE", name, time.monotonic() - started, flush=True)


def queue(plan):
    with (OUT / "training.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = sorted(plan["control_fit_again"])
        for name in names:
            completed = [s for s in names if (OUT / "models" / s / "completed.json").is_file()]
            if PAUSE.exists():
                raise SystemExit(75)
            write(OUT / "training_progress.json", {"current_model": name, "completed": completed,
                                                  "total": len(names), "updated_at_utc": stamp()})
            subprocess.run([sys.executable, "-B", str(Path(__file__)), "--model", name], check=True)
        write(OUT / "training_progress.json", {"completed": names, "total": len(names), "updated_at_utc": stamp()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model")
    args = cli.parse_args()
    plan = read(OUT / "training_plan.json")
    assert plan["evaluation_protocol_sha256"] == digest(HERE / "protocol.json")
    if args.model:
        fit(plan, args.model)
    else:
        queue(plan)
