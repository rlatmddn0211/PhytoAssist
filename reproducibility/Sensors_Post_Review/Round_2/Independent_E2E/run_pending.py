"""Run the independent evaluation stages sequentially on one Mac."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time

from freeze_test import CODES, ROOT, write_json


FREE_RESERVE = 8 * 1024 ** 3
WHOLE_RECEIPT = ROOT / "whole_plant_model" / "completed.json"
TENSORFLOW_METAL = ROOT.parent.parent / "R1_Comment1_SixClass_LOEO_20261112" / ".venv" / "bin" / "python"
STAGES = (
    ("whole_plant", "train_whole_plant.py", "--train"),
    ("species_prepare", "train_species.py", "prepare"),
    ("species_fit", "train_species.py", "fit"),
    ("calibrate", "evaluate.py", "calibrate"),
    ("leaf_detectors", "train_leaf_detectors.py", "--batch", "2"),
    ("independent_test", "evaluate.py", "evaluate"),
)


def status(stage, state, **fields):
    write_json(ROOT / "queue_status.json", {"stage": stage, "state": state, "pid": os.getpid(),
                                             "unix_time": time.time(), "free_bytes": shutil.disk_usage(ROOT).free,
                                             **fields})


def check(stage):
    if (ROOT / "pause.request").exists():
        status(stage, "paused")
        raise SystemExit(75)
    if shutil.disk_usage(ROOT).free < FREE_RESERVE:
        status(stage, "storage_reserve")
        raise OSError("The free-space reserve for this experiment was reached")


def wait_for_running_whole_plant():
    progress = ROOT / "whole_plant_model" / "fit" / "results.csv"
    started = time.time()
    while not WHOLE_RECEIPT.is_file():
        check("whole_plant")
        modified = progress.stat().st_mtime if progress.is_file() else started
        if time.time() - modified > 12 * 60:
            status("whole_plant", "waiting_for_existing_fit_to_be_checked")
            raise RuntimeError("The previous whole-plant training has not recorded a new epoch in 12 minutes")
        status("whole_plant", "waiting_for_existing_fit", last_epoch_log_timestamp=modified)
        time.sleep(10)


def wait_for_existing_species_preparation():
    journal = ROOT / "species_model" / "crop_journal.jsonl"
    opened_at = time.time()
    with (ROOT / "species_process.lock").open("a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                check("species_prepare")
                prepared_at = journal.stat().st_mtime if journal.is_file() else opened_at
                if time.time() - prepared_at > 12 * 60:
                    status("species_prepare", "waiting_for_existing_crop_job_to_be_checked")
                    raise RuntimeError("The prior crop job has not recorded new photos in 12 minutes")
                status("species_prepare", "waiting_for_existing_crop_job", last_crop_log_timestamp=prepared_at)
                time.sleep(10)


def run(await_existing, separate_leaf_workers):
    environment = dict(os.environ)
    environment.update(YOLO_VERBOSE="False", TF_CPP_MIN_LOG_LEVEL="2", PYTORCH_ENABLE_MPS_FALLBACK="1",
                       YOLO_CONFIG_DIR=str(ROOT / "ultralytics_config"), KERAS_HOME=str(ROOT / "keras_config"))
    if await_existing:
        wait_for_running_whole_plant()
    for stage, filename, *args in STAGES:
        if stage == "species_prepare":
            wait_for_existing_species_preparation()
        check(stage)
        status(stage, "running")
        print(f"Running {stage}", flush=True)
        interpreter = str(TENSORFLOW_METAL) if stage == "species_fit" else sys.executable
        command = [interpreter, "-Bu", str(ROOT / filename), *args]
        commands = [command]
        if stage == "leaf_detectors" and separate_leaf_workers:
            commands = [command + ["--species", code] for code in CODES]
        for worker in commands:
            check(stage)
            exit_status = subprocess.run(worker, env=environment, cwd=ROOT.parent.parent.parent).returncode
            if exit_status:
                status(stage, "paused" if exit_status == 75 else "failed", exit_status=exit_status)
                raise SystemExit(exit_status)
        status(stage, "completed")
    assert (ROOT / "evaluation_summary.json").is_file()
    status("independent_test", "all_stages_completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--await-existing-whole-plant", action="store_true")
    parser.add_argument("--separate-leaf-workers", action="store_true",
                        help="Release the training process and its memory after each plant class.")
    args = parser.parse_args()
    (ROOT / "ultralytics_config").mkdir(exist_ok=True)
    (ROOT / "keras_config").mkdir(exist_ok=True)
    with (ROOT / "queue.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.await_existing_whole_plant, args.separate_leaf_workers)


if __name__ == "__main__":
    main()
