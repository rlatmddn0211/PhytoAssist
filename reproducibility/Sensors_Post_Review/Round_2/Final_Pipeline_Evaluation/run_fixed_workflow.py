"""Replay the fixed PhytoAssist workflow with the publication checkpoint registry."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def checked_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Required run input: {path}")
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def publication_inputs(workspace, compare):
    settings = json.loads((HERE / "workflow-settings.json").read_text())
    manifest = checked_file(workspace / settings["test_manifest"], settings["test_sha256"])
    checked_file(
        HERE.parents[1] / "R1_Comment3_E2E_20261112" / "scheduling_reference.py",
        settings["rule_sha256"],
    )
    for name in ("whole_plant", "species"):
        entry = settings[name]
        entry["path"] = str(checked_file(workspace / entry["path"], entry["sha256"]))
    if compare:
        settings["treatment_models"].update(settings["photo_random_models"])
    for group in ("leaf_models", "treatment_models"):
        for entry in settings[group].values():
            entry["path"] = str(checked_file(workspace / entry["path"], entry["sha256"]))
    return settings, manifest


def replay(settings, manifest, archive_map, output, compare):
    from protocol import primary
    from compare_treatment_locations import FOLD_MATCH, PairedRoute, paired

    class FixedWorkflowRoute(PairedRoute):
        comparing = False

        def probabilities(self, species, inputs):
            if self.comparing:
                return super().probabilities(species, inputs)
            return primary.IndependentRoute.probabilities(self, species, inputs)

    photos = sorted(primary.rows(manifest), key=lambda r: (r["species_code"], r["place"], r["source_id"]))
    if len(photos) != settings["test_n"] or len({r["source_id"] for r in photos}) != len(photos):
        raise ValueError("The manifest must contain the unique frozen test photographs.")
    if sum(r["outside_training_source"] for r in photos) != settings["outside_training_source_n"]:
        raise ValueError("Unexpected count outside the Training Source catalogue.")
    paths = {int(key): archive_map.parent / value for key, value in json.loads(archive_map.read_text()).items()}
    for archive_id in {r["image_archive_id"] for r in photos}:
        if archive_id not in paths or not paths[archive_id].is_file():
            raise FileNotFoundError(f"Supply the image ZIP for archive ID {archive_id} in {archive_map}.")
    output.mkdir(parents=True, exist_ok=False)
    primary.cv2.setNumThreads(1)
    route = FixedWorkflowRoute(settings, settings["tau"])
    baseline, control = [], []
    with ExitStack() as stack:
        reader = primary.ArchiveReader(paths, stack)
        held_out_log = stack.enter_context((output / "location_holdout.jsonl").open("x", buffering=1))
        control_log = stack.enter_context((output / "photo_random.jsonl").open("x", buffering=1)) if compare else None
        for photo in photos:
            payload = reader.read(photo["image_archive_id"], photo["image_member"])
            if sha256(payload).hexdigest() != photo["image_sha256"]:
                raise ValueError(f"Image SHA-256 mismatch: {photo['source_id']}")
            frame = primary.frame_bytes(payload)
            row = primary.evaluate_photo(photo, frame, route, settings["names"])
            baseline.append(row)
            held_out_log.write(primary.encode(row) + "\n")
            if control_log is not None:
                if row["accepted"]:
                    route.comparing = True
                    try:
                        comparison = route.compare(photo, frame, row, settings["names"])
                    finally:
                        route.comparing = False
                else:
                    comparison = {**row, "control_treatment_fold": FOLD_MATCH[photo["treatment_fold"]]}
                control.append(comparison)
                control_log.write(primary.encode(comparison) + "\n")
            if len(baseline) % 100 == 0:
                print(f"Scored {len(baseline)}/{len(photos)} photographs", flush=True)
    result = {
        "threshold": settings["tau"],
        "test_sha256": settings["test_sha256"],
        "location_held_out": primary.aggregate(baseline),
    }
    if control:
        result.update(photo_random=primary.aggregate(control), paired_comparison=paired(baseline, control))
    primary.write_json(output / "metrics.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Root containing the frozen run inputs")
    parser.add_argument("--verify-only", action="store_true", help="Check the manifest and checkpoints without inference")
    parser.add_argument("--compare-photo-random", action="store_true", help="Also use the matched photo-random classifiers")
    parser.add_argument("--archive-map", type=Path, help="JSON mapping archive IDs to the corresponding AI Hub ZIP paths")
    parser.add_argument("--output", type=Path, help="New directory for prediction records and metrics")
    args = parser.parse_args()
    if not args.verify_only and (args.archive_map is None or args.output is None):
        parser.error("inference requires --archive-map and --output")
    settings, manifest = publication_inputs(args.workspace.resolve(), args.compare_photo_random)
    if args.verify_only:
        print(f"Verified the fixed {settings['test_n']:,}-photograph manifest and requested checkpoint hashes.")
    else:
        replay(settings, manifest, args.archive_map.resolve(), args.output, args.compare_photo_random)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
