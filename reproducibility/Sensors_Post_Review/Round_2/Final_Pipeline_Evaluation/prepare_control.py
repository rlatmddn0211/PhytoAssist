"""Verify the matched control and rebuild only the contaminated development assignments."""

from collections import Counter, defaultdict
from datetime import date
import hashlib
from pathlib import Path

from protocol import HERE, LOCK, frozen_write, primary

OUT = HERE / "paired_control"
FOLD_MATCH = {"L_to_B": "A_to_B", "B_to_L": "B_to_A"}
SIX = primary.POST / "R1_Comment1_SixClass_RandomControl_20261112"
SUITE = primary.POST / "All15_Experiments_20261115"
RECIPES = (
    (SIX, SIX / "manifests"),
    (SUITE / "03_image_random_control", primary.POST / "R1_Comment1_All15_Data_20261115" / "manifests"),
)


def source_groups(crop_ids, crops):
    out = defaultdict(list)
    for crop_id in crop_ids:
        crop = crops[crop_id]
        out[crop["source_id"]].append(crop)
    return out


def cell(crops):
    row = crops[0]
    return (row["species_code"], row["label"], row["group"], row.get("primary_cohort"),
            row.get("sparse_availability_pool"), len(crops))


def role_signature(groups):
    return Counter(cell(crops) for crops in groups.values())


def distance(origin, alternative):
    origin_date = date.fromisoformat(origin["date"])
    alternative_date = date.fromisoformat(alternative["date"])
    return (origin["view"] != alternative["view"], abs((origin_date - alternative_date).days),
            hashlib.sha256(f'PhytoAssist-R2:{origin["source_id"]}:{alternative["source_id"]}'.encode()).hexdigest())


def minimal(crop, source):
    result = {k: crop[k] for k in ("crop_id", "crop_path", "crop_png_sha256", "label", "label_index", "source_id")}
    result.update(source_image_sha256=source["image_sha256"], source_bytes=source["source_bytes"],
                  source_zip_crc=source["source_zip_crc"])
    return result


def prepare():
    OUT.mkdir(exist_ok=True)
    settings = primary.read_json(LOCK)
    test = list(primary.rows(primary.TEST))
    assert settings["test_sha256"] == primary.file_hash(primary.TEST) and len(test) == 1800
    test_ids = {r["source_id"] for r in test}
    test_hashes = {r["image_sha256"] for r in test}
    test_crc = {(r["image_bytes"], r["image_zip_crc"]) for r in test}
    control_to_holdout = {f"{code}_{dest}": f"{code}_{src}" for code in primary.CODES for src, dest in FOLD_MATCH.items()}
    learned, unchanged, replacements = {}, {}, []
    membership = {}
    for base, root in RECIPES:
        stored_lock = base / "run_lock.json"
        old_config = primary.read_json(stored_lock)
        source_manifest, crop_manifest = (root / k for k in ("prepared_sources.jsonl", "crops.jsonl"))
        if "crop_manifest_sha256" in old_config:
            assert primary.file_hash(crop_manifest) == old_config["crop_manifest_sha256"]
            assert primary.file_hash(source_manifest) == old_config["source_manifest_sha256"]
            assert old_config["same_common_training_implementation_as_reference"]
        else:
            assert primary.file_hash(crop_manifest) == old_config["input_hashes"]["manifests/crops.jsonl"]
            assert primary.file_hash(source_manifest) == old_config["input_hashes"]["manifests/prepared_sources.jsonl"]
            match = primary.read_json(SUITE / "02_environment_holdout" / "run_lock.json")
            assert all(old_config[k] == match[k] for k in ("architecture", "training", "input_preparation"))
        sources = {r["source_id"]: r for r in primary.rows(source_manifest)}
        crops = {r["crop_id"]: r for r in primary.rows(crop_manifest)}
        by_source = source_groups(crops, crops)
        banned = {sid for sid, row in sources.items() if sid in test_ids or row["image_sha256"] in test_hashes
                  or (row["source_bytes"], row["source_zip_crc"]) in test_crc}
        alternatives = defaultdict(list)
        for sid, group in by_source.items():
            if sid not in banned:
                alternatives[cell(group)].append(sid)
        config_hash = primary.file_hash(stored_lock)
        for receipt_path in sorted((base / "models").glob("*/completed.json")):
            receipt = primary.read_json(receipt_path)
            name = receipt["name"]
            checkpoint = receipt_path.with_name("final.keras")
            assert name not in membership
            assert receipt["run_lock_sha256"] == config_hash
            assert tuple(receipt["class_order"]) == primary.STATE_ORDER
            assert primary.file_hash(checkpoint) == receipt["model_sha256"]
            holdout = settings["treatment_models"][control_to_holdout[name]]
            assert primary.file_hash(Path(holdout["path"])) == holdout["sha256"]
            match = primary.read_json(Path(holdout["path"]).with_name("completed.json"))
            assert all(receipt[k] == match[k] for k in ("n_train_crops", "n_validation_crops"))
            lists = {role: receipt[f"{role}_crop_ids"] for role in ("train", "validation")}
            groups = {role: source_groups(crop_ids, crops) for role, crop_ids in lists.items()}
            assert not groups["train"].keys() & groups["validation"].keys()
            used = set(groups["train"]) | set(groups["validation"])
            overlaps = {role: sorted(found.keys() & banned) for role, found in groups.items()}
            membership[name] = {"overlaps_before": {role: len(ids) for role, ids in overlaps.items()},
                                "holdout_fold": control_to_holdout[name],
                                "n_train_crops": receipt["n_train_crops"], "n_validation_crops": receipt["n_validation_crops"],
                                "source_and_crop_membership_after_overlap": 0}
            if not any(overlaps.values()):
                unchanged[name] = {"path": str(checkpoint), "sha256": receipt["model_sha256"],
                                   "development_receipt_sha256": primary.file_hash(receipt_path)}
                continue
            chosen = {}
            occupied_hashes = {sources[sid]["image_sha256"] for sid in used}
            for role, overlap in overlaps.items():
                for sid in overlap:
                    original_group = groups[role][sid]
                    choices = sorted(alternatives[cell(original_group)],
                                     key=lambda option: distance(original_group[0], by_source[option][0]))
                    chosen_id = next(option for option in choices if option not in used
                                     and sources[option]["image_sha256"] not in occupied_hashes
                                     and all(Path(r["crop_path"]).is_file() for r in by_source[option]))
                    used.add(chosen_id)
                    occupied_hashes.add(sources[chosen_id]["image_sha256"])
                    old_leaves = sorted(original_group, key=lambda r: (r["annotation_index"], r["crop_id"]))
                    new_leaves = sorted(by_source[chosen_id], key=lambda r: (r["annotation_index"], r["crop_id"]))
                    assert len(old_leaves) == len(new_leaves)
                    chosen.update({old["crop_id"]: new["crop_id"] for old, new in zip(old_leaves, new_leaves)})
                    replacements.append({"model": name, "role": role, "removed_source_id": sid,
                                         "replacement_source_id": chosen_id, "setup": original_group[0]["group"],
                                         "treatment": original_group[0]["label"], "crop_count": len(old_leaves)})
            for role in lists:
                clean_ids = [chosen.get(cid, cid) for cid in lists[role]]
                clean = source_groups(clean_ids, crops)
                assert not clean.keys() & banned
                assert len(clean_ids) == len(lists[role]) == len(set(clean_ids))
                assert role_signature(clean) == role_signature(groups[role])
                groups[role] = clean
                lists[role] = clean_ids
            assert not groups["train"].keys() & groups["validation"].keys()
            rows = {role: [minimal(crops[cid], sources[crops[cid]["source_id"]]) for cid in crop_ids]
                    for role, crop_ids in lists.items()}
            folder = OUT / "models" / name
            folder.mkdir(parents=True, exist_ok=True)
            plan = folder / "development.json"
            frozen_write(plan, {"name": name, "class_order": list(primary.STATE_ORDER), "source_membership": rows,
                                "test_sha256": settings["test_sha256"], "prior_receipt_sha256": primary.file_hash(receipt_path)})
            learned[name] = {"development_path": str(plan), "development_sha256": primary.file_hash(plan),
                             "prior_receipt": str(receipt_path), "prior_model_sha256": receipt["model_sha256"]}

    assert set(membership) == set(control_to_holdout) == set(learned) | set(unchanged)
    assert len(learned) == 10 and len(unchanged) == 20 and len(replacements) == 10
    assert Counter(r["role"] for r in replacements) == {"train": 8, "validation": 2}
    frozen_write(OUT / "training_plan.json", {
        "evaluation_protocol_sha256": primary.file_hash(LOCK), "test_sha256": settings["test_sha256"],
        "previous_control_checkpoints": 30, "photo_matches_before": len({r["removed_source_id"] for r in replacements}),
        "control_fit_again": learned, "control_reuse": unchanged, "membership_audit": membership,
        "replacements": replacements, "fold_match": FOLD_MATCH,
        "recipe": "Use the shared frozen MobileNetV3Large recipe from the matched location split",
    })
    print("Matched control plan: 10 fits, 20 previously proven checkpoints. All-input same setup/treatment/crop counts verified.",
          flush=True)


if __name__ == "__main__":
    prepare()
