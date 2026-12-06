"""Inventory and output-independent sample selection; no inference or training."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
POST = HERE.parent
SUITE = POST / "All15_Experiments_20261115"
DATA = POST / "R1_Comment1_All15_Data_20261115"
OLD_CODES = {"03", "08", "10", "13", "14", "15"}
SEED = 20261116


def read_rows(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rank(source_id, salt):
    return hashlib.sha256(f"{SEED}|{salt}|{source_id}".encode()).hexdigest()


def select_dates_first(rows, limit, salt):
    by_date = defaultdict(list)
    for row in rows:
        by_date[row["date"]].append(row)
    for day in by_date:
        by_date[day].sort(key=lambda r: rank(r["source_id"], salt))
    dates = sorted(by_date)
    if len(dates) >= limit:
        selected_dates = [dates[round(i * (len(dates) - 1) / (limit - 1))]
                          for i in range(limit)]
        return [by_date[day][0] for day in selected_dates]
    selected = []
    depth = 0
    while len(selected) < min(limit, len(rows)):
        for day in dates:
            if depth < len(by_date[day]):
                selected.append(by_date[day][depth])
                if len(selected) == min(limit, len(rows)):
                    break
        depth += 1
    return selected


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    source_path = DATA / "manifests/prepared_sources.jsonl"
    crop_path = DATA / "manifests/crops.jsonl"
    pred_paths = {
        "holdout": SUITE / "02_environment_holdout/results/all_source_predictions.jsonl",
        "random": SUITE / "03_image_random_control/results/all_source_predictions.jsonl",
    }
    sources, crops = read_rows(source_path), read_rows(crop_path)
    preds = {k: {r["source_id"]: r for r in read_rows(p)} for k, p in pred_paths.items()}
    assert preds["holdout"].keys() == preds["random"].keys()
    by_source = defaultdict(list)
    for r in crops:
        assert Path(r["crop_path"]).is_file(), r["crop_path"]
        by_source[r["source_id"]].append(r)
    assert set(by_source) == set(preds["holdout"])
    eligible = [r for r in sources if r["source_id"] in by_source]
    groups = defaultdict(list)
    for r in eligible:
        groups[r["group"]].append(r)
    assert len(groups) == 90
    cam = []
    mask_ids = set()
    for group, rows in sorted(groups.items()):
        selected = select_dates_first(rows, 5, "cam")
        mask_ids.update(r["source_id"] for r in select_dates_first(selected, 2, "mask"))
        for r in selected:
            sid = r["source_id"]
            row = {k: r[k] for k in ["source_id", "species_code", "plant_name", "group",
                                      "place", "date", "view", "label", "label_index"]}
            row.update(
                crop_ids=sorted(c["crop_id"] for c in by_source[sid]),
                holdout_model_id=r["species_code"] + "_" + preds["holdout"][sid]["fold"],
                random_model_id=r["species_code"] + "_" + preds["random"][sid]["fold"],
                original_export_name=r["plant_name"],
                selected_without_prediction_outcome=True,
            )
            cam.append(row)
    mask = [r for r in cam if r["source_id"] in mask_ids]
    assert len({r["source_id"] for r in cam}) == len(cam)
    assert set(mask_ids) <= {r["source_id"] for r in cam}
    models = []
    for kind, stage, old, folds in [
        ("holdout", "02_environment_holdout", "R1_Comment1_SixClass_LOEO_20261112", ["L_to_B", "B_to_L"]),
        ("random", "03_image_random_control", "R1_Comment1_SixClass_RandomControl_20261112", ["A_to_B", "B_to_A"]),
    ]:
        for code in [f"{i:02d}" for i in range(1, 16)]:
            for fold in folds:
                base = POST / old if code in OLD_CODES else SUITE / stage
                directory = base / "models" / (code + "_" + fold)
                model = directory / "final.keras"
                assert model.is_file(), model
                completed = json.loads((directory / "completed.json").read_text())
                models.append({
                    "kind": kind, "model_id": code + "_" + fold, "path": str(model),
                    "completed_record": str(directory / "completed.json"),
                    "recorded_sha256": completed.get("model_sha256"),
                    "sha256_recheck_required_before_inference": True,
                })
    original_audit = POST / "R1_Comment3_E2E_20261112/evidence/runtime_asset_audit.json"
    audit = json.loads(original_audit.read_text())
    original_models = []
    for m in audit["saved_models"]:
        if m["name"] == "plant_identifier":
            continue
        path = original_audit.parents[1] / "repository" / m["path"]
        original_models.append({"name": m["name"], "path": str(path),
                                "saved_model_pb_exists": (path / "saved_model.pb").is_file(),
                                "gradient_and_intermediate_access": "not_yet_checked",
                                "asset_file_hashes_reference": str(original_audit)})
    files = [source_path, crop_path, *pred_paths.values(), original_audit,
             SUITE / "03_image_random_control/assignments.jsonl"]
    inventory = {
        "status": "design_only_no_new_inference", "date": "2026-11-16",
        "selected_sources": len(sources), "scored_sources": len(eligible),
        "unscored_sources": len(sources) - len(eligible), "available_crop_files": len(crops),
        "crop_existence_verified": True, "all_crop_hashes_rechecked_this_design_turn": False,
        "setup_groups": len(groups), "comparison_models": models,
        "original_exports": original_models,
        "representative_cam_sources": len(cam),
        "representative_cam_crops": sum(len(r["crop_ids"]) for r in cam),
        "mask_sources": len(mask), "mask_crops": sum(len(r["crop_ids"]) for r in mask),
        "cam_counts_by_group": dict(sorted(Counter(r["group"] for r in cam).items())),
        "mask_counts_by_group": dict(sorted(Counter(r["group"] for r in mask).items())),
        "unscored_source_ids": [r["source_id"] for r in sources if r["source_id"] not in by_source],
        "input_hashes": {str(p): sha(p) for p in files},
        "source_archive_example_accessible": Path(crops[0]["image_archive"]).is_file(),
        "local_free_bytes_at_design": shutil.disk_usage(HERE).free,
    }
    config = {
        "status": "post_hoc_design_frozen_before_new_explanatory_outputs",
        "seed": SEED, "class_order": ["normal", "overwatered", "underwatered"],
        "input_size": [224, 224, 3], "input_rgb_range": [0, 255],
        "model_preprocessing": "reuse_existing_embedded_preprocessing",
        "probability_analysis": ["per_class_score_distributions", "one_vs_rest_auroc",
                                 "reference_probability_margin", "confusion", "entropy"],
        "source_feature_reference": "existing_validation_marked_as_model_selection_data",
        "feature_layer": "global_average_pooling_before_classifier_dropout",
        "cam_layer": "last_backbone_spatial_activation_before_global_average_pooling",
        "cam_target": "predicted_and_reference_pre_softmax_logits",
        "cam_sampling": "5_per_setup_evenly_spaced_recorded_dates_then_stable_id_hash",
        "mask_sampling": "2_per_setup_from_cam_sample_dates_first_then_stable_id_hash",
        "prediction_outcome_used_for_representative_selection": False,
        "masks": ["leaf_tissue", "other_plant_tissue", "external_background"],
        "mask_fill_controls": ["source_reference_rgb_mean", "strong_blur"],
        "mask_quality": "human_verified_before_CAM_overlay_inspection",
        "retrain_or_tune_using_test": False,
        "original_export_cam_requires_forward_parity": True,
        "sampling_unit": "source_photo_keep_all_linked_leaf_crops",
        "summary_unit": "species_and_direction_with_setup_date_counts",
        "minimum_local_free_bytes": 2 * 1024 ** 3,
        "maximum_new_cache_and_result_bytes": 512 * 1024 ** 2,
        "resume_unit": "species_fold_and_stage_with_model_input_hashes",
    }
    write_rows(HERE / "cam_sample_manifest.jsonl", cam)
    write_rows(HERE / "mask_sample_manifest.jsonl", mask)
    write_json(HERE / "inventory.json", inventory)
    write_json(HERE / "analysis_config.json", config)
    print(json.dumps({k: inventory[k] for k in [
        "status", "selected_sources", "scored_sources", "available_crop_files",
        "setup_groups", "representative_cam_sources", "representative_cam_crops",
        "mask_sources", "mask_crops"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
