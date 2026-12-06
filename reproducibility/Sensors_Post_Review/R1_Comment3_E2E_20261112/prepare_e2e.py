"""Freeze a six-class integration audit before any end-to-end predictions."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from scheduling_reference import PARAMETERS, WEIGHTS, verify_against_paper

BASE = Path(__file__).resolve().parent
POST = BASE.parent
SOURCE = POST / "R1_Comment1_SixClass_LOEO_20261112/manifests/selected_sources.jsonl"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if (BASE / "protocol.json").exists():
        raise RuntimeError("Protocol already frozen; do not overwrite after seeing predictions.")
    audit_path = BASE / "evidence/runtime_asset_audit.json"
    audit = json.loads(audit_path.read_text())
    assert audit["completed"] and audit["all_models_executed"]
    groups = defaultdict(list)
    for line in SOURCE.open():
        row = json.loads(line)
        groups[row["group"]].append(row)
    selected = []
    for group, rows in sorted(groups.items()):
        dates = sorted({x["date"] for x in rows})
        assert len(dates) >= 10
        chosen = [dates[(i * (len(dates)-1) + 4)//9] for i in range(10)]
        assert len(set(chosen)) == 10
        for day in chosen:
            for view in ["H", "V"]:
                candidates = [x for x in rows if x["date"] == day and x["view"] == view]
                if not candidates:
                    continue
                selected.append(min(candidates, key=lambda x: (
                    abs(int(x["capture_time"][-4:-2])*60 + int(x["capture_time"][-2:]) - 780), x["source_id"])))
    assert len(selected) == len({x["source_id"] for x in selected}) == 685
    manifest_text = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in selected)
    source_hashes = audit["source_hashes"]
    manuscript = POST.parent / "Sensors/Upload_Files/Manuscript.docx"
    supplement = POST.parent / "Sensors/Upload_Files/Supplementary_Material.docx"
    changes = [
        {"item": "plant rejection", "repository": "0.05 with orchid bypass; rounded returned score",
         "evaluation": "Unrounded max-softmax >= 0.9475 for every class, fixed from paper and previous external evaluation."},
        {"item": "detector channel order", "repository": "RGB NumPy array passed to Ultralytics",
         "evaluation": "BGR NumPy array, consistent with the recovered training/image-file path and prior external entry-stage evaluation."},
        {"item": "plant box padding", "repository": "int(x1 - 0.1*width) etc.",
         "evaluation": "Integer 10% per-side margin, matching the frozen previous PlantCLEF reconstruction; subpixel/integer rounding can differ by one pixel from repository."},
        {"item": "moisture preprocessing", "repository": "MobileNetV2 preprocess_input before exported MobileNetV3 internal rescaling",
         "evaluation": "RGB float32 in 0..255, MobileNetV3 internal rescaling exactly once; verified in all exported graphs."},
        {"item": "moisture class mapping", "repository": ["DRY", "APPROPRIATE", "OVERWATERED"],
         "evaluation": ["normal", "overwatered", "underwatered"],
         "evidence": "Recorded training notebook class_indices and original classifier evaluation; per-export label metadata was not recovered. Mapping is fixed from code, never selected by test accuracy."},
        {"item": "leaf aggregation", "repository": "Largest-area box only",
         "evaluation": "Paper-described mean probabilities across all valid detected leaf crops; minimum 2 crops for multi-leaf vote, otherwise relaxed thresholds and single-leaf fallback."},
        {"item": "no leaf outcome", "repository": "Try global plant detector and finally full-image classification",
         "evaluation": "No advice after no valid leaf at all three thresholds. Paper does not document the extra global/full-image moisture fallbacks; failures stay in all-input denominator."},
        {"item": "watering dates", "repository": "No rule implementation found",
         "evaluation": "New evaluation-only implementation of manuscript Eqs. (1)-(6) and Supplementary Table S1; aquatic branch has no soil-watering date."},
    ]
    protocol = {
        "name": "six_class_paper_reconstructed_integration_audit_v1",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Frozen before end-to-end inference; operational integration audit, NOT an independent held-out generalization test.",
        "repository_commit": audit["commit"], "model_asset_audit_sha256": digest(audit_path),
        "source_hashes": source_hashes, "source_pool_sha256": digest(SOURCE),
        "manifest_sha256": hashlib.sha256(manifest_text.encode()).hexdigest(),
        "n_sources": len(selected), "n_setup_groups": len(groups),
        "by_species": dict(Counter(x["plant_name"] for x in selected)),
        "by_group": dict(Counter(x["group"] for x in selected)),
        "sample_policy": "Within each of 36 setup groups, choose 10 observed dates evenly across its sorted observed-date list using floor((i*(n_dates-1)+4)/9), i=0..9. On each chosen date/view select the existing source nearest 13:00, source-ID tie-break. Missing views not replaced. No annotation-validity or model-output filtering.",
        "sample_scope": "The previous six-class source pool was selected before earlier classifier experiments. This subsample is fixed before E2E predictions, but earlier classifier results have already been seen. It is not a newly untouched benchmark.",
        "model_policy": "Use the 32 recovered repository models, no retraining and no substitution by new random-split or LOEO models. All 15 predicted-class routes remain available.",
        "independence": "Original model training-image manifests are unavailable; the AI Hub setup groups overlap the original research dataset. Exact source-image overlap is unverified. No independent-pot or external-generalization claim is permitted.",
        "reference_state": "Dataset irrigation treatment Environment inherited at source-photo level; not instantaneous VWC or independent visible/physiological leaf ground truth.",
        "species_order": audit["repository_identifier_settings"]["CLASS_NAMES"],
        "state_order": ["normal", "overwatered", "underwatered"],
        "plant_detector": {"imgsz": 640, "conf": 0.25, "iou": 0.7, "selection": "first post-NMS box", "padding": 0.1, "no_detection": "full-image fallback"},
        "species_classifier": {"size": 299, "resize": "cv2.INTER_LINEAR", "color": "RGB", "normalization": "x/127.5-1", "tau": 0.9475, "unrounded": True},
        "leaf_detector": {"source": "original uncropped photograph, predicted-species detector",
                          "imgsz": "stored checkpoint resolution: Boston fern 960, all others 1280",
                          "conf_sequence": [0.18, 0.15, 0.10], "iou": 0.7,
                          "retry_condition": "fewer than 2 valid padded crops", "padding": 0.1,
                          "candidate_selection": "stop at first threshold with >=2 valid crops; otherwise use last nonempty attempt; zero crops gives no advice",
                          "max_det": 300, "rect": True, "augment": False},
        "moisture_classifier": {"size": 224, "resize": "cv2.INTER_LINEAR", "color": "RGB", "input_range": "0..255 float32", "aggregation": "arithmetic mean of per-leaf probabilities; argmax"},
        "input_failures": "Retain and count decode, detector, classifier and no-leaf failures. Never replace or discard a selected image based on outcome.",
        "diagnostic_comparison": "Run true-species routing with the same leaf detector and classifier for every decodable image, including rejected inputs. This oracle-routing diagnostic is never included as the primary E2E score.",
        "calendar": {"synthetic": True, "capture_date": "source capture date",
                     "true_class_baseline_offsets_days": [1, 0, -1],
                     "last_water_date": "capture_date + offset - true_class_baseline_interval",
                     "shared_history": "Identical capture and last-watering dates for predicted and reference routes; never derive history from predicted species.",
                     "reference": "True species + treatment label -> independently table-checked paper rule",
                     "aquatic": "Water hyacinth excluded from terrestrial action/date denominators and date MAE; retain identification/state/coverage counts."},
        "rule_source_hashes": {"manuscript": digest(manuscript), "supplement": digest(supplement), "implementation": digest(BASE / "scheduling_reference.py")},
        "parameters": {s: {"baseline_days": t, "category": c} for s, (t,c) in PARAMETERS.items()},
        "weights_exact": {c: str(v) for c,v in WEIGHTS.items()},
        "primary_reporting": ["species correctness/all inputs", "acceptance and final-state coverage/all inputs",
                              "state agreement and joint species+state correctness/all inputs",
                              "same metrics conditional on output, always with denominators",
                              "action+date and joint species+state+action+date agreement/all eligible synthetic scenarios",
                              "date MAE among outputs that supply a terrestrial date, with coverage; not a biological correctness score",
                              "per-species/group metrics, 3-state confusion matrices and all fallback counts"],
        "confidence_intervals": "2000 setup-group cluster bootstrap replicates stratified by true species and treatment (two locations per stratum), seed 20261112. Descriptive conditional uncertainty only; not uncertainty for new households.",
        "implementation_differences_from_repository": changes,
        "export_mapping_limitation": audit["class_order_evidence"]["interpretation"],
        "interpretation": "Measures integration/error propagation under the reconstructed paper path and agreement with a predefined rule. Does not validate irrigation efficacy, new-pot transfer, or byte-for-byte deployed application behavior."
    }
    (BASE / "evaluation_manifest.jsonl").write_text(manifest_text)
    (BASE / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    (BASE / "evidence/scheduling_verification.json").write_text(json.dumps(verify_against_paper(), indent=2) + "\n")
    print(json.dumps({k: protocol[k] for k in ["n_sources", "n_setup_groups", "by_species", "manifest_sha256"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
