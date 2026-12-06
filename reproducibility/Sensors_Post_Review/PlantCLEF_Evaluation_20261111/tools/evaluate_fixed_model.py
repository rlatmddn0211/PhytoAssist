#!/usr/bin/env python3
"""Evaluate the frozen PlantCLEF subset with the original SavedModel and tau.

No training, threshold selection, image exclusion, detector, or moisture model.
Default mode validates files only; --run performs and saves inference.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys

BASE = Path(__file__).resolve().parents[1]
MODEL = BASE / "model/mobilenet_plant_classifier_final_v2"
TAU = 0.9475
SEED = 20261111
BOOTSTRAPS = 2000
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(BASE / ".cache"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def proportion(successes, total):
    """Two-sided 95% Wilson score interval, without continuity correction."""
    if total == 0:
        return {"numerator": int(successes), "denominator": 0,
                "estimate": None, "ci95_wilson": None}
    z = 1.959963984540054
    p = successes / total
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return {"numerator": int(successes), "denominator": int(total),
            "estimate": float(p), "ci95_wilson": [max(0., center-half), min(1., center+half)]}


def validate():
    manifest_path = BASE / "evaluation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    provenance = json.loads((BASE / "model_provenance.json").read_text())
    if sha256(manifest_path) != provenance["evaluation_manifest_sha256"]:
        raise ValueError("Frozen manifest changed; stop instead of changing the evaluation subset.")
    if manifest["threshold"] != TAU or manifest["acceptance_rule"] != "max_softmax >= threshold":
        raise ValueError("Threshold or acceptance rule does not match the fixed protocol.")
    expected_keys = ["lady_palm", "zz", "dumb_cane", "monstera", "bengal_rubber",
                     "boston_fern", "water_hyacinth", "cacti", "african_spear",
                     "peace_lily", "orange_jasmine", "olive", "parlour_palm",
                     "moth_orchid", "umbrella"]
    if [(c["index"], c["key"]) for c in manifest["classes"]] != list(enumerate(expected_keys)):
        raise ValueError("Class order differs from the recorded training output.")
    if manifest["preprocessing"]["interpolation"] != "nearest":
        raise ValueError("Unexpected preprocessing.")
    review = BASE / "evidence/author_review_snapshot.json"
    if sha256(review) != manifest["source_review_sha256"]:
        raise ValueError("Author review snapshot changed.")
    hashes = provenance.get("model_file_hashes", {})
    if "variables/variables.data-00000-of-00001" not in hashes:
        raise FileNotFoundError("Original model checkpoint data is not yet recorded.")
    for rel, expected in hashes.items():
        if sha256(MODEL / rel) != expected:
            raise ValueError(f"Model file hash mismatch: {rel}")
    from PIL import Image
    records = manifest["records"]
    root = Path(manifest["root_directory"])
    for r in records:
        path = root / r["image_path"]
        if sha256(path) != r["sha256"]:
            raise ValueError(f"Image hash mismatch: {r['id']}")
        with Image.open(path) as im:
            im.load()  # Fail on corrupt images; never silently skip a selected record.
        if r["group"] == "target":
            if expected_keys[r["true_class_index"]] != r["class_key"]:
                raise ValueError(f"Invalid class mapping: {r['id']}")
        elif r["group"] != "nontarget" or r["true_class_index"] is not None:
            raise ValueError(f"Invalid non-target record: {r['id']}")
    for key in ["id", "sha256", "pixel_sha256", "observation_key"]:
        values = [r[key] for r in records]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {key} in the frozen subset.")
    counts = dict(Counter(r["group"] for r in records))
    if counts != {"target": 239, "nontarget": 307} or len(records) != 546:
        raise ValueError(f"Unexpected subset counts: {counts}")
    return manifest, provenance


def summarize(manifest, probabilities):
    import numpy as np
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
    records = manifest["records"]
    target = np.array([r["group"] == "target" for r in records])
    truth = np.array([r["true_class_index"] if r["group"] == "target" else -1 for r in records])
    pred = probabilities.argmax(axis=1)
    score = probabilities.max(axis=1)
    accepted = score >= TAU
    correct = target & (pred == truth)
    nt, nn = int(target.sum()), int((~target).sum())
    labels = list(range(15))
    cm = confusion_matrix(truth[target], pred[target], labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth[target], pred[target], labels=labels, zero_division=0)
    per_class = []
    for c in manifest["classes"]:
        i = c["index"]
        mask = target & (truth == i)
        n = int(mask.sum())
        per_class.append({**c, "n": n,
                          "top1_accuracy": proportion(int((mask & correct).sum()), n),
                          "target_acceptance": proportion(int((mask & accepted).sum()), n),
                          "correct_and_accepted": proportion(int((mask & correct & accepted).sum()), n),
                          "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])})
    # Resample images within each target class; preserves class composition.
    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(target & (truth == i)) for i in labels]
    boot_f1 = []
    for _ in range(BOOTSTRAPS):
        ids = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        b = np.bincount(15 * truth[ids] + pred[ids], minlength=225).reshape(15, 15)
        denom = b.sum(axis=0) + b.sum(axis=1)
        values = np.divide(2 * b.diagonal(), denom, out=np.zeros(15, dtype=float), where=denom > 0)
        boot_f1.append(float(values.mean()))
    target_accept = int((target & accepted).sum())
    non_target_reject = int((~target & ~accepted).sum())
    metrics = {
        "counts": {"target": nt, "nontarget": nn, "total": len(records)},
        "threshold": TAU, "threshold_retuned": False,
        "target_top1_accuracy_without_rejection": proportion(int(correct.sum()), nt),
        "target_macro_f1_without_rejection": {
            "estimate": float(f1_score(truth[target], pred[target], labels=labels, average="macro", zero_division=0)),
            "ci95_stratified_image_bootstrap": np.quantile(boot_f1, [.025, .975]).tolist(),
            "replicates": BOOTSTRAPS, "seed": SEED},
        "target_acceptance_rate": proportion(target_accept, nt),
        "target_false_rejection_rate": proportion(nt-target_accept, nt),
        "accepted_target_top1_accuracy": proportion(int((correct & accepted).sum()), target_accept),
        "target_correct_and_accepted_rate": proportion(int((correct & accepted).sum()), nt),
        "nontarget_rejection_rate": proportion(non_target_reject, nn),
        "nontarget_false_acceptance_rate": proportion(nn-non_target_reject, nn),
        "binary_target_nontarget_balanced_accuracy": (target_accept/nt + non_target_reject/nn)/2,
        "max_softmax_roc_auc_target_positive": float(roc_auc_score(target.astype(int), score)),
        "per_target_class": per_class,
        "target_confusion_matrix_rows_true_columns_predicted": cm.tolist(),
        "per_nontarget_species": [],
        "ci_interpretation": "Image-level sampling intervals conditional on this manually screened subset. They do not account for selection bias or unverified dependence between physical plants.",
        "selection_note": "Images were selected before inference. Screening included removal of distant views in which the plant was too small for visual assessment; not every exclusion had a recorded reason. No numeric distance/occupancy cutoff was used.",
        "scope": "Direct-image plant identification and target/non-target rejection only; no detector, moisture-state diagnosis or watering recommendation evaluated.",
        "limitations": manifest["limitations"],
    }
    species = sorted({r["species"] for r in records if r["group"] == "nontarget"})
    for s in species:
        ids = np.array([i for i, r in enumerate(records) if r["group"] == "nontarget" and r["species"] == s])
        metrics["per_nontarget_species"].append({"species": s, "n": len(ids),
                                               "rejection": proportion(int((~accepted[ids]).sum()), len(ids))})
    return metrics


def run(manifest, provenance):
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    if tf.__version__ != "2.19.0":
        raise RuntimeError("Use TensorFlow 2.19.0 to match the original SavedModel export.")
    tf.config.set_visible_devices([], "GPU")  # Fixed CPU execution, not a replacement model.
    model = tf.saved_model.load(str(MODEL))
    infer = model.signatures["serving_default"]
    inputs = infer.structured_input_signature[1]
    if len(inputs) != 1:
        raise ValueError("Expected one SavedModel input.")
    name = next(iter(inputs))
    if inputs[name].shape.as_list() != [None, 299, 299, 3] or inputs[name].dtype != tf.float32:
        raise ValueError("Unexpected input signature.")
    if set(infer.structured_outputs) != {"output_0"} or infer.structured_outputs["output_0"].shape.as_list() != [None, 15]:
        raise ValueError("Unexpected output signature.")
    started = datetime.now(timezone.utc)
    out = BASE / "results" / started.strftime("run_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True, exist_ok=False)
    records = manifest["records"]
    root = Path(manifest["root_directory"])
    batches = []
    for start in range(0, len(records), 16):
        arrays = []
        for r in records[start:start+16]:
            im = image.load_img(root / r["image_path"], color_mode="rgb", target_size=(299, 299), interpolation="nearest")
            try:
                arrays.append(image.img_to_array(im, dtype="float32"))
            finally:
                im.close()
        x = preprocess_input(np.stack(arrays))
        p = infer(**{name: tf.constant(x, dtype=tf.float32)})["output_0"].numpy()
        if p.shape != (len(arrays), 15) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("Invalid model output; no results omitted or repaired.")
        if not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-5):
            raise ValueError("Outputs are not softmax probabilities; do not apply softmax a second time.")
        batches.append(p)
        print(f"Predicted {min(start+16, len(records))}/{len(records)}", flush=True)
    probabilities = np.concatenate(batches)
    np.save(out / "probabilities.npy", probabilities)
    with (out / "predictions.jsonl").open("w") as f:
        for r, p in zip(records, probabilities):
            top = int(p.argmax())
            row = {**r, "predicted_class_index": top, "predicted_class_key": manifest["classes"][top]["key"],
                   "max_softmax": float(p.max()), "accepted_at_fixed_threshold": bool(p.max() >= TAU),
                   "probabilities_in_training_class_order": [float(v) for v in p]}
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    metrics = summarize(manifest, probabilities)
    save_json(out / "metrics.json", metrics)
    metadata = {"started_at_utc": started.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "script_sha256": sha256(Path(__file__)),
                "manifest_sha256": sha256(BASE / "evaluation_manifest.json"),
                "model_file_hashes": provenance["model_file_hashes"], "platform": platform.platform(),
                "python": sys.version, "input_signature": str(infer.structured_input_signature),
                "preprocessing": manifest["preprocessing"],
                "packages": {p: importlib.metadata.version(p) for p in ["tensorflow", "keras", "numpy", "pillow", "scikit-learn"]},
                "device": "CPU", "threshold_retuned": False, "training_performed": False,
                "images_selected_after_inference": False, "images_skipped": 0}
    save_json(out / "run_metadata.json", metadata)
    print(f"RESULTS: {out}", flush=True)
    print(json.dumps({k: v for k, v in metrics.items() if k.endswith("rate") or k == "target_top1_accuracy_without_rejection"}, ensure_ascii=False, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the fixed model on all 546 frozen images.")
    args = parser.parse_args()
    manifest, provenance = validate()
    save_json(BASE / "evidence/preflight_check.json", {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
        "images_verified": len(manifest["records"]), "model_files_verified": len(provenance["model_file_hashes"]),
        "manifest_sha256": sha256(BASE / "evaluation_manifest.json"), "predictions_performed_by_preflight": False})
    print("Preflight passed: 546 image files, 15 class mappings, fixed threshold and original model hashes.", flush=True)
    if args.run:
        run(manifest, provenance)


if __name__ == "__main__":
    main()
