#!/usr/bin/env python3
"""Frozen plant detector -> padded crop/fallback -> classifier -> fixed tau.

All 546 previously selected images follow the same path. No threshold search,
training, outcome-based selection, or moisture-state model is performed here.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import hashlib

from evaluate_fixed_model import BASE, MODEL, TAU, validate, summarize, save_json, sha256, proportion

os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE / ".cache/Ultralytics"))
PROTOCOL_FILE = BASE / "pipeline_protocol.json"
PROTOCOL_HASH = ""  # Actual hash is captured before inference and stored with the results.


def padded_box(shape, box):
    """User-authorized 10% of box width/height on EACH side; integer truncation."""
    h, w = shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2-x1, y2-y1
    if bw <= 0 or bh <= 0:
        return None
    dx, dy = int(bw * .10), int(bh * .10)
    coords = [max(0, x1-dx), max(0, y1-dy), min(w, x2+dx), min(h, y2+dy)]
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        return None
    return coords


def select_crop(frame, result):
    h, w = frame.shape[:2]
    boxes = result.boxes
    all_boxes = []
    if boxes is not None:
        for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
            all_boxes.append({"xyxy": [float(v) for v in xyxy], "confidence": float(conf), "class_index": int(cls)})
    info = {"image_width": w, "image_height": h, "box_count": len(all_boxes), "all_boxes": all_boxes,
            "selected_box_index": None, "selected_box_xyxy": None, "crop_xyxy": [0, 0, w, h],
            "fallback_used": False, "fallback_reason": None}
    if not all_boxes:
        info.update(fallback_used=True, fallback_reason="no_detection")
        return frame, info
    info.update(selected_box_index=0, selected_box_xyxy=all_boxes[0]["xyxy"])
    coords = padded_box(frame.shape, all_boxes[0]["xyxy"])
    if coords is None:
        info.update(fallback_used=True, fallback_reason="invalid_crop")
        return frame, info
    x1, y1, x2, y2 = coords
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        info.update(fallback_used=True, fallback_reason="invalid_crop")
        return frame, info
    info["crop_xyxy"] = coords
    return crop, info


def group_summary(rows):
    n = len(rows)
    fallback = [r for r in rows if r["fallback_used"]]
    target = [r for r in rows if r["group"] == "target"]
    non = [r for r in rows if r["group"] == "nontarget"]
    return {"n": n,
            "at_least_one_box": sum(r["box_count"] > 0 for r in rows),
            "used_valid_padded_crop": sum(not r["fallback_used"] for r in rows),
            "no_detection": sum(r["fallback_reason"] == "no_detection" for r in rows),
            "invalid_crop": sum(r["fallback_reason"] == "invalid_crop" for r in rows),
            "full_image_fallback": len(fallback),
            "multiple_boxes": sum(r["box_count"] > 1 for r in rows),
            "target_top1_accuracy": proportion(sum(r["predicted_class_index"] == r["true_class_index"] for r in target), len(target)),
            "target_acceptance": proportion(sum(r["accepted_at_fixed_threshold"] for r in target), len(target)),
            "nontarget_rejection": proportion(sum(not r["accepted_at_fixed_threshold"] for r in non), len(non))}


def execute():
    import numpy as np
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    manifest, provenance = validate()
    protocol = json.loads(PROTOCOL_FILE.read_text())
    protocol_hash = sha256(PROTOCOL_FILE)
    if protocol["selection_manifest_sha256"] != sha256(BASE / "evaluation_manifest.json"):
        raise ValueError("Selection manifest changed.")
    if protocol["rejection"]["threshold"] != TAU:
        raise ValueError("Wrong fixed threshold.")
    if (tf.__version__, ultralytics.__version__, torch.__version__) != ("2.19.0", "8.3.228", "2.8.0"):
        raise ValueError("Unexpected framework versions.")
    det = protocol["detector"]
    detector_path = BASE / det["relative_model_path"]
    if sha256(detector_path) != det["sha256"]:
        raise ValueError("Detector checkpoint hash mismatch.")
    if det["confidence_threshold"] != .25 or det["input_size"] != 640 or det["iou_threshold"] != .7:
        raise ValueError("Detector settings differ from the frozen evaluation protocol.")
    if protocol["crop"]["padding_fraction_per_side"] != .10:
        raise ValueError("Unexpected padding.")
    tf.config.set_visible_devices([], "GPU")
    torch.set_num_threads(4)
    detector = YOLO(str(detector_path))
    if detector.task != "detect" or detector.names != {0: "plant"}:
        raise ValueError("Not the expected whole-plant detector.")
    model = tf.saved_model.load(str(MODEL))
    infer = model.signatures["serving_default"]
    sig = infer.structured_input_signature[1]
    if set(sig) != {"keras_tensor_5"} or sig["keras_tensor_5"].shape.as_list() != [None, 299, 299, 3]:
        raise ValueError("Unexpected classifier input signature.")
    if set(infer.structured_outputs) != {"output_0"} or infer.structured_outputs["output_0"].shape.as_list() != [None, 15]:
        raise ValueError("Unexpected classifier output signature.")

    started = datetime.now(timezone.utc)
    out = BASE / "results" / started.strftime("pipeline_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True, exist_ok=False)
    (out / "crops").mkdir()
    (out / "classifier_inputs").mkdir()
    save_json(out / "protocol.json", protocol)
    save_json(out / "progress.json", {"status": "running", "completed": 0, "total": 546})
    root = Path(manifest["root_directory"])
    records = manifest["records"]
    rows, arrays, batch_rows, probabilities = [], [], [], []

    def classify_batch():
        x = preprocess_input(np.stack(arrays).astype(np.float32))
        p = infer(keras_tensor_5=tf.constant(x, dtype=tf.float32))["output_0"].numpy()
        if p.shape != (len(arrays), 15) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("Invalid classifier probabilities.")
        if not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5):
            raise ValueError("Expected existing softmax output; no second softmax is allowed.")
        for r, scores in zip(batch_rows, p):
            top = int(scores.argmax())
            score = float(scores[top])  # Unrounded float32 value represented exactly as Python float.
            r.update(predicted_class_index=top, predicted_class_key=manifest["classes"][top]["key"],
                     max_softmax=score, accepted_at_fixed_threshold=score >= TAU,
                     probabilities_in_training_class_order=[float(v) for v in scores])
            rows.append(r)
        probabilities.append(p)
        arrays.clear()
        batch_rows.clear()

    for i, r in enumerate(records):
        frame = cv2.imdecode(np.frombuffer((root / r["image_path"]).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Image decoding failed: {r['id']}; no image is silently excluded.")
        result = detector.predict(source=frame, imgsz=640, conf=.25, iou=.7, max_det=300,
                                  rect=True, half=False, augment=False, agnostic_nms=False,
                                  classes=None, device="cpu", save=False, save_txt=False, verbose=False)[0]
        crop, info = select_crop(frame, result)
        crop_path = out / "crops" / (r["id"] + ".png")
        input_path = out / "classifier_inputs" / (r["id"] + ".png")
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (299, 299), interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(crop_path), crop):
            raise RuntimeError("Could not save lossless crop.")
        if not cv2.imwrite(str(input_path), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Could not save classifier input.")
        info.update(crop_path=str(crop_path.relative_to(out)), classifier_input_path=str(input_path.relative_to(out)),
                    classifier_rgb_uint8_sha256=hashlib.sha256(resized.tobytes()).hexdigest())
        batch_rows.append({**r, **info})
        arrays.append(resized)
        if len(arrays) == 16 or i == len(records)-1:
            classify_batch()
        if (i+1) % 32 == 0 or i == len(records)-1:
            fallback = sum(row["fallback_used"] for row in rows)
            save_json(out / "progress.json", {"status": "running", "completed": i+1, "total": len(records), "fallback_so_far": fallback})
            print(f"Pipeline {i+1}/{len(records)}; fallback {fallback}", flush=True)

    p = np.concatenate(probabilities)
    if len(rows) != 546 or [r["id"] for r in rows] != [r["id"] for r in records]:
        raise ValueError("Incomplete or reordered image results.")
    if sha256(PROTOCOL_FILE) != protocol_hash:
        raise ValueError("Protocol changed during evaluation.")
    np.save(out / "probabilities.npy", p)
    with (out / "predictions.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    # Float64 preserves each original float32 probability and compares with exact recorded tau.
    metrics = summarize(manifest, p.astype(np.float64))
    metrics["scope"] = protocol["scope"]
    metrics["pipeline_policy"] = protocol
    metrics["limitations"] = manifest["limitations"] + protocol["limitations"]
    metrics["detection_and_fallback"] = {
        "all": group_summary(rows),
        "target": group_summary([r for r in rows if r["group"] == "target"]),
        "nontarget": group_summary([r for r in rows if r["group"] == "nontarget"]),
        "cropped_only": group_summary([r for r in rows if not r["fallback_used"]]),
        "full_image_fallback_only": group_summary([r for r in rows if r["fallback_used"]])}
    metrics["detection_count_interpretation"] = "Having a returned box is not verified localization accuracy: no reference bounding boxes were supplied for this external set."
    metrics["per_target_class_detection"] = [
        {"index": c["index"], "name": c["training_name_nfc"],
         **group_summary([r for r in rows if r["true_class_index"] == c["index"]])}
        for c in manifest["classes"]]
    for r, score in zip(rows, p.max(axis=1).astype(np.float64)):
        assert r["accepted_at_fixed_threshold"] == bool(score >= TAU)
    save_json(out / "metrics.json", metrics)
    metadata = {"started_at_utc": started.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "script_sha256": sha256(Path(__file__)), "shared_metrics_code_sha256": sha256(BASE / "tools/evaluate_fixed_model.py"),
                "protocol_sha256": protocol_hash, "manifest_sha256": sha256(BASE / "evaluation_manifest.json"),
                "classifier_model_hashes": provenance["model_file_hashes"], "detector_sha256": sha256(detector_path),
                "platform": platform.platform(), "python": sys.version,
                "packages": {name: importlib.metadata.version(name) for name in ["tensorflow", "keras", "torch", "torchvision", "ultralytics", "opencv-python", "numpy", "pillow", "scikit-learn", "scipy"]},
                "device": "CPU", "detector_batch_size": 1, "classifier_batch_size": 16,
                "images_skipped": 0, "threshold_retuned": False, "calibration_performed": False,
                "training_performed": False, "selection_changed_after_inference": False,
                "app_server_contacted": False, "exact_deployed_source_verified": False}
    save_json(out / "run_metadata.json", metadata)
    save_json(out / "progress.json", {"status": "completed", "completed": len(rows), "total": len(records)})
    print(f"RESULTS: {out}", flush=True)
    print(json.dumps({k: v for k, v in metrics.items() if k.endswith("rate") or k in ["target_top1_accuracy_without_rejection", "accepted_target_top1_accuracy", "detection_and_fallback"]}, ensure_ascii=False, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    # Fixed geometry checks cover the margin definition and boundary clipping.
    assert padded_box((100, 100, 3), [20, 30, 70, 80]) == [15, 25, 75, 85]
    assert padded_box((100, 100, 3), [0, 0, 100, 100]) == [0, 0, 100, 100]
    assert padded_box((100, 100, 3), [20, 20, 20, 30]) is None
    if args.run:
        execute()
    else:
        validate()
        print("Image/model checks and padding boundary checks passed. Use --run for the full evaluation.")


if __name__ == "__main__":
    main()
