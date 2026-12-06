"""Run the frozen, paper-reconstructed integration audit (not an independent test)."""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import zipfile

BASE = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(BASE / ".cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE / ".cache/ultralytics"))
from scheduling_reference import calendar_scenarios, recommend, verify_against_paper


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def padded_coords(shape, box):
    h, w = shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2-x1, y2-y1
    if bw <= 0 or bh <= 0:
        return None
    dx, dy = int(bw*.1), int(bh*.1)
    coords = [max(0, x1-dx), max(0, y1-dy), min(w, x2+dx), min(h, y2+dy)]
    return coords if coords[2] > coords[0] and coords[3] > coords[1] else None


def validate_assets(protocol, audit):
    assert digest(BASE / "evaluation_manifest.jsonl") == protocol["manifest_sha256"]
    assert digest(BASE / "evidence/runtime_asset_audit.json") == protocol["model_asset_audit_sha256"]
    assert digest(BASE / "scheduling_reference.py") == protocol["rule_source_hashes"]["implementation"]
    repo = BASE / "repository"
    for item in audit["saved_models"]:
        for rel, expected in item["file_sha256"].items():
            assert digest(repo / item["path"] / rel) == expected, (item["name"], rel)
    for item in audit["detectors"]:
        assert digest(repo / item["path"]) == item["sha256"], item["name"]
    verify_against_paper()


class Pipeline:
    def __init__(self, protocol, audit):
        import cv2
        import numpy as np
        import tensorflow as tf
        import torch
        from ultralytics import YOLO
        self.cv2, self.np, self.tf, self.YOLO = cv2, np, tf, YOLO
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        torch.set_num_threads(4)
        self.p, self.audit = protocol, audit
        self.model_specs = {x["name"]: x for x in audit["saved_models"]}
        self.det_specs = {x["name"]: x for x in audit["detectors"]}
        self.models, self.detectors = {}, {}
        self.repo = BASE / "repository"

    def probabilities(self, species, x):
        if species not in self.models:
            loaded = self.tf.saved_model.load(str(self.repo / self.model_specs[species]["path"]))
            fn = loaded.signatures["serving_default"]
            key = next(iter(fn.structured_input_signature[1]))
            self.models[species] = (loaded, fn, key)
        _, fn, key = self.models[species]
        value = next(iter(fn(**{key: self.tf.constant(x, dtype=self.tf.float32)}).values())).numpy()
        assert value.ndim == 2 and len(value) == len(x)
        assert self.np.isfinite(value).all() and (value >= 0).all() and (value <= 1).all()
        assert self.np.allclose(value.sum(axis=1), 1, atol=1e-5, rtol=0)
        return value

    def detect(self, species, frame, conf):
        if species not in self.detectors:
            self.detectors[species] = self.YOLO(str(self.repo / self.det_specs[species]["path"]))
        size = int(self.det_specs[species]["stored_overrides"]["imgsz"])
        result = self.detectors[species].predict(frame, imgsz=size, conf=conf, iou=.7,
                    max_det=300, rect=True, half=False, augment=False, agnostic_nms=False,
                    classes=None, device="cpu", save=False, save_txt=False, verbose=False)[0]
        boxes = []
        if result.boxes is not None:
            for xy, confidence, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                boxes.append({"xyxy": [float(v) for v in xy], "confidence": float(confidence),
                              "class": int(cls), "padded_xyxy": padded_coords(frame.shape, xy)})
        return boxes

    def identify(self, frame):
        boxes = self.detect("whole_plant", frame, .25)
        reason = None
        coords = boxes[0]["padded_xyxy"] if boxes else None
        if coords is None:
            reason = "no_detection" if not boxes else "invalid_crop"
            coords = [0, 0, frame.shape[1], frame.shape[0]]
        x1, y1, x2, y2 = coords
        rgb = self.cv2.cvtColor(frame[y1:y2, x1:x2], self.cv2.COLOR_BGR2RGB)
        rgb = self.cv2.resize(rgb, (299,299), interpolation=self.cv2.INTER_LINEAR)
        x = rgb.astype(self.np.float32)[None] / 127.5 - 1
        probs = self.probabilities("plant_identifier", x)[0]
        idx = int(probs.argmax())
        return {"species": self.p["species_order"][idx], "class_index": idx,
                "probabilities": probs.tolist(), "max_softmax": float(probs[idx]),
                "accepted": float(probs[idx]) >= self.p["species_classifier"]["tau"],
                "plant_boxes": boxes, "crop_xyxy": coords, "full_image_fallback": reason is not None,
                "fallback_reason": reason, "classifier_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}

    def diagnose(self, frame, species):
        chosen, attempts, used_conf = [], [], None
        for threshold in self.p["leaf_detector"]["conf_sequence"]:
            boxes = self.detect(species, frame, threshold)
            valid = [b for b in boxes if b["padded_xyxy"] is not None]
            attempts.append({"threshold": threshold, "box_count": len(boxes), "valid_crop_count": len(valid)})
            if valid:
                chosen, used_conf = valid, threshold
            if len(valid) >= 2:
                break
        output = {"route_species": species, "attempts": attempts, "used_threshold": used_conf,
                  "relaxed_detection_used": len(attempts) > 1,
                  "single_leaf_fallback": len(chosen) == 1, "n_leaves": len(chosen),
                  "state": None, "leaf_boxes": chosen, "leaf_probabilities": [], "state_probabilities": None}
        if not chosen:
            output["status"] = "no_leaf"
            return output
        arrays, hashes = [], []
        for box in chosen:
            x1, y1, x2, y2 = box["padded_xyxy"]
            rgb = self.cv2.cvtColor(frame[y1:y2,x1:x2], self.cv2.COLOR_BGR2RGB)
            rgb = self.cv2.resize(rgb, (224,224), interpolation=self.cv2.INTER_LINEAR)
            arrays.append(rgb)
            hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
        probs = self.np.concatenate([self.probabilities(species, self.np.stack(arrays[i:i+32]).astype(self.np.float32))
                                     for i in range(0, len(arrays), 32)])
        mean = probs.mean(axis=0)
        assert len(mean) == 3
        output.update(status="ok", state=self.p["state_order"][int(mean.argmax())],
                      state_probabilities=mean.tolist(), leaf_probabilities=probs.tolist(),
                      leaf_rgb_sha256=hashes)
        return output


def run():
    protocol = json.loads((BASE / "protocol.json").read_text())
    audit = json.loads((BASE / "evidence/runtime_asset_audit.json").read_text())
    rows = [json.loads(line) for line in (BASE / "evaluation_manifest.jsonl").open()]
    validate_assets(protocol, audit)
    assert len(rows) == protocol["n_sources"]
    started = datetime.now(timezone.utc)
    out = BASE / "results" / started.strftime("integration_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True, exist_ok=False)
    metadata = {"started_utc": started.isoformat(), "protocol_sha256": digest(BASE / "protocol.json"),
                "manifest_sha256": protocol["manifest_sha256"], "run_script_sha256": digest(__file__),
                "rule_sha256": digest(BASE / "scheduling_reference.py"),
                "packages": audit["packages"], "training_performed": False, "threshold_retuned": False,
                "complete_unseen_group_independence": False, "exact_deployed_application": False,
                "synthetic_calendar_inputs": True, "python": sys.version, "device": "CPU"}
    write_json(out / "metadata.json", metadata)
    write_json(out / "protocol.json", protocol)
    write_json(out / "progress.json", {"status": "running", "completed": 0, "total": len(rows)})
    print(f"OUTPUT {out}", flush=True)
    pipe = Pipeline(protocol, audit)
    archives = {}
    counts = {}
    with (out / "predictions.jsonl").open("w") as f:
        for i, source in enumerate(rows):
            t0 = time.monotonic()
            record = {"source_id": source["source_id"], "group": source["group"],
                      "true_species": source["plant_name"], "true_state": source["label"],
                      "species_code": source["species_code"], "treatment_code": source["treatment_code"],
                      "place": source["place"], "date": source["date"], "view": source["view"],
                      "identification": None, "diagnosis": None, "oracle_species_diagnosis": None,
                      "status": "not_processed", "errors": [], "calendar": []}
            frame = None
            try:
                path = source["image_archive"]
                if path not in archives:
                    archives[path] = zipfile.ZipFile(path)
                info = archives[path].getinfo(source["image_member"])
                assert info.CRC == source["source_zip_crc"] and info.file_size == source["source_bytes"]
                raw = archives[path].read(info)
                record["source_sha256"] = hashlib.sha256(raw).hexdigest()
                frame = pipe.cv2.imdecode(pipe.np.frombuffer(raw, pipe.np.uint8), pipe.cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Original image could not be decoded")
                record["original_shape"] = list(frame.shape)
            except Exception as exc:
                record["status"] = "decode_error"
                record["errors"].append(f"decode: {type(exc).__name__}: {exc}")
            if frame is not None:
                try:
                    ident = pipe.identify(frame)
                    record["identification"] = ident
                    if not ident["accepted"]:
                        record["status"] = "rejected"
                    else:
                        record["status"] = "accepted"
                        diag = pipe.diagnose(frame, ident["species"])
                        record["diagnosis"] = diag
                        record["status"] = "complete" if diag["state"] is not None else "no_leaf"
                except Exception as exc:
                    record["status"] = "pipeline_error"
                    record["errors"].append(f"pipeline: {type(exc).__name__}: {exc}")
                try:
                    if record["diagnosis"] is not None and record["diagnosis"]["route_species"] == source["plant_name"]:
                        record["oracle_species_diagnosis"] = record["diagnosis"]
                    else:
                        record["oracle_species_diagnosis"] = pipe.diagnose(frame, source["plant_name"])
                except Exception as exc:
                    record["errors"].append(f"oracle: {type(exc).__name__}: {exc}")
            for scenario in calendar_scenarios(source["plant_name"], source["date"]):
                ref = recommend(source["plant_name"], source["label"], scenario["capture_date"], scenario["last_watering_date"])
                pred = None
                if record["status"] == "complete":
                    pred = recommend(record["identification"]["species"], record["diagnosis"]["state"],
                                     scenario["capture_date"], scenario["last_watering_date"])
                record["calendar"].append({**scenario, "reference": ref, "prediction": pred})
            record["elapsed_seconds_including_oracle"] = time.monotonic()-t0
            counts[record["status"]] = counts.get(record["status"],0)+1
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            if (i+1) % 10 == 0 or i == len(rows)-1:
                progress = {"status": "running", "completed": i+1, "total": len(rows), "outcomes": counts,
                            "elapsed_seconds": (datetime.now(timezone.utc)-started).total_seconds()}
                write_json(out / "progress.json", progress)
                print(json.dumps(progress, ensure_ascii=False), flush=True)
    for archive in archives.values():
        archive.close()
    assert digest(BASE / "protocol.json") == metadata["protocol_sha256"]
    assert digest(__file__) == metadata["run_script_sha256"]
    validate_assets(protocol, audit)
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), complete=True,
                    predictions_sha256=digest(out / "predictions.jsonl"), n_records=len(rows))
    write_json(out / "metadata.json", metadata)
    write_json(out / "progress.json", {"status": "completed", "completed": len(rows), "total": len(rows), "outcomes": counts})
    print(f"COMPLETE {out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    assert padded_coords((100,100,3), [20,30,70,80]) == [15,25,75,85]
    assert padded_coords((100,100,3), [0,0,100,100]) == [0,0,100,100]
    assert padded_coords((100,100,3), [20,20,20,30]) is None
    if args.run:
        run()
    else:
        validate_assets(json.loads((BASE/"protocol.json").read_text()),
                        json.loads((BASE/"evidence/runtime_asset_audit.json").read_text()))
        print("Asset hashes, schedule reference and crop boundary checks passed. No images inferred.")
