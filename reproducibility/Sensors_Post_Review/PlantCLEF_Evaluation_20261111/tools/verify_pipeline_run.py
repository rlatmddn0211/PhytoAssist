#!/usr/bin/env python3
"""Check saved crops, inputs, decisions and a fixed inference sample independently."""
import hashlib
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(BASE / ".cache"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE / ".cache/Ultralytics"))
import cv2
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, confusion_matrix

run = Path(sys.argv[1]).resolve()
manifest = json.loads((BASE / "evaluation_manifest.json").read_text())
rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
m = json.loads((run / "metrics.json").read_text())
metadata = json.loads((run / "run_metadata.json").read_text())
p = np.load(run / "probabilities.npy")
assert len(rows) == 546 and p.shape == (546,15)
assert [r["id"] for r in rows] == [r["id"] for r in manifest["records"]]
assert metadata["protocol_sha256"] == hashlib.sha256((BASE / "pipeline_protocol.json").read_bytes()).hexdigest()
assert np.array_equal(p, np.array([r["probabilities_in_training_class_order"] for r in rows], dtype=np.float32))
root = Path(manifest["root_directory"])
for r in rows:
    frame = cv2.imdecode(np.frombuffer((root / r["image_path"]).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    h,w = frame.shape[:2]
    if r["fallback_used"]:
        assert r["fallback_reason"] == "no_detection" and r["box_count"] == 0
        expected = frame
        assert r["crop_xyxy"] == [0,0,w,h]
    else:
        assert r["selected_box_index"] == 0
        assert r["selected_box_xyxy"] == r["all_boxes"][0]["xyxy"]
        left,top,right,bottom = [int(v) for v in r["selected_box_xyxy"]]
        dx,dy = int((right-left)*.1),int((bottom-top)*.1)
        bounds = [max(0,left-dx),max(0,top-dy),min(w,right+dx),min(h,bottom+dy)]
        assert bounds == r["crop_xyxy"]
        expected = frame[bounds[1]:bounds[3],bounds[0]:bounds[2]]
    stored_crop = cv2.imread(str(run/r["crop_path"]))
    assert np.array_equal(expected,stored_crop),r["id"]
    rgb = cv2.resize(cv2.cvtColor(expected,cv2.COLOR_BGR2RGB),(299,299),interpolation=cv2.INTER_LINEAR)
    stored_input = cv2.cvtColor(cv2.imread(str(run/r["classifier_input_path"])),cv2.COLOR_BGR2RGB)
    assert np.array_equal(rgb,stored_input),r["id"]
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == r["classifier_rgb_uint8_sha256"]
    scores = r["probabilities_in_training_class_order"]
    assert max(scores) == r["max_softmax"]
    assert r["predicted_class_index"] == int(np.argmax(scores))
    assert r["accepted_at_fixed_threshold"] == (max(scores) >= .9475)

t = [r for r in rows if r["group"]=="target"]
n = [r for r in rows if r["group"]=="nontarget"]
tc = [r for r in t if r["predicted_class_index"]==r["true_class_index"]]
ta = [r for r in t if r["accepted_at_fixed_threshold"]]
tca = [r for r in tc if r["accepted_at_fixed_threshold"]]
nr = [r for r in n if not r["accepted_at_fixed_threshold"]]
counts = {
    "target_top1_accuracy_without_rejection": (len(tc),len(t)),
    "target_acceptance_rate": (len(ta),len(t)),
    "target_false_rejection_rate": (len(t)-len(ta),len(t)),
    "accepted_target_top1_accuracy": (len(tca),len(ta)),
    "target_correct_and_accepted_rate": (len(tca),len(t)),
    "nontarget_rejection_rate": (len(nr),len(n)),
    "nontarget_false_acceptance_rate": (len(n)-len(nr),len(n))}
for key,(a,b) in counts.items():
    assert (m[key]["numerator"],m[key]["denominator"]) == (a,b)
    ci = binomtest(a,b).proportion_ci(method="wilson")
    assert np.allclose(m[key]["ci95_wilson"],[ci.low,ci.high],atol=1e-12)
truth = [r["true_class_index"] for r in t]
pred = [r["predicted_class_index"] for r in t]
assert np.array_equal(confusion_matrix(truth,pred,labels=list(range(15))),m["target_confusion_matrix_rows_true_columns_predicted"])
assert abs(f1_score(truth,pred,labels=list(range(15)),average="macro",zero_division=0)-m["target_macro_f1_without_rejection"]["estimate"])<1e-12

# Fixed seven indices selected before this run, plus every fallback for branch coverage.
indices = sorted(set([0,17,90,238,239,400,545]+[i for i,r in enumerate(rows) if r["fallback_used"]]))
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
model = tf.saved_model.load(str(BASE / "model/mobilenet_plant_classifier_final_v2"))
fn = model.signatures["serving_default"]
x = np.stack([cv2.cvtColor(cv2.imread(str(run/rows[i]["classifier_input_path"])),cv2.COLOR_BGR2RGB) for i in indices])
q = fn(keras_tensor_5=tf.constant(preprocess_input(x.astype(np.float32))))["output_0"].numpy()
maxdiff = float(np.max(np.abs(q-p[indices])))
assert np.allclose(q,p[indices],atol=1e-5,rtol=1e-5)
assert np.array_equal(q.argmax(1),p[indices].argmax(1))
assert np.array_equal(q.max(1).astype(np.float64)>=.9475,p[indices].max(1).astype(np.float64)>=.9475)
v = {"passed":True,"images_checked":546,"full_resolution_crops_match_logged_boxes_and_padding":True,
     "all_classifier_inputs_match_rgb_linear_resize":True,"all_decisions_use_unrounded_probabilities":True,
     "all_images_retained":True,"group_counts":counts,"wilson_intervals_verified_against_scipy":True,
     "inference_reproduction_ids":[rows[i]["id"] for i in indices],"max_absolute_probability_difference":maxdiff,
     "reproduced_top1_and_acceptance_match":True,
     "fallback_ids":[r["id"] for r in rows if r["fallback_used"]],
     "minimum_margin_to_threshold":float(np.min(np.abs(p.max(1).astype(np.float64)-.9475)))}
(run / "verification.json").write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(v,ensure_ascii=False,indent=2))
