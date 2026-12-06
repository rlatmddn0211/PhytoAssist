"""Summarize all inputs and failures; no selective denominator or label remapping."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
from scheduling_reference import calendar_scenarios, recommend

BASE = Path(__file__).resolve().parent
STATES = ["normal", "overwatered", "underwatered"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flags(row):
    ident = row["identification"] or {}
    diag = row["diagnosis"] or {}
    oracle = row["oracle_species_diagnosis"] or {}
    accepted = bool(ident.get("accepted"))
    produced = row["status"] == "complete" and diag.get("state") is not None
    species_ok = ident.get("species") == row["true_species"]
    state_ok = produced and diag["state"] == row["true_state"]
    both_ok = species_ok and state_ok
    values = {
        "species_top1_accuracy_all_inputs": (species_ok, 1),
        "target_acceptance": (accepted, 1),
        "final_state_output_coverage": (produced, 1),
        "accepted_species_accuracy": (accepted and species_ok, accepted),
        "state_agreement_all_inputs": (state_ok, 1),
        "joint_species_state_agreement_all_inputs": (both_ok, 1),
        "state_agreement_conditional_on_output": (state_ok, produced),
        "joint_species_state_agreement_conditional_on_output": (both_ok, produced),
        "oracle_species_state_agreement_all_inputs": (oracle.get("state") == row["true_state"], 1),
        "oracle_species_state_output_coverage": (oracle.get("state") is not None, 1),
    }
    names = ["terrestrial_date_output_coverage", "action_agreement", "exact_date_agreement",
             "action_and_date_agreement", "joint_species_state_action_date_agreement", "date_mae_days"]
    for name in names:
        values[name] = [0,0]
    for case in row["calendar"]:
        ref, pred = case["reference"], case["prediction"]
        has_date = pred is not None and pred["next_date"] is not None
        action_ok = pred is not None and pred["action"] == ref["action"]
        date_ok = has_date and pred["next_date"] == ref["next_date"]
        for name, numerator in [
            ("terrestrial_date_output_coverage", has_date), ("action_agreement", action_ok),
            ("exact_date_agreement", date_ok), ("action_and_date_agreement", action_ok and date_ok),
            ("joint_species_state_action_date_agreement", both_ok and action_ok and date_ok)
        ]:
            values[name][0] += int(numerator)
            values[name][1] += 1
        if has_date:
            from datetime import date
            error = abs((date.fromisoformat(pred["next_date"])-date.fromisoformat(ref["next_date"])).days)
            values["date_mae_days"][0] += error
            values["date_mae_days"][1] += 1
    return {k: (float(a),float(b)) for k,(a,b) in values.items()}


def aggregate(rows):
    totals = defaultdict(lambda: [0.,0.])
    for row in rows:
        for k,(a,b) in flags(row).items():
            totals[k][0] += a
            totals[k][1] += b
    return {k: {"numerator": a, "denominator": b, "value": a/b if b else None}
            for k,(a,b) in totals.items()}


def state_report(rows, oracle=False):
    field = "oracle_species_diagnosis" if oracle else "diagnosis"
    true = [r["true_state"] for r in rows]
    pred = [(r[field] or {}).get("state") or "no_output" for r in rows]
    report = classification_report(true,pred,labels=STATES,zero_division=0,output_dict=True)
    cm = confusion_matrix(true,pred,labels=STATES+["no_output"])
    return {"row_labels": STATES, "column_labels": STATES+["no_output"],
            "confusion_matrix": cm[:3].tolist(), "classification_report": report,
            "accuracy_all_inputs": accuracy_score(true,pred),
            "macro_f1_all_inputs": f1_score(true,pred,labels=STATES,average="macro",zero_division=0)}


def cluster_intervals(rows, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    keys = sorted(groups)
    strata = defaultdict(list)
    for i,key in enumerate(keys):
        r = groups[key][0]
        strata[(r["species_code"],r["treatment_code"])].append(i)
    assert all(len(indices) == 2 for indices in strata.values())
    metric_names = list(metrics)
    counts = np.array([[[aggregate(groups[key])[name]["numerator"],aggregate(groups[key])[name]["denominator"]]
                        for name in metric_names] for key in keys])
    rng = np.random.default_rng(20261112)
    reps = 2000
    group_weights = np.zeros((reps,len(keys)))
    for indices in strata.values():
        selected = rng.choice(indices, size=(reps, len(indices)), replace=True)
        for col in selected.T:
            np.add.at(group_weights, (np.arange(reps),col), 1)
    sums = np.einsum('rg,gkv->rkv',group_weights,counts)
    with np.errstate(divide='ignore',invalid='ignore'):
        rates = sums[:,:,0]/sums[:,:,1]
    for j,name in enumerate(metric_names):
        valid = rates[:,j][np.isfinite(rates[:,j])]
        metrics[name]["cluster_bootstrap_95ci"] = np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None
    matrices = np.array([state_report(groups[key])["confusion_matrix"] for key in keys],dtype=float)
    cm = np.einsum('rg,gab->rab',group_weights,matrices)
    tp = np.diagonal(cm[:,:,:3],axis1=1,axis2=2)
    den = cm.sum(axis=2)+cm[:,:,:3].sum(axis=1)
    f1 = np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0).mean(axis=1)
    return {"replicates": reps, "seed": 20261112, "unit": "species-place-treatment setup",
            "stratification": "true species and treatment; resample the two location groups within each stratum",
            "n_groups": len(keys), "state_macro_f1_95ci": np.percentile(f1,[2.5,97.5]).tolist(),
            "interpretation": "Descriptive intervals conditional on old fitted models, selected repeated observations and mapping assumptions; not new-household generalization intervals."}


def main():
    run_dir = Path(sys.argv[1]).resolve()
    meta = json.loads((run_dir/"metadata.json").read_text())
    if not meta.get("complete"):
        raise RuntimeError("Do not summarize an incomplete run.")
    protocol = json.loads((run_dir/"protocol.json").read_text())
    rows = [json.loads(line) for line in (run_dir/"predictions.jsonl").open()]
    manifest = [json.loads(line) for line in (BASE/"evaluation_manifest.jsonl").open()]
    assert digest(run_dir/"predictions.jsonl") == meta["predictions_sha256"]
    assert len(rows) == len(manifest) == protocol["n_sources"]
    assert [r["source_id"] for r in rows] == [r["source_id"] for r in manifest]
    for row, source in zip(rows,manifest):
        assert row["true_species"] == source["plant_name"] and row["true_state"] == source["label"]
        ident = row["identification"]
        if ident:
            p = np.asarray(ident["probabilities"])
            assert ident["class_index"] == p.argmax()
            assert ident["accepted"] == bool(float(p.max()) >= .9475)
            assert ident["species"] == protocol["species_order"][int(p.argmax())]
        for field in ["diagnosis","oracle_species_diagnosis"]:
            diag = row[field]
            if diag and diag.get("state"):
                p = np.asarray(diag["leaf_probabilities"],dtype=np.float32)
                mean = p.mean(axis=0)
                assert len(p) == diag["n_leaves"]
                assert np.allclose(mean, diag["state_probabilities"], atol=1e-7,rtol=0)
                assert diag["state"] == STATES[int(mean.argmax())]
        scenarios = calendar_scenarios(row["true_species"],row["date"])
        assert len(row["calendar"]) == len(scenarios)
        for case, scenario in zip(row["calendar"],scenarios):
            assert all(case[k] == v for k,v in scenario.items())
            assert case["reference"] == recommend(row["true_species"],row["true_state"],case["capture_date"],case["last_watering_date"])
            if row["status"] == "complete":
                assert case["prediction"] == recommend(ident["species"],row["diagnosis"]["state"],case["capture_date"],case["last_watering_date"])
            else:
                assert case["prediction"] is None
    metrics = aggregate(rows)
    ci = cluster_intervals(rows,metrics)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["true_species"]].append(row)
    summary = {
        "scope": protocol["interpretation"], "independence": protocol["independence"],
        "implementation_version": protocol["name"], "n_inputs": len(rows),
        "n_groups": len({r["group"] for r in rows}),
        "outcomes": dict(Counter(r["status"] for r in rows)),
        "metrics": metrics, "state_metrics": state_report(rows),
        "oracle_true_species_diagnostic": state_report(rows,oracle=True),
        "per_species": {name:{"n":len(rr),"outcomes":dict(Counter(r["status"] for r in rr)),
                              "metrics":aggregate(rr),"state_metrics":state_report(rr)}
                        for name,rr in grouped.items()},
        "flow": {
            "decoded": sum("source_sha256" in r and "original_shape" in r for r in rows),
            "plant_box_returned": sum(bool((r["identification"] or {}).get("plant_boxes")) for r in rows),
            "whole_image_plant_fallback": sum(bool((r["identification"] or {}).get("full_image_fallback")) for r in rows),
            "accepted_wrong_species": sum(bool((r["identification"] or {}).get("accepted")) and r["identification"]["species"] != r["true_species"] for r in rows),
            "pipeline_relaxed_leaf_threshold": sum(bool((r["diagnosis"] or {}).get("relaxed_detection_used")) for r in rows),
            "pipeline_single_leaf_fallback": sum(bool((r["diagnosis"] or {}).get("single_leaf_fallback")) for r in rows),
            "pipeline_no_leaf": sum(r["status"] == "no_leaf" for r in rows),
            "errors": [{"source_id":r["source_id"],"errors":r["errors"]} for r in rows if r["errors"]]
        },
        "uncertainty": ci,
        "caveats": [protocol["independence"], protocol["sample_scope"], protocol["reference_state"],
                    protocol["export_mapping_limitation"],
                    "Paper-reconstructed evaluation changed preprocessing, label interpretation, aggregation and rejection from repository source; these are documented in protocol.json. Not byte-for-byte deployment behavior.",
                    "Synthetic dates test the prescribed rule; no physiological correctness or improved growth/water-use conclusion."],
    }
    true_species = [r["true_species"] for r in rows]
    predicted_species = [(r["identification"] or {}).get("species") or "no_output" for r in rows]
    summary["species_confusion"] = {"labels":protocol["species_order"]+["no_output"],
                                    "matrix":confusion_matrix(true_species,predicted_species,labels=protocol["species_order"]+["no_output"]).tolist()}
    (run_dir/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    verification = {"verified_utc":datetime.now(timezone.utc).isoformat(),"passed":True,
                    "complete_manifest_order_and_counts":True,"probabilities_and_threshold_recomputed":True,
                    "soft_vote_and_state_recomputed":True,"shared_calendar_inputs_and_outputs_recomputed":True,
                    "failures_in_denominators":True,"sklearn_state_metrics_recomputed":True,
                    "summary_sha256":digest(run_dir/"summary.json"),"summarizer_sha256":digest(__file__),
                    "scope":"Arithmetic and protocol verification only; not validation of treatment labels or absence of training overlap."}
    (run_dir/"verification.json").write_text(json.dumps(verification,indent=2)+"\n")
    print(json.dumps({"n":len(rows),"outcomes":summary["outcomes"],"metrics":metrics,"flow":summary["flow"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
