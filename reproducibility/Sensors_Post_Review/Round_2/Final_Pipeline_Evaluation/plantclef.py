"""Score the locked PlantCLEF cohort using the final detector and identifier."""

from collections import Counter
import fcntl
import hashlib
from pathlib import Path
import unicodedata

from protocol import CALIBRATION, HERE, LOCK, PROJECT, TAU, frozen_write, primary, rate, species_metrics

MANIFEST = primary.POST / "PlantCLEF_Evaluation_20261111" / "evaluation_manifest.json"
OUT = HERE / "plantclef"


def species_name(row):
    return " ".join(row["species"].casefold().split()[:2])


def checked_inputs(settings):
    manifest = primary.read_json(MANIFEST)
    inputs = manifest["records"]
    assert len(inputs) == len({r["id"] for r in inputs}) == len({r["observation_key"] for r in inputs}) == 546
    assert Counter(r["group"] for r in inputs) == {"target": 239, "nontarget": 307}
    assert len({r["sha256"] for r in inputs}) == len({r["pixel_sha256"] for r in inputs}) == len(inputs)
    target_taxa, nontarget_taxa = ({species_name(r) for r in inputs if r["group"] == group}
                                 for group in ("target", "nontarget"))
    assert target_taxa.isdisjoint(nontarget_taxa)
    near = {"dracaena fragrans", "sansevieria trifasciata"}
    assert Counter(species_name(r) for r in inputs if species_name(r) in near and r["group"] == "nontarget") == {
        "dracaena fragrans": 16, "sansevieria trifasciata": 16}
    name_to_code = {unicodedata.normalize("NFC", name): code for code, name in settings["names"].items()}
    codes = {r["key"]: name_to_code[unicodedata.normalize("NFC", r["training_name"])] for r in manifest["classes"]}
    assert set(codes.values()) == set(primary.CODES)
    forbidden = {r["sha256"] for r in primary.read_json(CALIBRATION)["records"]}
    forbidden.update(r["image_sha256"] for r in primary.rows(primary.TEST))
    for name, key in (("whole_plant_model/development.jsonl", "raw_sha256"),
                      ("species_model/crop_journal.jsonl", "original_sha256")):
        forbidden.update(r[key] for r in primary.rows(primary.ROOT / name))
    assert not ({r["sha256"] for r in inputs} & forbidden)
    frozen_write(OUT / "input_review.json", {
        "manifest_sha256": primary.file_hash(MANIFEST), "target_classes": codes,
        "counts": dict(Counter(r["group"] for r in inputs)),
        "treatment_of_related_external_species": "Retain the 32 independently defined non-target photos of the two distinct near-neighbour taxa.",
        "exact_hash_overlap_with_calibration_development_or_fixed_internal_test": 0,
        "unique_external_observation_keys": len(inputs), "gate": TAU,
    })
    return inputs, codes


def summarize(records):
    import numpy as np
    from sklearn.metrics import roc_auc_score, roc_curve

    target = [r for r in records if r["group"] == "target"]
    nontarget = [r for r in records if r["group"] == "nontarget"]
    positives = np.asarray([r["score"] for r in target])
    negatives = np.asarray([r["score"] for r in nontarget])
    outcomes = [1] * len(target) + [0] * len(nontarget)
    scores = np.concatenate((positives, negatives))
    false_positive, true_positive, thresholds = roc_curve(outcomes, scores, drop_intermediate=False)
    auc = float(roc_auc_score(outcomes, scores))
    pairwise = (positives[:, None] > negatives[None, :]).astype(float) + .5 * (
        positives[:, None] == negatives[None, :])
    assert math_close(auc, pairwise.mean())
    rng = np.random.default_rng(42)
    pos_counts = rng.multinomial(len(target), np.full(len(target), 1 / len(target)), 5000)
    neg_counts = rng.multinomial(len(nontarget), np.full(len(nontarget), 1 / len(nontarget)), 5000)
    draws = ((pos_counts @ pairwise) * neg_counts).sum(axis=1) / (len(target) * len(nontarget))
    metrics = {
        "gate": TAU, "target_identification": species_metrics(target),
        "non_target_rejection": rate(sum(not r["accepted"] for r in nontarget), len(nontarget)),
        "non_target_false_acceptance": rate(sum(r["accepted"] for r in nontarget), len(nontarget)),
        "roc_auroc": auc, "roc_auroc_95ci_stratified_bootstrap": np.quantile(draws, [.025, .975]).tolist(),
        "plant_detection_fallback_by_group": {
            name: sum(r["plant_fallback"] for r in records if r["group"] == name)
            for name in ("target", "nontarget")},
        "target_by_class": {
            code: species_metrics([r for r in target if r["species_code"] == code]) for code in primary.CODES},
        "nontarget_by_taxon": {
            taxon: rate(sum(not r["accepted"] for r in nontarget if r["taxon"] == taxon),
                        sum(r["taxon"] == taxon for r in nontarget))
            for taxon in sorted({r["taxon"] for r in nontarget})},
    }
    curve = [{"false_positive_rate": float(fpr), "true_positive_rate": float(tpr),
              "threshold": float(threshold) if np.isfinite(threshold) else None}
             for fpr, tpr, threshold in zip(false_positive, true_positive, thresholds)]
    frozen_write(OUT / "roc_coordinates.json", curve)
    return metrics


def math_close(a, b):
    return abs(a - b) < 1e-12


def run():
    primary.cv2.setNumThreads(1)
    settings = primary.read_json(LOCK)
    assert settings["tau"] == TAU
    inputs, codes = checked_inputs(settings)
    frozen_write(OUT / "run_protocol.json", {
        "plantclef_manifest_sha256": primary.file_hash(MANIFEST),
        "evaluation_protocol_sha256": primary.file_hash(LOCK), "implementation_sha256": primary.file_hash(Path(__file__)),
    })
    for name in ("whole_plant", "species"):
        assert primary.file_hash(Path(settings[name]["path"])) == settings[name]["sha256"]
    journal = OUT / "predictions.jsonl"
    complete = list(primary.rows(journal)) if journal.exists() else []
    by_id = {r["id"]: r for r in inputs}
    seen = {r["id"] for r in complete}
    assert len(seen) == len(complete) and seen <= by_id.keys()
    for row in complete:
        assert row["image_sha256"] == by_id[row["id"]]["sha256"] and row["accepted"] == (row["score"] >= TAU)
    if len(seen) < len(inputs):
        route_settings = {k: v for k, v in settings.items() if k not in ("leaf_models", "treatment_models")}
        route = primary.IndependentRoute(route_settings, TAU)
        print(f"PlantCLEF {len(complete)}/{len(inputs)}", flush=True)
        with journal.open("a", buffering=1) as handle:
            for photo in inputs:
                if photo["id"] in seen:
                    continue
                if (HERE / "pause.request").exists():
                    raise SystemExit(75)
                primary.resource_check()
                payload = (PROJECT / photo["image_path"]).read_bytes()
                assert hashlib.sha256(payload).hexdigest() == photo["sha256"], photo["id"]
                identity = route.identify(primary.frame_bytes(payload))
                expected = codes[photo["class_key"]] if photo["group"] == "target" else None
                row = {"id": photo["id"], "image_sha256": photo["sha256"], "group": photo["group"],
                       "species_code": expected, "taxon": species_name(photo), "predicted_species": identity["species"],
                       "score": identity["max_softmax"], "accepted": identity["accepted"],
                       "plant_fallback": identity["full_image_fallback"]}
                handle.write(primary.encode(row) + "\n")
                complete.append(row)
                if len(complete) % 25 == 0:
                    print(f"PlantCLEF {len(complete)}/{len(inputs)}", flush=True)
    assert len(complete) == len(inputs)
    metrics = summarize(complete)
    metrics["predictions_sha256"] = primary.file_hash(journal)
    metrics["protocol_sha256"] = primary.file_hash(OUT / "run_protocol.json")
    frozen_write(OUT / "summary.json", metrics)
    print(primary.encode({k: metrics[k] for k in ("gate", "target_identification", "non_target_rejection",
                                                "roc_auroc", "roc_auroc_95ci_stratified_bootstrap")}), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
