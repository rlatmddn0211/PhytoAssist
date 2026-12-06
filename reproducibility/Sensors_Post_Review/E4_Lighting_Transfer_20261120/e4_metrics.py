"""Paired photograph metrics and setup-level intervals for the E4 comparisons."""

from collections import defaultdict

import numpy as np

from e4_inputs import BASELINE, FOLDS, HERE, STAGES, SUMMARY_COUNT, read_json, read_rows, reference_path, sha, stamp, write
from evaluate_all import confusion, metrics
from lighting import METHODS

RESAMPLES = 5000
BOOTSTRAP_SEED = 20261112
METRICS = ("accuracy", "macro_f1")


def interval(values):
    return np.quantile(values, (0.025, 0.975)).tolist()


def metrics_from_matrices(matrix):
    truth = matrix.sum(axis=2)
    predicted = matrix.sum(axis=1)
    correct = np.diagonal(matrix, axis1=1, axis2=2)
    f1 = np.divide(2 * correct, truth + predicted,
                   out=np.zeros_like(correct, dtype=float), where=truth + predicted > 0)
    return {"accuracy": correct.sum(axis=1) / matrix.sum(axis=(1, 2)), "macro_f1": f1.mean(axis=1)}


def align(rows, anchor):
    index = {row["source_id"]: row for row in rows}
    assert len(index) == len(rows) == SUMMARY_COUNT["scorable"] and index.keys() == anchor.keys()
    ordered = [index[source_id] for source_id in anchor]
    for row in ordered:
        first = anchor[row["source_id"]]
        assert all(row[k] == first[k] for k in ("species_code", "group", "label_index")), row["source_id"]
        assert row["prediction_index"] in range(3)
    return ordered


def setup_draws(anchor):
    by_setup = defaultdict(list)
    for i, row in enumerate(anchor.values()):
        by_setup[row["group"]].append(i)
    names = sorted(by_setup)
    assert len(names) == SUMMARY_COUNT["setups"]
    strata = defaultdict(list)
    rows = list(anchor.values())
    for i, setup in enumerate(names):
        row = rows[by_setup[setup][0]]
        strata[(row["species_code"], row["label_index"])].append(i)
    assert len(strata) == 45 and all(len(groups) == 2 for groups in strata.values())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.zeros((RESAMPLES, len(names)), dtype=np.int16)
    for _, groups in sorted(strata.items()):
        for column in rng.choice(groups, size=(RESAMPLES, 2), replace=True).T:
            np.add.at(weights, (np.arange(RESAMPLES), column), 1)
    return [by_setup[name] for name in names], weights


def grouped_metrics(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {str(value): metrics(confusion(batch)) for value, batch in sorted(groups.items())}


def baseline_rows():
    return {protocol: read_rows(reference_path(protocol, "all_source_predictions.jsonl")) for protocol in STAGES}


def comparison(records):
    holdout = records["unadjusted"]["holdout"]
    anchor = {row["source_id"]: row for row in holdout}
    assert len(anchor) == len(holdout) == SUMMARY_COUNT["scorable"]
    groups, weights = setup_draws(anchor)
    point, draws = {}, {}
    for method, arms in records.items():
        point[method], draws[method] = {}, {}
        for protocol, rows in arms.items():
            ordered = align(rows, anchor)
            cms = np.stack([confusion([ordered[i] for i in ix]) for ix in groups])
            draws[method][protocol] = metrics_from_matrices(np.einsum("rg,gab->rab", weights, cms))
            overall = metrics(cms.sum(axis=0))
            by_direction = grouped_metrics(ordered, "fold")
            by_species = grouped_metrics(ordered, "species_code")
            assert set(by_direction) == set(FOLDS[protocol]) and len(by_species) == 15
            point[method][protocol] = {
                "photo_metrics": overall, "pointwise_95": {k: interval(v) for k, v in draws[method][protocol].items()},
                "by_direction": by_direction, "by_species": by_species,
            }

    base = point["unadjusted"]
    baseline_gap = base["random"]["photo_metrics"]["accuracy"] - base["holdout"]["photo_metrics"]["accuracy"]
    baseline_gap_draw = draws["unadjusted"]["random"]["accuracy"] - draws["unadjusted"]["holdout"]["accuracy"]
    contrasts = {}
    for method in point:
        gap = point[method]["random"]["photo_metrics"]["accuracy"] - point[method]["holdout"]["photo_metrics"]["accuracy"]
        gap_draw = draws[method]["random"]["accuracy"] - draws[method]["holdout"]["accuracy"]
        comparison_row = {
            "random_minus_holdout_accuracy": gap,
            "random_minus_holdout_accuracy_95": interval(gap_draw),
            "gap_reduction_vs_unadjusted": baseline_gap - gap,
            "gap_reduction_vs_unadjusted_95": interval(baseline_gap_draw - gap_draw),
        }
        for protocol in STAGES:
            comparison_row[protocol] = {
                key: {
                    "estimate": point[method][protocol]["photo_metrics"][key] - base[protocol]["photo_metrics"][key],
                    "paired_95": interval(draws[method][protocol][key] - draws["unadjusted"][protocol][key]),
                } for key in METRICS
            }
        contrasts[method] = comparison_row
    return {
        "counts": SUMMARY_COUNT, "no_valid_crop": SUMMARY_COUNT["selected"] - SUMMARY_COUNT["scorable"],
        "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "whole acquisition setup",
                      "stratified_by": ["species", "irrigation treatment"], "paired_by": "source_id"},
        "conditions": point, "contrasts": contrasts,
    }


def verify_metric_replay():
    baseline = baseline_rows()
    replay = comparison({"unadjusted": baseline, "identical_probe": baseline})
    for protocol in STAGES:
        expected = read_json(reference_path(protocol, "summary.json"))
        actual = replay["conditions"]["unadjusted"][protocol]
        assert actual["photo_metrics"] == expected["source"]
        for key in METRICS:
            np.testing.assert_allclose(actual["pointwise_95"][key],
                                       expected["bootstrap"]["intervals_95_percent"][f"pooled_source_{key}"],
                                       rtol=0, atol=1e-12)
            assert replay["contrasts"]["identical_probe"][protocol][key] == {"estimate": 0, "paired_95": [0, 0]}
    old_gap = read_json(BASELINE / STAGES["random"] / "results/comparison.json")["paired_uncertainty"]
    np.testing.assert_allclose(replay["contrasts"]["unadjusted"]["random_minus_holdout_accuracy_95"],
                               old_gap["paired_random_minus_holdout_95ci"]["accuracy"], rtol=0, atol=1e-12)
    return {key: replay["conditions"]["unadjusted"][key]["photo_metrics"] for key in STAGES}


def summarize_run(plan, job_directory):
    records = {"unadjusted": baseline_rows()}
    for method in METHODS:
        records[method] = {}
        for protocol in STAGES:
            jobs = [job for job in plan["jobs"] if job["method"] == method and job["protocol"] == protocol]
            assert len(jobs) == 30
            batch = []
            expected = {r["source_id"]: r["fold"] for r in records["unadjusted"][protocol]}
            for job in jobs:
                directory = job_directory(job)
                predictions = directory / "source_predictions.jsonl"
                result = read_json(directory / "evaluated.json")
                assert sha(predictions) == result["source_predictions_sha256"], predictions
                batch.extend(read_rows(predictions))
            assert {r["source_id"]: r["fold"] for r in batch} == expected
            records[method][protocol] = batch
    summary = comparison(records)
    summary.update(completed_utc=stamp(), plan_sha256=sha(HERE / "run_plan.json"))
    target = HERE / "results/summary.json"
    write(target, summary)
    table = [
        "# E4 조명 보정 후 환경 분리 결과", "",
        "| 조건 | 환경 분리 정확도 (95% 구간) | 환경 분리 macro-F1 (95% 구간) | 사진 무작위 정확도 (95% 구간) | 사진 무작위 macro-F1 (95% 구간) | 정확도 격차 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {"unadjusted": "무보정", "gray_world": "Gray-world 화이트밸런스", "color_jitter": "밝기·대비·색온도 증강"}
    for method, label in names.items():
        cells = [label]
        for protocol in STAGES:
            values = summary["conditions"][method][protocol]
            for metric, style in (("accuracy", ".2%"), ("macro_f1", ".4f")):
                value = format(values["photo_metrics"][metric], style)
                bounds = "–".join(format(x, style) for x in values["pointwise_95"][metric])
                cells.append(f"{value} ({bounds})")
        cells.append(f'{100 * summary["contrasts"][method]["random_minus_holdout_accuracy"]:.2f}%p')
        table.append("| " + " | ".join(cells) + " |")
    table.extend(["", "사진 단위 24,705장과 촬영 설정 90개를 집계했다. 방법별 대응 차이와 방향·종별 결과는 같은 폴더의 summary.json에 있다.", ""])
    (target.parent / "Results.md").write_text("\n".join(table), encoding="utf-8")
    return target
