"""Report held-out photograph-level results on the predeclared paired cohorts."""

from collections import defaultdict

import numpy as np

from design import CODES, FOLDS, HERE, PLAN, read_json, sha, stamp, write
from e4_inputs import SOURCE_FIELDS, read_rows
from e4_metrics import baseline_rows, comparison, interval, metrics_from_matrices, setup_draws
from evaluate_all import confusion, metrics


RESULTS = HERE / "results"


def predictions(job):
    path = HERE / "runs" / job["id"]
    meta = read_json(path / "evaluated.json")
    assert meta["plan_sha256"] == sha(PLAN)
    name = "source_predictions.jsonl"
    assert sha(path / name) == meta["prediction_hashes"][name]
    rows = read_rows(path / name)
    assert len(rows) == job["counts"]["test"]["photos"]
    assert metrics(confusion(rows)) == meta["photo_metrics"]
    return rows


def summarize_late(jobs):
    full = baseline_rows()["holdout"]
    by_id = {row["source_id"]: row for row in full}
    current, reference, folds = [], [], []
    for job in jobs:
        rows = predictions(job)
        matching = [by_id[r["source_id"]] for r in rows]
        for x, y in zip(rows, matching, strict=True):
            assert all(x[key] == y[key] for key in (*SOURCE_FIELDS, "leaf_crops", "fold")), x["source_id"]
        record = {"id": job["id"], "name": job["plant_name"], "direction": job["direction"],
                  "photo_counts": {role: v["photos"] for role, v in job["counts"].items()},
                  "late": metrics(confusion(rows)), "full_on_same_photos": metrics(confusion(matching))}
        folds.append(record)
        current.extend(rows)
        reference.extend(matching)
    assert len({r["source_id"] for r in current}) == len(current)
    groups, weights = setup_draws(by_id)
    setup_index = {full[ix[0]]["group"]: i for i, ix in enumerate(groups)}
    matrices = []
    for source in (reference, current):
        cms = np.zeros((len(setup_index), 3, 3), dtype=int)
        for row in source:
            cms[setup_index[row["group"]], row["label_index"], row["prediction_index"]] += 1
        matrices.append(np.einsum("rg,gab->rab", weights, cms))
    ref_draws, new_draws = [metrics_from_matrices(matrix) for matrix in matrices]
    pooled = {"late": metrics(confusion(current)), "full_on_same_photos": metrics(confusion(reference))}
    deltas = {key: {"effect": pooled["late"][key] - pooled["full_on_same_photos"][key],
                    "ci95": interval(new_draws[key] - ref_draws[key])} for key in new_draws}
    result = {"completed_utc": stamp(), "run_plan_sha256": sha(PLAN), "folds": folds, "pooled": pooled,
              "paired_change": deltas, "photos": len(current), "setups": len({r["group"] for r in current})}
    dest = RESULTS / "late_holdout.json"
    write(dest, result)
    lines = ["# 분석 2. 후반부 전용 환경 분리 평가", "",
             "하단 센서 분리 추정일에서 28일 이상 지난 자료만 학습·검증에 사용하고, 반대 장소의 후반부 사진으로 시험했다. "
             "원래 전체 기간 학습 모델의 기록도 같은 시험 사진에서 집계했다.", "",
             "| 종 | 학습 → 시험 | 후기 학습/검증/시험 사진 | 전체 기간 학습 정확도 | 후기 전용 정확도 | 전체 기간 macro-F1 | 후기 전용 macro-F1 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in folds:
        before, after = row["full_on_same_photos"], row["late"]
        places = {"L_to_B": "거실 → 베란다", "B_to_L": "베란다 → 거실"}
        n = "/".join(str(v) for v in row["photo_counts"].values())
        lines.append(f'| {row["name"]} | {places[row["direction"]]} | {n} | {before["accuracy"]:.2%} | '
                     f'{after["accuracy"]:.2%} | {before["macro_f1"]:.3f} | {after["macro_f1"]:.3f} |')
    before, after = pooled["full_on_same_photos"], pooled["late"]
    accuracy = deltas["accuracy"]
    low, high = [100 * x for x in accuracy["ci95"]]
    lines.extend(["", f'공통 시험 {len(current):,}장의 정확도는 전체 기간 학습 {before["accuracy"]:.2%}, '
                  f'후기 전용 학습 {after["accuracy"]:.2%}였다. 차이는 {100 * accuracy["effect"]:+.2f}%p '
                  f'(촬영 설정 부트스트랩 95% 구간 {low:+.2f}~{high:+.2f}%p)다.', "",
                  "학습 사진 수와 내부 검증 날짜도 모델 간에 달라, 결과는 두 학습 설정의 성능 차이로 해석한다. "
                  "관수처리와 일치하는 RGB 단서의 이전 가능성은 이 세 종과 두 촬영 장소에서 평가했다.", "",
                  "[분석 계획](../Protocol.md) · [혼동행렬과 전체 집계](late_holdout.json)", ""])
    (RESULTS / "Late_Holdout_Results_KO.md").write_text("\n".join(lines), encoding="utf-8")
    print(dest, flush=True)


def summarize_mask(jobs):
    baseline = baseline_rows()
    masks = defaultdict(list)
    for job in jobs:
        rows = predictions(job)
        masks[job["protocol"]].extend(rows)
    assert len(jobs) == 4 * len(CODES)
    for protocol in FOLDS:
        assert {r["source_id"]: r["fold"] for r in masks[protocol]} == {
            r["source_id"]: r["fold"] for r in baseline[protocol]
        }
    result = comparison({"unadjusted": baseline, "polygon_only": masks})
    result.update(completed_utc=stamp(), plan_sha256=sha(PLAN), mask_rgb=[235, 237, 240],
                  species_mask_coverage={code: read_json(RESULTS / "mask_inputs" / f"{code}.json") for code in CODES})
    dest = RESULTS / "mask_factorial.json"
    write(dest, result)
    lines = ["# 분석 3. 지정 잎 마스킹 2×2 실험", "",
             "기존 사각형 crop 15종 평가와, 학습·검증·시험 입력에서 지정 잎 밖을 회색으로 채운 평가를 동일한 사진으로 비교했다. "
             "표의 95% 구간은 촬영 설정을 단위로 두 입력 조건을 함께 재표집해 산출했다.", "",
             "| 입력 | 환경 분리 정확도 (95% 구간) | 환경 분리 macro-F1 | 사진 무작위 정확도 (95% 구간) | 사진 무작위 macro-F1 |",
             "|---|---:|---:|---:|---:|"]
    for key, name in (("unadjusted", "사각형 crop"), ("polygon_only", "지정 잎만 남긴 crop")):
        values = [name]
        for protocol in FOLDS:
            arm = result["conditions"][key][protocol]
            lo, hi = arm["pointwise_95"]["accuracy"]
            values.extend([f'{arm["photo_metrics"]["accuracy"]:.2%} ({lo:.2%}–{hi:.2%})', f'{arm["photo_metrics"]["macro_f1"]:.3f}'])
        lines.append("| " + " | ".join(values) + " |")
    contrasts = result["contrasts"]["polygon_only"]
    lines.append("")
    for protocol, name in (("holdout", "환경 분리"), ("random", "사진 무작위")):
        value = contrasts[protocol]["accuracy"]
        lo, hi = [100 * x for x in value["paired_95"]]
        lines.append(f'{name}에서 마스킹 후 정확도는 {100 * value["estimate"]:+.2f}%p 변화했다 '
                     f'(대응 95% 구간 {lo:+.2f}~{hi:+.2f}%p).')
    lines.extend(["", "폴리곤 안의 픽셀에는 잎 모양, 잎 표면 질감과 조명의 영향이 함께 남을 수 있다. "
                  "결과는 남긴 영역의 정보로 얻을 수 있는 성능을 보여준다.", "",
                  "[분석 계획](../Protocol.md) · [종별·방향별 상세 집계](mask_factorial.json)", ""])
    (RESULTS / "Mask_Factorial_Results_KO.md").write_text("\n".join(lines), encoding="utf-8")
    print(dest, flush=True)
