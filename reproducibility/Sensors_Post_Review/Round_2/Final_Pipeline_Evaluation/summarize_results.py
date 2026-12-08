"""Check every evaluation and consolidate the publication numbers with their denominators."""

import argparse
from collections import defaultdict

from protocol import BASELINE, HERE, LOCK, TAU, primary
from freeze_test import write_text_atomic


def pct(x):
    return f"{100 * x:.2f}%"


def ratio(n, d):
    return f"{n:,}/{d:,} ({pct(n / d)})" if d else f"{n:,}/{d:,}"


def fraction(result):
    return ratio(result["count"], result["denominator"])


def ci(interval):
    return "–".join(pct(value) for value in interval)


def closed_set(rows):
    labels = list(primary.CODES)
    indexes = {label: idx for idx, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for row in rows:
        matrix[indexes[row["species_code"]]][indexes[row["predicted_species"]]] += 1
    results = {}
    for idx, label in enumerate(labels):
        true_pos = matrix[idx][idx]
        reference = sum(matrix[idx])
        predicted = sum(row[idx] for row in matrix)
        results[label] = {"n": reference, "predicted_n": predicted, "correct_n": true_pos,
                          "precision": true_pos / predicted if predicted else 0.,
                          "recall": true_pos / reference if reference else 0.,
                          "f1": 2 * true_pos / (reference + predicted) if reference + predicted else 0.}
    assert all(r["n"] for r in results.values()) and sum(r["n"] for r in results.values()) == len(rows)
    return {"class_order": labels, "confusion_matrix": matrix, "n": len(rows), "by_class": results,
            "macro_f1": sum(r["f1"] for r in results.values()) / len(labels)}


def group_intervals(rows):
    import numpy as np
    by_setup = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for r in rows:
        correct = r["species_code"] == r["predicted_species"]
        by_setup[r["place"], r["setup_group"]] += (1, correct, r["accepted"], correct and r["accepted"])
    rng = np.random.default_rng(42)
    samples = np.zeros((5000, 4))
    for place in ("L", "B"):
        values = np.asarray([v for (loc, _), v in sorted(by_setup.items()) if loc == place])
        if len(values):
            samples += values[rng.integers(len(values), size=(len(samples), len(values)))].sum(axis=1)
    return {name: np.quantile(samples[:, i] / samples[:, 0], [.025, .975]).tolist() for i, name in enumerate(
        ("accuracy_before_gate", "acceptance", "accepted_and_correct_all_targets"), start=1)}


def checked_rows(folder):
    summary = primary.read_json(folder / "summary.json")
    path = folder / "predictions.jsonl"
    assert summary["predictions_sha256"] == primary.file_hash(path)
    rows = list(primary.rows(path))
    assert all(r["accepted"] == (r["score"] >= TAU) for r in rows)
    return summary, rows


def result_text(leaf, paired_report, separate_web):
    protocol = primary.read_json(LOCK)
    calibration = primary.read_json(HERE / "calibration.json")
    internal, inside_rows = checked_rows(BASELINE)
    external, outside_rows = checked_rows(HERE / "plantclef")
    target = [r for r in outside_rows if r["group"] == "target"]
    base_c = closed_set(inside_rows)
    external_c = closed_set(target)
    assert (base_c["n"], external_c["n"], len(outside_rows)) == (1800, 239, 546)
    col = internal["internal_plant_identification"]["full"]
    assert sum(r["correct_n"] for r in base_c["by_class"].values()) == col["accuracy_before_gate"]["count"]
    ext = external["target_identification"]
    assert sum(r["correct_n"] for r in external_c["by_class"].values()) == ext["accuracy_before_gate"]["count"]
    inside_ci = group_intervals(inside_rows)
    primary.write_json(HERE / "plant_identification.json", {
        "gate": TAU,
        "internal_AIHUB_1800": {"metrics": col, "setup_bootstrap_95ci": inside_ci, "closed_set": base_c},
        "external_PlantCLEF_targets_239": {"metrics": ext, "closed_set": external_c},
        "separate_original_web_test": separate_web,
    })
    content = [
        "# PhytoAssist 최종 구성 평가 결과", "",
        "**종 식별 임계값 0.99426.** 실제 계산값은 " + f"`{TAU}`를 사용했다. "
        "별도 보정 세트에서 비대상 근연군 9장을 제외한 뒤 비대상 오수용률 3% 미만을 적용했다. "
        "보정 결과는 비대상 오수용 " + ratio(calibration["non_target_accepted"], calibration["non_target_n"])
        + ", 대상 수용 " + ratio(calibration["target_accepted"], calibration["target_n"]) + "였다.", "",
        "고정 시험 1,800장은 15개 식물 클래스 × 2개 장소 × 3개 관수처리 조합에서 20장씩 뽑은 원본이다. "
        "전체 식물 검출기, 종 식별기, 잎 검출기의 개발 목록과 사진 ID·해시 중복은 0건이었다. "
        "관수처리 분류기는 거실과 베란다를 번갈아 시험 장소로 사용했으며, 개발 목록과 1,800장의 중복은 0건이었다.", "",
        "## 종 식별과 PlantCLEF 비대상 거부", "",
        "| 항목 | 고정 AI Hub 1,800장 | PlantCLEF 대상 239장 |",
        "|---|---:|---:|",
        f'| 임계값 적용 전 정확도 | {fraction(col["accuracy_before_gate"])} | {fraction(ext["accuracy_before_gate"])} |',
        f'| 임계값 적용 전 macro-F1 | {base_c["macro_f1"]:.4f} | {external_c["macro_f1"]:.4f} |',
        f'| 대상 수용 | {fraction(col["acceptance"])} | {fraction(ext["acceptance"])} |',
        f'| 전체 대상 중 수용·정확 식별 | {fraction(col["accepted_and_correct_all_targets"])} | {fraction(ext["accepted_and_correct_all_targets"])} |',
        f'| 수용 사진 중 정확 식별 | {fraction(col["accuracy_among_accepted"])} | {fraction(ext["accuracy_among_accepted"])} |',
        "",
        f'PlantCLEF 비대상 거부는 **{fraction(external["non_target_rejection"])}**, '
        f'AUROC는 **{external["roc_auroc"]:.4f}** '
        f'(95% 층화 부트스트랩 구간 {external["roc_auroc_95ci_stratified_bootstrap"][0]:.4f}–'
        f'{external["roc_auroc_95ci_stratified_bootstrap"][1]:.4f})였다. '
        'PlantCLEF의 두 근연 비대상 종 32장은 외부 시험에 포함했다.', "",
        "이 임계값에서 PlantCLEF 대상 사진에 결과를 제공하는 범위는 수용률과 전체 대상 중 정확 식별 비율에 나타난다. "
        "내부 결과의 설정 단위 신뢰구간과 종별 혼동행렬은 [종 식별 상세 결과](plant_identification.json)에 기록했다.", "",
        *([separate_web["publication_note"], ""] if separate_web else []),
        "## 잎 검출기", "",
        "동일한 1,280 px 평가 설정과 지정 잎 주석을 사용했다. 표의 AP는 식물 클래스별 검출기에 "
        "그 클래스의 정답 사진을 넣어 계산했다.", "",
    ]
    if leaf:
        device_file = HERE / "leaf_detectors/device_audit.json"
        skipped_file = HERE / "leaf_detectors/unscorable_annotation_check.json"
        if device_file.is_file():
            device = primary.read_json(device_file)["actual_device"]
            content += [f"검증과 시험은 모두 {device.upper()}에서 같은 설정으로 계산했다.", ""]
        if skipped_file.is_file():
            audit = primary.read_json(skipped_file)
            n = len(audit["photos"])
            labels = ", ".join(f'{protocol["names"][code]} {count}장' for code, count in audit["counts"].items())
            content += [f"시험 원본 1,800장 중 유효한 지정 잎 정답 상자가 없는 {n}장({labels})을 AP 계산에서 제외했다. "
                        "1,800장 종단 간 평가의 분모에는 이 사진들도 포함된다.", ""]
        content += [
            "| 식물 | 검증 사진 | 검증 AP50 | 검증 AP50–95 | 시험 사진 | 시험 AP50 | 시험 AP50–95 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for code, row in sorted(leaf["per_species"].items()):
            a, b = row["validation"], row["test"]
            m1, m2 = a["metrics"], b["metrics"]
            content.append(f'| {protocol["names"][code]} | {a["images_scored"]} | {m1["metrics/mAP50(B)"]:.4f} | '
                           f'{m1["metrics/mAP50-95(B)"]:.4f} | {b["images_scored"]} | {m2["metrics/mAP50(B)"]:.4f} | '
                           f'{m2["metrics/mAP50-95(B)"]:.4f} |')
        a, b = (leaf["aggregate"][r] for r in ("validation", "test"))
        m1, m2 = a["species_macro_means"], b["species_macro_means"]
        content.append(f'| **15종 평균** | **{a["scored_photos"]:,}** | **{m1["metrics/mAP50(B)"]:.4f}** | '
                       f'**{m1["metrics/mAP50-95(B)"]:.4f}** | **{b["scored_photos"]:,}** | '
                       f'**{m2["metrics/mAP50(B)"]:.4f}** | **{m2["metrics/mAP50-95(B)"]:.4f}** |')
        content.append("")
    else:
        content += ["검증·시험 집계 진행 중.", ""]
    content += [
        "## 1,800장 종단 간 평가", "",
        "| 단계 | 전체 1,800장 | AI Hub Training Source 목록 밖 400장 |",
        "|---|---:|---:|",
    ]
    for label, key in (("종 수용", "accepted"), ("관수처리 결과 제공", "treatment_output"),
                       ("종·관수처리 동시 일치", "joint_match")):
        content.append(f'| {label} | {ratio(internal["full"][key], 1800)} | {ratio(internal["outside_ts"][key], 400)} |')
    a, b = internal["full"], internal["outside_ts"]
    palm = internal["by_species"]["04"]
    content += [
        f'| 동시 일치율 95% 설정 단위 신뢰구간 | {ci(a["joint_ci95_within_observed_locations"])} | '
        f'{ci(b["joint_ci95_within_observed_locations"])} |',
        "",
        f'테이블야자는 120장 중 **{palm["usable_leaf"]}장**에서 사용 가능한 잎을 얻었고 '
        f'**{palm["usable_crops"]}개**의 크롭이 생성됐다. 종 식별 단계에서 {120 - palm["accepted"]}장을 거부했고 '
        f'수용된 사진 중 {palm["accepted"] - palm["usable_leaf"]}장에서는 사용 가능한 잎이 검출되지 않았다.', "",
        "## 동일 1,800장 시스템 짝 비교", "",
    ]
    if paired_report:
        a, b = paired_report["location_holdout"], paired_report["photo_random"]
        difference = paired_report["paired_joint_all_inputs"]
        point = difference["control_minus_heldout"]
        low, high = difference["paired_setup_bootstrap_95ci_within_locations"]
        content += [
            "두 조건은 시험 원본, 종 식별과 수용 임계값, 잎 크롭, 관수 규칙을 공유했다. "
            "무작위 분할 분류기 30개 중 10개는 1,800장을 제외하도록 대체 표본을 적용해 같은 학습 절차로 다시 학습했다.", "",
            f'- 장소 분리 분류기의 종·관수처리 동시 일치는 **{ratio(a["joint_match"], a["inputs"])}**였다.',
            f'- 사진 무작위 분할 분류기의 동시 일치는 **{ratio(b["joint_match"], b["inputs"])}**였다.',
            f'- 두 조건의 차이(무작위 − 장소 분리)는 **{100 * point:+.2f} 퍼센트포인트**였다. '
            f'95% 짝 비교 구간은 {100 * low:+.2f}~{100 * high:+.2f} 퍼센트포인트였다.', "",
            "해석 범위는 이 연구가 관찰한 촬영 설정의 워크플로 성능과 관수처리 라벨 일치다.", "",
        ]
    else:
        content += ["무작위 분할 분류기 학습·짝 비교 진행 중.", ""]
    content += [
        "## 근거 파일", "",
        "- [평가 설정](protocol.json)과 [임계값 보정 기록](calibration.json)",
        "- [PlantCLEF 예측 및 결과](plantclef/summary.json)와 [ROC 좌표](plantclef/roc_coordinates.json)",
        "- [종단 간 1,800장 결과](location_holdout/summary.json)",
    ]
    if leaf:
        content += ["- [잎 검출기 검증·시험 결과](leaf_detectors/summary.json)"]
    if paired_report:
        content += ["- [짝 비교 결과](paired_control/summary.json)와 [분류기 학습 대조](paired_control/training_plan.json)"]
    return "\n".join(content) + "\n"


def main(partial):
    leaf_path, pair_path = HERE / "leaf_detectors/summary.json", HERE / "paired_control/summary.json"
    leaf = primary.read_json(leaf_path) if leaf_path.is_file() else None
    paired_report = None
    if pair_path.is_file():
        paired_report, rows = checked_rows(pair_path.parent)
        assert len(rows) == 1800
        assert sum(primary.joint_match(r) for r in rows) == paired_report["photo_random"]["joint_match"]
    if leaf:
        assert set(leaf["per_species"]) == set(primary.CODES)
        for code, item in leaf["per_species"].items():
            assert item["test"]["images_selected"] == 120
            for role, record in item.items():
                assert primary.file_hash(leaf_path.parent / code / role / "inputs.jsonl") == record["input_list_sha256"]
    if not partial:
        assert leaf and paired_report
    web = HERE / "web_test_provenance.json"
    evidence = primary.read_json(web) if web.is_file() else None
    write_text_atomic(HERE / "Results_KO.md", result_text(leaf, paired_report, evidence))
    print("Updated evaluation results", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    main(args.partial)
