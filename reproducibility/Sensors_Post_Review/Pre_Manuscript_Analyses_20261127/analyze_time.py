"""Re-use the frozen photo predictions and independent human ratings by time window."""

from collections import Counter
from datetime import date
import os
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
POST = HERE.parent
RESULTS = HERE / "results"
SENSOR = POST / "Pre_Manuscript_Checks_20261127/results/treatment_sensor_dates.json"
E6 = POST / "E6_Visible_Symptoms_Audit_20261124/analysis_only"
sys.path.insert(0, str(POST / "E7_Collection_Week_20261124"))
from run_e7 import PROTOCOLS, collect_inputs, window_summary
from e4_inputs import read_json, reference_path, sha, stamp, write
from e4_metrics import BOOTSTRAP_SEED, RESAMPLES, interval


RATINGS = ("정상으로 보임", "과습 징후", "건조 징후", "판단 불가")
THRESHOLDS = ("10", "15", "20")
UNAVAILABLE = -10000
TIME_WINDOWS = (
    ("Before", -np.inf, 0), ("0–2", 0, 3), ("3–6", 3, 7), ("7–13", 7, 14),
    ("14–20", 14, 21), ("21–27", 21, 28), ("28+", 28, np.inf),
)
GAP_WINDOWS = (("<0", -np.inf, 0), ("0–<15", 0, 15), ("15–<30", 15, 30),
               ("30–<60", 30, 60), ("60+", 60, np.inf))


def sensor_records():
    data = read_json(SENSOR)
    assert data["primary_sensor_threshold"] == 15 and data["consecutive_calendar_days"] == 3
    assert data["direct_treatment_onset_dates_in_retained_metadata"] == 0
    by_key = {(row["species_code"], row["place"]): row for row in data["records"]}
    assert len(by_key) == 30
    return by_key


def sensor_age(rows, records, threshold):
    anchors = {}
    for key, record in records.items():
        result = record["thresholds"][threshold]
        if result["type"] == "B":
            anchors[key] = date.fromisoformat(result["inferred_sensor_separation_date"])

    def age(row):
        anchor = anchors.get((row["species_code"], row["place"]))
        return (date.fromisoformat(row["date"]) - anchor).days if anchor else UNAVAILABLE

    return anchors, np.array([age(row) for row in rows])


def same_setups(early, late, groups):
    shared = np.intersect1d(groups[early], groups[late])
    keep = np.isin(groups, shared)
    return early & keep, late & keep, shared


def bootstrap_accuracy(mask, correct, groups, weights):
    n_groups = weights.shape[1]
    chosen = groups[mask]
    grouped_n = np.bincount(chosen, minlength=n_groups)
    hit = np.stack([np.bincount(chosen, weights=correct[mask, i], minlength=n_groups)
                    for i in range(correct.shape[1])], axis=1)
    n = (weights @ grouped_n)[:, None]
    draws = np.divide(weights @ hit, n, out=np.full((len(n), hit.shape[1]), np.nan), where=n > 0)
    return draws


def contrast(early, late, correct, groups, weights, names):
    early, late, shared = same_setups(early, late, groups)
    result = {"common_setups": len(shared), "early_photos": int(early.sum()), "late_photos": int(late.sum())}
    if not len(shared):
        return result
    delta = bootstrap_accuracy(late, correct, groups, weights) - bootstrap_accuracy(early, correct, groups, weights)
    result["accuracy"] = {}
    for i, name in enumerate(names):
        early_rate, late_rate = (float(correct[mask, i].mean()) for mask in (early, late))
        finite = delta[:, i][np.isfinite(delta[:, i])]
        result["accuracy"][name] = {"early": early_rate, "late": late_rate, "change": late_rate - early_rate,
                                     "ci95": interval(finite), "valid_resamples": len(finite)}
    return result


def summarize_time(rows, correct, groups, weights, records):
    def windows(values, scope, rules):
        result = []
        for name, start, end in rules:
            mask = scope & (values >= start) & (values < end)
            result.append({"window": name, **(window_summary(mask, rows, correct, groups, weights)
                                              if mask.any() else {"photos": 0})})
        assert sum(row["photos"] for row in result) == scope.sum()
        return result

    elapsed = {}
    for threshold in THRESHOLDS:
        anchors, age = sensor_age(rows, records, threshold)
        elapsed[threshold] = {
            "species_location_pairs": len(anchors),
            "excluded_photos_without_anchor": int((age == UNAVAILABLE).sum()),
            "windows": windows(age, age != UNAVAILABLE, TIME_WINDOWS),
            "same_setup_week_1_vs_day_28_plus": contrast((age >= 0) & (age <= 6), age >= 28,
                                                        correct, groups, weights, PROTOCOLS),
        }
    gaps = np.array([records[row["species_code"], row["place"]]["daily_gap_on_complete_triplets"].get(row["date"], np.nan)
                     for row in rows])
    missing_anchor = np.array([records[row["species_code"], row["place"]]["thresholds"]["15"]["type"] != "B"
                               for row in rows])
    gap_results = {}
    for name, scope in (("all", np.ones(len(rows), dtype=bool)), ("without_sensor_separation_estimate", missing_anchor)):
        usable = scope & np.isfinite(gaps)
        gap_results[name] = {"unmatched_photos": int((scope & ~np.isfinite(gaps)).sum()),
                             "windows": windows(gaps, usable, GAP_WINDOWS)}
    return {"analysis": "Photograph-level irrigation treatment classification",
            "n_photos": len(rows), "uniform_chance": 1 / 3, "sensor_thresholds": elapsed,
            "same_day_sensor_gap": gap_results}


def summarize_e6(rows, groups, weights, records):
    key = read_json(E6 / "sample_key.json")["records"]
    rating = read_json(E6 / "independent_ratings.json")["ratings"]
    index = {row["source_id"]: pos for pos, row in enumerate(rows)}
    assert len(key) == len({row["source_id"] for row in key}) == len({row["id"] for row in key}) == 300
    positions = [index[row["source_id"]] for row in key]
    for row, index_position in zip(key, positions, strict=True):
        assert all(row[field] == rows[index_position][field] for field in ("label_index", "species_code", "group", "date", "place"))
    groups = groups[positions]
    truth = np.array([row["label_index"] for row in key])
    classifications = np.column_stack([[RATINGS.index(rater[row["id"]]) for row in key] for rater in rating])
    correct = classifications == truth[:, None]
    assert correct.sum(axis=0).tolist() == [98, 98]
    assert (classifications == 3).sum(axis=0).tolist() == [1, 10]
    names = ("rater_1", "rater_2")

    def summarize(name, mask):
        count = int(mask.sum())
        output = {"window": name, "photos": count, "setups": len(np.unique(groups[mask])),
                  "treatment_counts": np.bincount(truth[mask], minlength=3).tolist()}
        if not count:
            return output
        draws = bootstrap_accuracy(mask, correct, groups, weights)
        output["raters"] = {}
        for i, name in enumerate(names):
            report = np.zeros((3, 4), dtype=int)
            np.add.at(report, (truth[mask], classifications[mask, i]), 1)
            hits, assessable = int(correct[mask, i].sum()), int(report[:, :3].sum())
            values = draws[:, i][np.isfinite(draws[:, i])]
            output["raters"][name] = {"matches": hits, "rate": hits / count, "ci95": interval(values),
                                      "indeterminate": count - assessable, "determinate": assessable,
                                      "rate_determinate": hits / assessable if assessable else None,
                                      "confusion_truth_by_rating": report.tolist()}
        output["exact_rater_agreement"] = int((classifications[mask, 0] == classifications[mask, 1]).sum())
        return output

    _, age = sensor_age(key, records, "15")
    capture_age = np.array([(date.fromisoformat(row["date"]) - date.fromisoformat(
        records[row["species_code"], row["place"]]["first_capture_in_cohort"])).days for row in key])
    assert capture_age.min() >= 0
    def split(values):
        return (values >= 0) & (values < 28), values >= 28

    sensor_early, sensor_late = split(age)
    capture_early, capture_late = split(capture_age)
    return {"all": summarize("Overall", np.ones(len(key), dtype=bool)),
            "class_order": RATINGS, "threshold_15": [summarize("Before", (age != UNAVAILABLE) & (age < 0)),
                                                     summarize("0–27", sensor_early), summarize("28+", sensor_late)],
            "missing_anchor": int((age == UNAVAILABLE).sum()),
            "first_capture": [summarize("0–27", capture_early), summarize("28+", capture_late)],
            "same_setup_sensor_early_vs_late": contrast(sensor_early, sensor_late, correct, groups, weights, names),
            "same_setup_capture_early_vs_late": contrast(capture_early, capture_late, correct, groups, weights, names)}


def time_rate(row, key):
    number = row["accuracy"][key]
    low, high = number["ci95"]
    return f'{number["estimate"]:.2%} ({low:.2%}–{high:.2%})'


def write_report(clock, e6):
    main = clock["sensor_thresholds"]["15"]
    lines = ["# 시점별 관수처리 분류와 E6 육안 판정", "", "## 분석 1. 기존 예측의 시간축 재집계", "",
             f"촬영 시점과 처리 시점의 관계를 확인하기 위해 두 분할의 공통 사진 {clock['n_photos']:,}장을 대조했다. "
             f"주 분석의 시간축은 {main['species_location_pairs']}개 종·장소 조합의 하단 센서 분리 추정일이다. "
             "실제 관수 실시일은 구축기관 기록으로 확인할 사항이다.", ""]
    for title, batch in [("센서 분리 추정일에서 경과한 일수", main["windows"]),
                         ("분리일 추정이 어려운 조합의 날짜별 과습–건조 센서 차이", clock["same_day_sensor_gap"]["without_sensor_separation_estimate"]["windows"])]:
        lines.extend([f"### {title}", "",
                     "| 구간 | 사진 | 설정 | 환경 분리 정확도 (95% 구간) | 무작위 분할 정확도 (95% 구간) |",
                     "|---|---:|---:|---:|---:|"])
        for row in batch:
            shown = {"Before": "추정일 전", "28+": "28일 이후"}.get(row["window"], row["window"])
            if row["photos"]:
                lines.append(f'| {shown} | {row["photos"]:,} | {row["setups"]} | {time_rate(row, "holdout")} | {time_rate(row, "random")} |')
            else:
                lines.append(f'| {shown} | 0 | 0 | — | — |')
        lines.append("")
    shared = main["same_setup_week_1_vs_day_28_plus"]
    holdout_change = shared["accuracy"]["holdout"]
    low, high = [100 * x for x in holdout_change["ci95"]]
    alternative = {cutoff: clock["sensor_thresholds"][cutoff]["same_setup_week_1_vs_day_28_plus"]["accuracy"]["holdout"]
                   for cutoff in ("10", "20")}
    lines.extend([
        f'두 시점 모두 사진이 있었던 {shared["common_setups"]}개 설정에서 0–6일({shared["early_photos"]:,}장)과 '
        f'28일 이후({shared["late_photos"]:,}장)를 비교했다. '
        + " ".join(f'{label} 정확도는 {shared["accuracy"][p]["early"]:.2%}에서 {shared["accuracy"][p]["late"]:.2%}로 바뀌었다.'
                   for p, label in (("holdout", "환경 분리"), ("random", "무작위 분할"))),
        "", f'15눈금 기준에서 환경 분리의 변화는 {100 * holdout_change["change"]:+.2f}%p'
        f' (95% 구간 {low:+.2f}~{high:+.2f}%p)였다. 10눈금과 20눈금에서도 변화의 점 추정치는 각각 '
        f'{100 * alternative["10"]["change"]:+.2f}%p, {100 * alternative["20"]["change"]:+.2f}%p였으며 두 구간 모두 0을 포함했다. '
        "시간이나 센서 차이가 커질수록 정확도가 일정하게 오르는 형태는 관찰되지 않았다. 사진의 구성과 수가 날짜·센서 구간별로 달라질 수 있어, "
        "관찰한 차이만으로 경과일의 효과를 따로 추정하기 어렵다.",
        "", "## 분석 4. 두 평가자의 시기별 육안 일치율", "",
        "관수처리 라벨과 일치한 사진 수를 분리 시점과 첫 촬영 시점 기준으로 각각 집계했다. 분모에는 판단 불가도 포함했다.", "",
        "| 시간축 | 구간 | 사진 | 설정 | 평가자 1 | 평가자 2 |", "|---|---|---:|---:|---:|---:|",
    ])
    for axis, batch in [("전체", [e6["all"]]), ("센서 분리 추정일", e6["threshold_15"]), ("첫 확보 촬영일", e6["first_capture"])]:
        for row in batch:
            cells = [f'{x["matches"]}/{row["photos"]} ({x["rate"]:.2%})' for x in row.get("raters", {}).values()]
            cells = cells or ["—", "—"]
            shown = {"Overall": "전체", "Before": "추정일 전", "28+": "28일 이후"}.get(row["window"], row["window"])
            lines.append(f'| {axis} | {shown} | {row["photos"]} | {row["setups"]} | {cells[0]} | {cells[1]} |')
    paired = e6["same_setup_sensor_early_vs_late"]
    lines.extend(["", f'센서 분리 시점 기준 집계에는 추정일이 없는 {e6["missing_anchor"]}장이 빠진다. '
                  f'초기와 후기 모두 관측한 {paired["common_setups"]}개 설정에서는 평가자 1이 '
                  f'{paired["accuracy"]["rater_1"]["early"]:.0%}→{paired["accuracy"]["rater_1"]["late"]:.0%}, '
                  f'평가자 2가 {paired["accuracy"]["rater_2"]["early"]:.0%}→{paired["accuracy"]["rater_2"]["late"]:.0%}였다. '
                  "두 평가자의 변화에 대한 95% 구간은 모두 0을 포함해, 센서 분리 뒤 시간이 지난 사진을 두 평가자가 일관되게 더 잘 구별했다는 근거는 제한적이다. "
                  "처리별 혼동과 판단 불가를 제외한 분모는 집계 파일에 포함했다.", "",
                  "[분석 계획](../Protocol.md) · [시점별 정확도와 센서 차이 집계](time_accuracy.json) · [E6 집계](e6_early_late.json) · [시점별 정확도 그림](time_accuracy.png)", ""])
    (RESULTS / "Temporal_Results_KO.md").write_text("\n".join(lines), encoding="utf-8")


def plot(clock):
    os.environ["MPLCONFIGDIR"] = str(HERE / ".cache/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        (clock["sensor_thresholds"]["15"]["windows"], "Days from estimated sensor separation"),
        (clock["same_day_sensor_gap"]["without_sensor_separation_estimate"]["windows"], "Daily wet − dry lower-sensor gap (units)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.8), sharex="col", gridspec_kw={"height_ratios": [3.2, 1]})
    fig.subplots_adjust(left=0.076, right=0.985, bottom=0.13, top=0.86, wspace=0.21, hspace=0.19)
    for column, (batch, xlabel) in enumerate(panels):
        scores, counts = axes[:, column]
        scores.set_title(("14 pairs with a separation estimate", "Pairs without a separation estimate")[column], loc="left", fontsize=10)
        n = np.array([row["photos"] for row in batch])
        positions = np.arange(len(batch))
        for k, (protocol, label, color) in enumerate((("holdout", "Held-out environment", "#0072B2"),
                                                      ("random", "Photo-random split", "#B73E20"))):
            summaries = [row["accuracy"][protocol] for row in batch if row["photos"]]
            y = np.array([x["estimate"] for x in summaries]) * 100
            lo, hi = np.array([x["ci95"] for x in summaries]).T * 100
            scores.errorbar(positions[n > 0] + (k - 0.5) * 0.16, y,
                            yerr=np.maximum(0, np.stack((y - lo, hi - y))), fmt="o", color=color, capsize=3, label=label)
        scores.axhline(100 / 3, color="#657482", linestyle="--", linewidth=1)
        scores.set(ylim=(0, 104), yticks=(0, 25, 50, 75, 100))
        scores.grid(axis="y", color="#e2e7ec", zorder=0)
        counts.bar(positions, n, width=0.61, color="#7e96a9")
        counts.set_xticks(positions, [row["window"] for row in batch], fontsize=9)
        counts.set(xlabel=xlabel, ylim=(0, max(n) * 1.31))
        for i, count in enumerate(n):
            if count:
                counts.text(i, count + max(n) * 0.04, f"{count:,}", ha="center", fontsize=8)
        for axis in (scores, counts):
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Photograph accuracy (%)")
    axes[1, 0].set_ylabel("Photos")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.98), frameon=False, ncol=2)
    fig.text(0.076, 0.028, "Error bars show paired setup-bootstrap 95% intervals. Dashed line marks uniform three-class guessing.", fontsize=9)
    fig.savefig(RESULTS / "time_accuracy.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    records = sensor_records()
    rows, _, correct, groups, weights = collect_inputs()
    timing = summarize_time(rows, correct, groups, weights, records)
    e6 = summarize_e6(rows, groups, weights, records)
    base = {"completed_utc": stamp(), "protocol_sha256": sha(HERE / "Protocol.md"),
            "sensor_data_sha256": sha(SENSOR), "resamples": RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED}
    timing.update(base, prediction_sha256={p: sha(reference_path(p, "all_source_predictions.jsonl")) for p in PROTOCOLS})
    e6.update(base, sample_key_sha256=sha(E6 / "sample_key.json"), rating_sha256=sha(E6 / "independent_ratings.json"))
    write(RESULTS / "time_accuracy.json", timing)
    write(RESULTS / "e6_early_late.json", e6)
    plot(timing)
    write_report(timing, e6)
    print(RESULTS / "Temporal_Results_KO.md", flush=True)


if __name__ == "__main__":
    main()
