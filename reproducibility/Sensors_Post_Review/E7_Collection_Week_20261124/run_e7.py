"""Compare archived photograph predictions over fixed image-collection weeks."""

from collections import Counter
from datetime import date, timedelta
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.with_name("E4_Lighting_Transfer_20261120")))
from e4_inputs import SOURCE_FIELDS, SUMMARY_COUNT, read_json, reference_path, sha, stamp, write
from e4_metrics import BOOTSTRAP_SEED, RESAMPLES, align, baseline_rows, interval, setup_draws

PROTOCOLS = ("holdout", "random")
REFERENCE = date(2023, 8, 24)
FIRST_CAPTURE = date(2023, 8, 22)
LAST_CAPTURE = date(2023, 10, 22)


def collect_inputs():
    archived = baseline_rows()
    anchor = {row["source_id"]: row for row in archived["holdout"]}
    ordered = {protocol: align(rows, anchor) for protocol, rows in archived.items()}
    for holdout, random in zip(ordered["holdout"], ordered["random"], strict=True):
        assert all(holdout[key] == random[key] for key in SOURCE_FIELDS), holdout["source_id"]
        assert holdout["leaf_crops"] == random["leaf_crops"] > 0, holdout["source_id"]

    rows = ordered["holdout"]
    dates = np.array([date.fromisoformat(row["date"]) for row in rows], dtype="datetime64[D]")
    assert dates.min().item() == FIRST_CAPTURE and dates.max().item() == LAST_CAPTURE
    assert sum(row["leaf_crops"] for row in rows) == SUMMARY_COUNT["crops"]
    correct = np.column_stack([
        [row["prediction_index"] == row["label_index"] for row in ordered[protocol]]
        for protocol in PROTOCOLS
    ])
    setups, weights = setup_draws(anchor)
    groups = np.full(len(rows), -1, dtype=int)
    for setup_index, indices in enumerate(setups):
        groups[indices] = setup_index
    assert np.all(groups >= 0)
    return rows, dates, correct, groups, weights


def window_summary(mask, rows, correct, groups, weights):
    n = int(mask.sum())
    assert n > 0
    by_setup = groups[mask]
    setup_count = weights.shape[1]
    counts = np.bincount(by_setup, minlength=setup_count)
    hits = np.column_stack([
        np.bincount(by_setup, weights=correct[mask, i], minlength=setup_count).astype(int)
        for i in range(len(PROTOCOLS))
    ])
    bootstrap_counts = weights @ counts
    valid = bootstrap_counts > 0
    assert valid.any()
    draws = (weights[valid] @ hits) / bootstrap_counts[valid, None]
    accuracies = hits.sum(axis=0) / n
    selected = [rows[i] for i in np.flatnonzero(mask)]

    return {
        "photos": n,
        "setups": int(np.count_nonzero(counts)),
        "species": len({row["species_code"] for row in selected}),
        "capture_dates": len({row["date"] for row in selected}),
        "place_counts": dict(sorted(Counter(row["place"] for row in selected).items())),
        "treatment_counts": dict(sorted(Counter(row["label"] for row in selected).items())),
        "valid_resamples": int(valid.sum()),
        "accuracy": {
            protocol: {
                "correct": int(hits[:, i].sum()),
                "estimate": float(accuracies[i]),
                "ci95": interval(draws[:, i]),
            }
            for i, protocol in enumerate(PROTOCOLS)
        },
        "random_minus_holdout": {
            "estimate": float(accuracies[1] - accuracies[0]),
            "ci95": interval(draws[:, 1] - draws[:, 0]),
        },
    }


def calendar_periods(reference):
    if reference > FIRST_CAPTURE:
        yield None, FIRST_CAPTURE, reference - timedelta(days=1)
    for week in range(1, (LAST_CAPTURE - reference).days // 7 + 2):
        start = reference + timedelta(days=(week - 1) * 7)
        yield week, start, min(start + timedelta(days=6), LAST_CAPTURE)


def weekly_results(reference, rows, dates, correct, groups, weights, pooled):
    periods = []
    for week, start, end in calendar_periods(reference):
        mask = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
        outcome = window_summary(mask, rows, correct, groups, weights)
        periods.append({"week": week, "start": start.isoformat(), "end": end.isoformat(), **outcome})
    assert sum(period["photos"] for period in periods) == len(rows)
    for protocol in PROTOCOLS:
        assert sum(period["accuracy"][protocol]["correct"] for period in periods) == pooled["accuracy"][protocol]["correct"]
    return periods


def date_label(start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first.month == last.month:
        return f"{first.day}–{last.day} {last:%b}"
    return f"{first.day} {first:%b}–{last.day} {last:%b}"


def draw_figure(periods):
    os.environ["MPLCONFIGDIR"] = str(HERE / ".cache/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    positions = np.arange(len(periods))
    fig, (ax, counts) = plt.subplots(2, 1, figsize=(10.3, 5.65), sharex=True,
                                      gridspec_kw={"height_ratios": [3.6, 1.15]})
    fig.subplots_adjust(left=0.105, right=0.975, top=0.81, bottom=0.19, hspace=0.17)
    fig.text(0.105, 0.944, "Photograph accuracy by collection week", size=16, weight="bold")
    fig.text(0.105, 0.903, "15 species and 24,705 photographs evaluated under both split protocols.",
             size=9.5, color="#384858")

    for protocol, name, color, marker in (
        ("holdout", "Held-out environment", "#0072B2", "o"),
        ("random", "Matched photograph-random split", "#B73E20", "s"),
    ):
        y = np.array([p["accuracy"][protocol]["estimate"] for p in periods]) * 100
        limits = np.array([p["accuracy"][protocol]["ci95"] for p in periods]) * 100
        ax.vlines(positions, limits[:, 0], limits[:, 1], color=color, linewidth=1.24, zorder=2)
        for k in (0, 1):
            ax.hlines(limits[:, k], positions - 0.075, positions + 0.075, color=color, linewidth=1.12, zorder=2)
        ax.plot(positions[1:], y[1:], color=color, marker=marker, markersize=4.9, linewidth=1.9, label=name, zorder=3)
        ax.scatter(positions[:1], y[:1], color=color, marker=marker, s=25, zorder=3)

    ax.set(xlim=(-0.55, len(periods) - 0.45), ylim=(0, 106), ylabel="Photograph accuracy (%)")
    ax.set_yticks(np.arange(0, 101, 20))
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#dbe1e8", linewidth=0.7, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.006), ncol=2,
              frameon=False, borderaxespad=0, fontsize=9)

    n = np.array([p["photos"] for p in periods])
    counts.bar(positions, n, width=0.58, color="#aebcca", zorder=2)
    counts.set(ylim=(0, n.max() * 1.27), ylabel="Photographs", xlabel="Collection week (2023)")
    counts.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    counts.set_xticks(positions, [
        ("Pre" if p["week"] is None else f"Week {p['week']}") + "\n" + date_label(p["start"], p["end"])
        for p in periods
    ], fontsize=8)
    for x, count in zip(positions, n, strict=True):
        counts.text(x, count + n.max() * 0.025, f"{count:,}", ha="center", va="bottom", size=7.8, color="#283846")
    for axis in (ax, counts):
        axis.axvspan(-0.55, 0.5, color="#eff3f6", linewidth=0, zorder=0)
        axis.axvline(0.5, color="#8797a6", linestyle="--", linewidth=0.75, zorder=1)
    fig.text(0.105, 0.042, "Bars on accuracy points show pointwise 95% confidence intervals from 5,000 paired setup resamples.",
             size=8.3, color="#384858")
    fig.savefig(RESULTS / "weekly_accuracy.png", dpi=300, facecolor="white")
    fig.savefig(RESULTS / "weekly_accuracy.pdf", facecolor="white")
    plt.close(fig)


def accuracy_cell(result):
    low, high = result["ci95"]
    return f'{result["estimate"]:.2%} ({low:.2%}–{high:.2%})'


def gap_cell(result):
    low, high = [100 * x for x in result["ci95"]]
    return f'{100 * result["estimate"]:.2f} ({low:.2f}–{high:.2f})'


def write_report(summary):
    rows = summary["primary"]["periods"]
    week_one = next(p for p in rows if p["week"] == 1)
    sensitivity = summary["first_capture_sensitivity"]["periods"][0]
    table = [
        "# E7 수집 주차별 정확도",
        "",
        f'8월 24일부터 시작한 첫 주 {week_one["photos"]:,}장에서 사진 무작위 분할 정확도는 '
        f'{week_one["accuracy"]["random"]["estimate"]:.2%}, 환경 분리 정확도는 '
        f'{week_one["accuracy"]["holdout"]["estimate"]:.2%}였다.',
        "",
        "| 기간 | 촬영일 (2023) | 사진 수 | 촬영 설정 수 | 종 수 | 환경 분리 정확도 (95% CI) | 사진 무작위 정확도 (95% CI) | 무작위 − 환경 분리 (%p, 95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        week = "기준일 전" if row["week"] is None else f'{row["week"]}주차'
        table.append(f'| {week} | {date_label(row["start"], row["end"])} | {row["photos"]:,} | '
                     f'{row["setups"]} | {row["species"]} | {accuracy_cell(row["accuracy"]["holdout"])} | '
                     f'{accuracy_cell(row["accuracy"]["random"])} | {gap_cell(row["random_minus_holdout"])} |')
    table.extend([
        "",
        "같은 원본 사진 24,705장을 두 분할에서 평가했다. 95% 신뢰구간은 종과 관수처리로 층화한 촬영 설정을 "
        "5,000회 대응 재표집해 구했다. 주차별 정확도의 분모는 그 주에 촬영된 사진 수다.",
        "",
        f'첫 촬영일인 8월 22일을 기준으로 계산한 첫 주({sensitivity["photos"]:,}장)의 환경 분리 정확도는 '
        f'{accuracy_cell(sensitivity["accuracy"]["holdout"])}였고, 사진 무작위 정확도는 '
        f'{accuracy_cell(sensitivity["accuracy"]["random"])}였다. 전체 주차 결과는 집계 파일에 있다.',
        "",
        "시간축은 촬영 시점을 나타낸다. 관수처리 시작 이후의 성능과 연결하려면 화분별 처리 개시일과 "
        "촬영 당시 증상 기록이 필요하다. 주차별 종과 촬영 설정 구성은 표에 제시했다.",
        "",
        "[보충자료용 PDF](weekly_accuracy.pdf) · [PNG](weekly_accuracy.png) · [전체 집계](summary.json) · [분석 설계](../Protocol.md)",
        "",
    ])
    (RESULTS / "Results.md").write_text("\n".join(table), encoding="utf-8")


def main():
    rows, dates, correct, groups, weights = collect_inputs()
    pooled = window_summary(np.ones(len(rows), dtype=bool), rows, correct, groups, weights)
    for protocol in PROTOCOLS:
        archived = read_json(reference_path(protocol, "summary.json"))
        result = pooled["accuracy"][protocol]
        assert result["estimate"] == archived["source"]["accuracy"]
        np.testing.assert_allclose(result["ci95"],
                                   archived["bootstrap"]["intervals_95_percent"]["pooled_source_accuracy"],
                                   atol=1e-12, rtol=0)
    primary = weekly_results(REFERENCE, rows, dates, correct, groups, weights, pooled)
    sensitivity = weekly_results(FIRST_CAPTURE, rows, dates, correct, groups, weights, pooled)
    assert primary[0]["week"] is None and primary[0]["photos"] == 151
    summary = {
        "completed_utc": stamp(),
        "scope": "Archived MobileNetV3-Large photograph-level irrigation-treatment labels",
        "counts": SUMMARY_COUNT,
        "bootstrap": {"unit": "acquisition setup", "strata": ["species", "irrigation treatment"],
                      "draws": RESAMPLES, "seed": BOOTSTRAP_SEED, "interval": "pointwise percentile 95%"},
        "inputs": {protocol: {
            "path": str(reference_path(protocol, "all_source_predictions.jsonl").relative_to(HERE.parent)),
            "sha256": sha(reference_path(protocol, "all_source_predictions.jsonl")),
        } for protocol in PROTOCOLS},
        "protocol_sha256": sha(HERE / "Protocol.md"),
        "overall": pooled,
        "primary": {"reference_date": REFERENCE.isoformat(), "periods": primary},
        "first_capture_sensitivity": {"reference_date": FIRST_CAPTURE.isoformat(), "periods": sensitivity},
    }
    write(RESULTS / "summary.json", summary)
    draw_figure(primary)
    write_report(summary)
    print(RESULTS / "Results.md")


if __name__ == "__main__":
    main()
