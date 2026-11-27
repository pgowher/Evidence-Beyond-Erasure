"""How far may the assumed governance rates be wrong before the conclusions change?

Uses only outputs that ``simUp.py --output-dir runs/publication`` has written.
Run from the repository root:
    python rate_headroom_analysis.py

Batched anchor demand is proportional to the event rate whenever a window holds
many more events than one batch (checked below), so the ratio between a service
rate and the p99 daily-peak anchor rate is the factor by which every governance
rate could grow before that service rate is reached.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runs" / "publication" / "htgl_data"
RESULTS = ROOT / "paper_results"
POPULATION = 450_000_000
BATCH = 1000
WINDOW_SECONDS = 60
CAPACITIES = (10, 25, 100, 3500)


def main() -> None:
    batching = pd.read_csv(DATA / "paper_batching_reconciliation.csv")
    temporal = pd.read_csv(DATA / "temporal_scenario_summary.csv")
    samples = pd.read_csv(DATA / "uncertainty_samples.csv")
    storage = pd.read_csv(DATA / "storage_policy_comparison.csv")
    daily = pd.read_csv(DATA / "daily_model_comparison.csv")

    batched = batching.query(
        "population == @POPULATION and model == 'causal_workflow' and batch_size == @BATCH"
    ).set_index("scenario")
    peaks = temporal.query("population == @POPULATION and model == 'causal_workflow'").set_index("scenario")

    rows = []
    for scenario, item in batched.iterrows():
        mean_events_per_window = peaks.loc[scenario, "mean_daily_tps"] * WINDOW_SECONDS
        row = {
            "scenario": scenario,
            "p99_daily_peak_anchor_tps": float(item.p99_of_daily_max_anchor_tps),
            "mean_events_per_window": float(mean_events_per_window),
            "events_per_window_over_batch": float(mean_events_per_window / BATCH),
            "p99_daily_peak_event_tps": float(peaks.loc[scenario, "p99_of_daily_peak_tps"]),
        }
        for capacity in CAPACITIES:
            row[f"rate_multiplier_to_{capacity}_anchor_tps"] = capacity / row["p99_daily_peak_anchor_tps"]
        row["rate_multiplier_until_unbatched_peak_reaches_3500_tps"] = 3500 / row["p99_daily_peak_event_tps"]
        rows.append(row)
    headroom = pd.DataFrame(rows)

    # Whole uncertainty sweep: mean anchor rate per sample times the largest observed
    # peak-to-average ratio gives a conservative peak for every sampled rate vector.
    peak_to_average = float(peaks.mean_peak_to_average_ratio.max())
    sweep = samples.query("population == @POPULATION").copy()
    sweep["conservative_peak_anchor_tps"] = sweep.reference_anchor_tps * peak_to_average
    sweep["conservative_peak_event_tps"] = sweep.logical_event_tps * peak_to_average
    sweep_summary = {
        "samples": int(len(sweep)),
        "peak_to_average_ratio_used": peak_to_average,
        "max_conservative_peak_anchor_tps": float(sweep.conservative_peak_anchor_tps.max()),
        "p99_conservative_peak_anchor_tps": float(sweep.conservative_peak_anchor_tps.quantile(0.99)),
        "headroom_of_max_sample_to_3500_anchor_tps": float(3500 / sweep.conservative_peak_anchor_tps.max()),
        "share_of_samples_whose_unbatched_peak_exceeds_3500_tps": float(
            (sweep.conservative_peak_event_tps > 3500).mean()
        ),
        "min_conservative_peak_event_tps": float(sweep.conservative_peak_event_tps.min()),
    }

    # Retained bytes per logical event, so a reader can apply their own rates:
    # TB/year = events/day x bytes/event x 365 x copies / 1e12.
    events_per_day = float(
        daily.query("population == @POPULATION and scenario == 'baseline' and model == 'causal_workflow'")
        .analytical_events_day.iloc[0]
    )
    per_event = []
    chosen = storage.query(
        "population == @POPULATION and scenario == 'baseline' and size_profile == 'canonical_protocol_v2' "
        "and replication_factor == 1"
    )
    for policy, group in chosen.groupby("witness_policy"):
        row = group.sort_values("days").iloc[-1]
        per_event.append({
            "witness_policy": policy,
            "days": int(row.days),
            "bytes_per_logical_event": float(row.total_gb * 1e9 / (events_per_day * row.days)),
        })
    per_event = pd.DataFrame(per_event)

    # Separation cost is bounded by 1/w for any rates; the probability approaches the
    # bound when requests per window are few. Report it at the top of the swept range.
    top_erasure_rate = float(samples.erasure_requests_per_consumer_year.max())
    lam = POPULATION * top_erasure_rate / 365 / (86_400 / WINDOW_SECONDS)
    separation = {
        "bound_extra_anchors_per_second": 1 / WINDOW_SECONDS,
        "top_swept_erasure_rate_per_consumer_year": top_erasure_rate,
        "requests_per_window_at_top_rate": lam,
        "small_request_approximation_at_top_rate": float(1 - np.exp(-lam) - lam / BATCH),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    headroom.to_csv(RESULTS / "rate_headroom.csv", index=False)
    per_event.to_csv(RESULTS / "retained_bytes_per_event.csv", index=False)
    summary = {"sweep": sweep_summary, "separation": separation, "events_per_day_baseline": events_per_day}
    (RESULTS / "rate_headroom.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(headroom.to_string(index=False))
    print(per_event.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
