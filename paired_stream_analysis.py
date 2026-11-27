"""Reproduce the paired fixed-window comparison from the simulation generator.

Run from the repository root with python paired_stream_analysis.py after simUp.py has written runs/publication.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import simUp as sim


POPULATION = 450_000_000
CAPACITY = sim.WORKFLOW_ASSUMPTIONS.reference_batch_size
WINDOW_SECONDS = sim.SECONDS_PER_MINUTE
RETENTION_DAYS = 365
COPIES = 3
CODE = Path(__file__).resolve().parent
DATA = CODE / "runs" / "publication" / "htgl_data"
RESULTS = CODE / "paper_results"
CALIBRATION_CAPACITIES = (100, 500, 1000, 5000, 10000)


def wrapped_poisson(means, capacity):
    """Return P[Poisson(mean) mod capacity = a] for each a in 0..capacity-1."""
    means = np.asarray(means, dtype=float)
    if capacity < 1 or not np.isfinite(means).all() or (means < 0).any():
        raise ValueError("Positive integer capacity and finite nonnegative means required")
    theta = 2 * np.pi * np.arange(capacity // 2 + 1) / capacity
    # Using sin(theta/2) avoids cancellation in cos(theta) - 1.
    exponent = -2 * np.sin(theta / 2) ** 2 - 1j * np.sin(theta)
    coefficients = np.exp(means[..., None] * exponent)
    if capacity % 2 == 0:
        coefficients[..., -1] = np.exp(-2 * means)
    mass = np.fft.irfft(coefficients, n=capacity, axis=-1)
    if np.any(mass < -1e-11):
        raise ArithmeticError("Fourier inversion lost probability mass")
    mass = np.maximum(mass, 0)
    return mass / mass.sum(axis=-1, keepdims=True)


def split_probabilities(origin_means, request_means, capacity):
    """Conditional probability of one extra anchor for each pair of means."""
    probabilities = np.empty(len(origin_means))
    # Bound temporary FFT and CDF arrays even for a 10,000-record capacity.
    chunk = max(1, 400_000 // capacity)
    for start in range(0, len(origin_means), chunk):
        block = slice(start, start + chunk)
        origin = wrapped_poisson(origin_means[block], capacity)
        request = wrapped_poisson(request_means[block], capacity)
        origin_cdf = np.cumsum(origin[:, 1:], axis=1)
        probabilities[block] = np.sum(request[:, 1:] * origin_cdf[:, ::-1], axis=1)
    return np.clip(probabilities, 0.0, 1.0)


def calibrate_overhead(scenario, rates, intensity_days, realized_days, origin_columns):
    """Compare prediction and observation while conditioning on daily intensity paths."""
    intensity = np.stack(intensity_days)
    unique, inverse = np.unique(intensity.ravel(), return_inverse=True)
    origin_rate = sum(rates[name] for name in origin_columns) / sim.MINUTES_PER_DAY
    request_rate = rates["Re_Erasure"] / sim.MINUTES_PER_DAY
    rows = []
    for capacity, daily_observed in zip(CALIBRATION_CAPACITIES, np.asarray(realized_days).T):
        conditional = split_probabilities(origin_rate * unique, request_rate * unique, capacity)
        window_probability = conditional[inverse].reshape(intensity.shape)
        predicted = window_probability.sum(axis=1)
        conditional_variance = (window_probability * (1 - window_probability)).sum(axis=1)
        between_day_variance = predicted.var(ddof=1)
        error = daily_observed.sum() - predicted.sum()
        rows.append({
            "scenario": scenario,
            "batch_capacity": capacity,
            "replications": intensity.shape[0],
            "windows": intensity.size,
            "mean_origin_records_per_window": float(origin_rate * intensity.mean()),
            "mean_request_records_per_window": float(request_rate * intensity.mean()),
            "observed_extra_anchor_fraction": float(daily_observed.sum() / intensity.size),
            "conditional_extra_anchor_fraction": float(predicted.sum() / intensity.size),
            "conditional_z": float(error / np.sqrt(conditional_variance.sum())),
            "mean_conditional_daily_variance": float(conditional_variance.mean()),
            "between_day_variance": float(between_day_variance),
            "observed_daily_variance": float(daily_observed.var(ddof=1)),
        })
    return rows


def layout_costs(streams, independent, leaves):
    anchors = np.zeros_like(streams[0])
    independent_bytes = 0
    leaf_bytes = 0
    for counts in streams:
        full, partial = np.divmod(counts, CAPACITY)
        anchors += full + (partial > 0)
        independent_bytes += full.sum() * independent[CAPACITY] + independent[partial].sum()
        leaf_bytes += full.sum() * leaves[CAPACITY] + leaves[partial].sum()
    return anchors, independent_bytes, leaf_bytes


def main():
    archived = pd.read_csv(DATA / "paper_batching_reconciliation.csv")
    sizes = sim.record_size_profiles()["canonical_protocol_v2"]
    independent = sim.witness_cost_lookup(CAPACITY, "independent_encoded_paths")
    leaves = sim.witness_cost_lookup(CAPACITY, "leaves_on_demand")
    model = "causal_workflow"
    origin_columns = list(sim.COMPONENT_COLUMNS[:4])
    rows = []
    overhead_rows = []
    calibration = []
    for scenario in sim.SCENARIOS:
        if scenario.name not in ("baseline", "combined_stress"):
            continue
        rates = sim.analytical_component_rates(POPULATION, scenario)
        intensity_days = []
        realized_days = []
        for replication in range(1, sim.TEMPORAL_REPLICATIONS + 1):
            trace = sim.simulate_temporal_day(
                rates, scenario, sim.experiment_rng("temporal", POPULATION, scenario.name, model, replication),
                model=model,
            ).trace
            origins = trace[origin_columns].sum(axis=1).to_numpy()
            requests = trace["Re_Erasure"].to_numpy()
            intensity_days.append((trace.state_multiplier * trace.diurnal_multiplier).to_numpy())
            day_excess = []
            for capacity in CALIBRATION_CAPACITIES:
                separated = (origins + capacity - 1) // capacity + (requests + capacity - 1) // capacity
                pooled = (origins + requests + capacity - 1) // capacity
                day_excess.append(int((separated - pooled).sum()))
            realized_days.append(day_excess)
            record_bytes = (
                origins.sum() * sizes["generic"]
                + requests.sum() * sizes["request"]
                + trace["Rt_Tombstone"].sum() * sizes["tombstone"]
                + trace["Rv_AuditVerification"].sum() * sizes["receipt"]
            )
            anchors_by_layout = {}
            for layout, streams in (
                ("all_events_pooled", (trace["Events"].to_numpy(),)),
                ("origins_and_requests_pooled", (origins + requests,)),
                ("origins_and_requests_separate", (origins, requests)),
            ):
                anchors, independent_bytes, leaf_bytes = layout_costs(streams, independent, leaves)
                anchors_by_layout[layout] = anchors
                common_bytes = record_bytes + sizes["anchor"] * anchors.sum()
                rows.append(
                    {
                        "scenario": scenario.name,
                        "layout": layout,
                        "replication": replication,
                        "daily_mean_anchors_per_second": anchors.mean() / WINDOW_SECONDS,
                        "daily_peak_anchors_per_second": anchors.max() / WINDOW_SECONDS,
                        "independent_annual_tb_at_3_copies": (common_bytes + independent_bytes) * RETENTION_DAYS * COPIES / 1e12,
                        "leaf_only_annual_tb_at_3_copies": (common_bytes + leaf_bytes) * RETENTION_DAYS * COPIES / 1e12,
                    }
                )

            extra_anchors = (
                anchors_by_layout["origins_and_requests_separate"]
                - anchors_by_layout["origins_and_requests_pooled"]
            )
            origin_remainders = origins % CAPACITY
            request_remainders = requests % CAPACITY
            one_extra = (
                (origin_remainders > 0)
                & (request_remainders > 0)
                & (origin_remainders + request_remainders <= CAPACITY)
            )
            np.testing.assert_array_equal(extra_anchors, one_extra.astype(extra_anchors.dtype))
            overhead_rows.append(
                {
                    "scenario": scenario.name,
                    "replication": replication,
                    "batch_capacity": CAPACITY,
                    "window_seconds": WINDOW_SECONDS,
                    "windows": extra_anchors.size,
                    "extra_anchor_windows": int(extra_anchors.sum()),
                }
            )

        calibration.extend(
            calibrate_overhead(scenario.name, rates, intensity_days, realized_days, origin_columns)
        )

    measurements = pd.DataFrame(rows)
    summary = measurements.groupby(["scenario", "layout"], sort=False).agg(
        replications=("replication", "size"),
        mean_anchors_per_second=("daily_mean_anchors_per_second", "mean"),
        p99_of_daily_peak_anchors_per_second=("daily_peak_anchors_per_second", lambda x: x.quantile(0.99)),
        independent_annual_tb_at_3_copies=("independent_annual_tb_at_3_copies", "mean"),
        leaf_only_annual_tb_at_3_copies=("leaf_only_annual_tb_at_3_copies", "mean"),
    ).reset_index()
    for row in summary.itertuples(index=False):
        if row.layout == "all_events_pooled":
            reference = archived.loc[
                (archived.population == POPULATION) & (archived.scenario == row.scenario)
                & (archived.model == model) & (archived.batch_size == CAPACITY)
            ].iloc[0]
            np.testing.assert_allclose(
                (row.mean_anchors_per_second, row.p99_of_daily_peak_anchors_per_second),
                (reference.mean_anchor_tps, reference.p99_of_daily_max_anchor_tps),
                atol=1e-12, rtol=0,
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / "paired_stream_results.csv", index=False)
    pd.DataFrame(calibration).to_csv(RESULTS / "poisson_overhead_calibration.csv", index=False)
    overhead = pd.DataFrame(overhead_rows)
    overhead.to_csv(RESULTS / "paired_window_overhead.csv", index=False)
    print(summary.to_string(index=False))
    for scenario, group in overhead.groupby("scenario", sort=False):
        fraction = group.extra_anchor_windows.sum() / group.windows.sum()
        print(f"{scenario}: {fraction:.4%} of windows incurred one extra anchor")


if __name__ == "__main__":
    main()
