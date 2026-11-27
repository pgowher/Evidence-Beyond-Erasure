"""Render the demand, analytical overhead, and certification-gate figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from paired_stream_analysis import wrapped_poisson


CODE = Path(__file__).resolve().parent
ARCHIVE = CODE / "runs" / "publication" / "htgl_data"
RESULTS = CODE / "paper_results"
FIGURES = CODE / "paper_figures"
SCENARIOS = {
    "baseline": "Base",
    "high_access": "Access",
    "high_der": "DER",
    "combined_stress": "Stress",
}
BLUE, GOLD = "#22557B", "#AA631F"


def save(fig, stem, title):
    FIGURES.mkdir(exist_ok=True)
    # Crop to the drawn content so no empty band sits between the figure and its caption.
    fig.savefig(FIGURES / f"{stem}.pdf", metadata={"Title": title, "CreationDate": None},
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def demand_and_overhead():
    temporal = pd.read_csv(ARCHIVE / "temporal_replication_summary.csv")
    temporal = temporal.loc[temporal.population.eq(450_000_000) & temporal.model.eq("causal_workflow")].copy()
    for scenario in SCENARIOS:
        np.testing.assert_array_equal(
            np.sort(temporal.loc[temporal.scenario.eq(scenario), "replication"]), np.arange(1, 1001)
        )
    temporal["Daily peak"] = temporal.minute_tps_max / 1000
    temporal["Scenario"] = temporal.scenario.map(SCENARIOS)
    fig, (peak, regime) = plt.subplots(
        1, 2, figsize=(3.5, 1.6), gridspec_kw={"width_ratios": [0.88, 1.12]}
    )
    fig.subplots_adjust(left=0.13, right=0.92, bottom=0.30, top=0.88, wspace=0.55)
    sns.boxenplot(
        data=temporal, x="Scenario", y="Daily peak", order=list(SCENARIOS.values()),
        color=BLUE, k_depth=5, linewidth=0.6, flier_kws={"s": 1}, ax=peak,
    )
    p99 = temporal.groupby("Scenario")["Daily peak"].quantile(0.99)
    peak.scatter(
        np.arange(len(SCENARIOS)), p99.reindex(SCENARIOS.values()), marker="D", s=13,
        facecolors="white", edgecolors="black", linewidths=0.55, zorder=6,
    )
    peak.set(title="(a) Daily demand peaks", xlabel="", ylabel="Peak (1,000 events/s)")
    peak.grid(axis="y", alpha=0.22)
    peak.tick_params(axis="x", labelsize=6.8, labelrotation=30, pad=1)

    capacity = 1000
    origin_means = np.geomspace(30, 1_500_000, 161)
    request_means = np.geomspace(0.3, 4000, 125)
    q_origin = wrapped_poisson(origin_means, capacity)
    q_request = wrapped_poisson(request_means, capacity)
    origin_prefix = np.cumsum(q_origin[:, 1:], axis=1)
    probabilities = q_request[:, 1:] @ origin_prefix[:, ::-1].T
    sns.heatmap(
        np.clip(probabilities, 0, 1), ax=regime, cmap=sns.color_palette("mako", as_cmap=True),
        vmin=0, vmax=1, xticklabels=False, yticklabels=False, rasterized=True,
        cbar_kws={"ticks": [0, 0.5, 1], "format": PercentFormatter(1), "pad": 0.03, "fraction": 0.09},
    )
    regime.invert_yaxis()

    def position(values, grid):
        return np.interp(np.log(values), np.log(grid), np.arange(len(grid))) + 0.5

    regime.set_xticks(position([100, 1000, 10_000, 100_000, 1_000_000], origin_means))
    regime.set_xticklabels(["100", "1k", "10k", "100k", "1M"], rotation=0)
    regime.set_yticks(position([1, 10, 100, 1000], request_means))
    regime.set_yticklabels(["1", "10", "100", "1k"], rotation=0)
    regime.set(title="(b) Extra-anchor probability", xlabel="Mean origin records/window",
               ylabel="Mean requests/window")
    points = pd.read_csv(RESULTS / "poisson_overhead_calibration.csv")
    points = points.loc[points.batch_capacity.eq(capacity)].set_index("scenario")
    for scenario, marker in (("baseline", "o"), ("combined_stress", "^")):
        item = points.loc[scenario]
        x = position(item.mean_origin_records_per_window, origin_means)
        y = position(item.mean_request_records_per_window, request_means)
        regime.scatter(x, y, marker=marker, s=23, facecolor="white", edgecolor="black", linewidth=0.65)
    save(fig, "htgl_temporal_sensitivity", "Daily demand peaks and conditional anchor overhead")


def certification_gates():
    cases = pd.read_csv(RESULTS / "certification_wait_cases.csv")
    if len(cases) != 1152 or cases.duplicated(["window_ms", "replication", "case"]).any():
        raise ValueError("The figure requires one measurement per planned case")
    fig, (origin, later) = plt.subplots(
        1, 2, figsize=(3.5, 1.6), gridspec_kw={"width_ratios": [0.8, 1.2]}
    )
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.30, top=0.88, wspace=0.5)
    waits = cases.assign(blocked=cases.origin_gate_ms > 0)
    groups = waits.pivot_table(index="intent_delay_ms", columns="window_ms", values="blocked")
    sns.heatmap(
        groups, cmap=sns.light_palette(BLUE, as_cmap=True), vmin=0, vmax=1, annot=True,
        fmt=".0%", linewidths=0.7, cbar=False, annot_kws={"fontsize": 8}, ax=origin,
    )
    origin.set(title="(a) Origin gate encountered", xlabel="Window (ms)", ylabel="Intent delay (ms)")
    origin.tick_params(axis="y", labelrotation=0)
    columns = {"request_gate_ms": "Request\ngate", "intent_to_declaration_ms": "Intent to\ndeclaration"}
    panel = cases.rename(columns=columns).melt(
        id_vars="window_ms", value_vars=list(columns.values()), var_name="Stage", value_name="Wait"
    )
    panel["Window"] = panel.window_ms.map({25: "25 ms", 100: "100 ms"})
    sns.violinplot(
        data=panel, x="Stage", y="Wait", hue="Window", palette=[BLUE, GOLD], split=True,
        cut=0, linewidth=0.65, inner="quart", density_norm="width", ax=later,
    )
    later.set(title="(b) Case-level wait distributions", xlabel="", ylabel="Time (ms)")
    later.grid(axis="y", alpha=0.22)
    later.legend(loc="upper left", fontsize=6.7, handlelength=1, borderaxespad=0.15)
    save(fig, "htgl_certification_waits", "Measured waits at the two certification gates")


def main():
    sns.set_theme(style="white", font="Liberation Serif", context="paper", rc={
        "font.size": 8.1, "axes.labelsize": 8.1, "axes.titlesize": 8.5, "axes.linewidth": 0.65,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "pdf.fonttype": 42,
    })
    demand_and_overhead()
    certification_gates()


if __name__ == "__main__":
    main()
