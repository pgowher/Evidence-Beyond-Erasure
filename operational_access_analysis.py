"""Analyze date-level milestones in SCE's public third-party data request catalog."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


RESULTS = Path(__file__).resolve().parent / "paper_results"
SNAPSHOT = RESULTS / "sce_access_case_dates.csv"
SOURCE = "https://www.sce.com/sites/default/files/custom-files/PDF_Files/SCE-Third-Party-Data-Request-Log.xlsx"
START = pd.Timestamp("2015-01-01")
END = pd.Timestamp("2026-01-01")
FIELDS = {
    "Date Submitted": "submitted",
    "Complete Request Received": "complete",
    "Date Closed": "closed",
    "Status": "status",
}
DATES = ["submitted", "complete", "closed"]


def extract_workbook(path):
    cells = pd.read_excel(path, sheet_name="SCE Data Request Log", header=None)
    headers = cells.index[cells.apply(lambda row: {"Request ID", *FIELDS} <= set(row), axis=1)]
    if len(headers) != 1:
        raise ValueError("Expected one catalog header")
    header = headers[0]
    updated = re.findall(r"Last Updated:\s*(\d{1,2}/\d{1,2}/\d{4})", cells.iloc[:header].to_string())
    if len(updated) != 1:
        raise ValueError("Expected one dated publisher snapshot")
    dates = cells.iloc[header + 1:].set_axis(cells.iloc[header], axis=1)
    is_request = dates["Request ID"].astype("string").str.fullmatch(r"SCE\d+", na=False)
    cases = dates.loc[is_request, list(FIELDS)].rename(columns=FIELDS)
    if not dates.loc[is_request, "Request ID"].is_unique:
        raise ValueError("Duplicate publisher request ID")
    manifest = {
        "publisher": "Southern California Edison",
        "source": SOURCE,
        "publisher_snapshot_date": str(pd.to_datetime(updated[0]).date()),
        "workbook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "publisher_rows": int(len(cases)),
        "cohort_start_inclusive": str(START.date()),
        "cohort_end_exclusive": str(END.date()),
        "scope": "third-party data access requests, date precision; no HTGL certificates or erasure records",
    }
    return cases, manifest


def analyze(cases):
    for column in DATES:
        cases[column] = pd.to_datetime(cases[column], errors="raise")
    if cases.submitted.isna().any():
        raise ValueError("A request has no submission date")
    cases["status"] = cases.status.str.strip()
    if not set(cases.status) <= {"Completed", "Cancelled", "Denied", "In process"}:
        raise ValueError("Unknown catalog status")
    cohort = cases.loc[cases.submitted.ge(START) & cases.submitted.lt(END)].copy()
    if cohort.empty:
        raise ValueError("No records in the defined calendar cohort")
    completed = cohort.loc[cohort.status.eq("Completed")]
    first_stage = (completed.complete - completed.submitted).dt.days
    second_stage = (completed.closed - completed.complete).dt.days
    valid = first_stage.ge(0) & second_stage.ge(0)
    daily = cohort.groupby("submitted").size().reindex(pd.date_range(START, END, inclusive="left"), fill_value=0)
    yearly = daily.groupby(daily.index.year).sum().rename_axis("year").reset_index(name="submitted")
    summary = {
        "submitted": len(cohort),
        "days_in_exposure": len(daily),
        "days_with_submissions": int((daily > 0).sum()),
        "max_daily_submissions": int(daily.max()),
        "status_counts": {k: int(v) for k, v in cohort.status.value_counts().items()},
        "completed_with_ordered_dates": int(valid.sum()),
        "completed_with_incomplete_or_out_of_order_dates": int((~valid).sum()),
        "submission_to_complete_median_days": float(first_stage[valid].median()),
        "complete_to_close_median_days": float(second_stage[valid].median()),
        "complete_to_close_p95_days": float(second_stage[valid].quantile(0.95)),
    }
    return cohort, yearly, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Use the archived normalized cohort by default.")
    args = parser.parse_args()
    if args.workbook:
        cases, manifest = extract_workbook(args.workbook)
    else:
        cases, manifest = pd.read_csv(SNAPSHOT), None
    cohort, yearly, summary = analyze(cases)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if manifest:
        cohort.sort_values(DATES + ["status"]).to_csv(SNAPSHOT, index=False, date_format="%Y-%m-%d")
        manifest["normalized_snapshot_sha256"] = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
        (RESULTS / "sce_access_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    yearly.to_csv(RESULTS / "sce_access_yearly.csv", index=False)
    (RESULTS / "sce_access_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
