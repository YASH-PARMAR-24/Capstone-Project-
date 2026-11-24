"""Build new-month model inputs from validated TRAI PDF extraction rows."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trai_pdf_extractor import TRAIExtractionError


def compare_with_workbook(history: pd.DataFrame, extracted: pd.DataFrame, report_month: pd.Timestamp) -> dict:
    """Compare overlapping extracted fields with the project workbook."""
    month = pd.Timestamp(report_month).to_period("M").to_timestamp()
    base = history.copy()
    base["report_month"] = pd.to_datetime(base["report_month"]).dt.to_period("M").dt.to_timestamp()
    old = base[base["report_month"].eq(month)].copy()
    if old.empty:
        return {"month_in_workbook": False, "matched_fields": 0, "total_checks": 0, "field_results": {}}

    checks = {
        "airtel_prev": "airtel_prev",
        "airtel_curr": "airtel_curr",
        "vi_prev": "vi_prev",
        "vi_curr": "vi_curr",
        "jio_prev": "jio_prev",
        "jio_curr": "jio_curr",
        "total_prev": "total_prev",
        "total_curr": "total_curr",
        "vi_vlr_pct": "vi_vlr_pct",
        "mnp_ports_month": "mnp_ports_month",
    }
    joined = old.merge(extracted, on="circle", suffixes=("_workbook", "_pdf"), validate="one_to_one")
    results: dict[str, dict] = {}
    for key, _ in checks.items():
        left = pd.to_numeric(joined[f"{key}_workbook"], errors="coerce")
        right = pd.to_numeric(joined[f"{key}_pdf"], errors="coerce")
        if key == "mnp_ports_month":
            # PDF MNP values are published to 0.01 million, so allow a small
            # tolerance for two-decimal-million rounding.
            matched = np.isclose(left, right, rtol=0, atol=5_000, equal_nan=False)
        elif key == "vi_vlr_pct":
            matched = np.isclose(left, right, rtol=0, atol=0.011, equal_nan=False)
        else:
            matched = np.isclose(left, right, rtol=0, atol=0, equal_nan=False)
        results[key] = {"matched": int(np.asarray(matched).sum()), "rows": len(joined)}
    return {
        "month_in_workbook": True,
        "matched_fields": sum(v["matched"] for v in results.values()),
        "total_checks": sum(v["rows"] for v in results.values()),
        "field_results": results,
    }


def validate_previous_month_link(history: pd.DataFrame, extracted: pd.DataFrame, previous_month: pd.Timestamp) -> dict:
    """Check that the PDF's prior-month bases agree with the current workbook month."""
    month = pd.Timestamp(previous_month).to_period("M").to_timestamp()
    hist = history.copy()
    hist["report_month"] = pd.to_datetime(hist["report_month"]).dt.to_period("M").dt.to_timestamp()
    prior = hist.loc[hist["report_month"].eq(month)].copy()
    if len(prior) != 22 or prior["circle"].nunique() != 22:
        raise TRAIExtractionError(f"Workbook has no complete 22-circle history for {month:%b %Y}.")
    joined = prior.merge(extracted, on="circle", suffixes=("_history", "_pdf"), validate="one_to_one")
    checks = {
        "VI subscriber base": ("vi_curr", "vi_prev", 0),
        "Jio subscriber base": ("jio_curr", "jio_prev", 0),
        "Airtel subscriber base": ("airtel_curr", "airtel_prev", 0),
        "Total subscriber base": ("total_curr", "total_prev", 0),
        "MNP requests": ("mnp_ports_month", "mnp_prev_million", 5000),
    }
    result = {}
    for label, (left_col, right_col, tolerance) in checks.items():
        left = pd.to_numeric(joined[f"{left_col}_history"], errors="coerce").to_numpy(dtype=float)
        right_key = right_col if right_col not in {"vi_prev", "jio_prev", "airtel_prev", "total_prev"} else f"{right_col}_pdf"
        right = pd.to_numeric(joined[right_key], errors="coerce").to_numpy(dtype=float)
        if right_col == "mnp_prev_million":
            right = right * 1_000_000
        match = np.isclose(left, right, rtol=0, atol=tolerance, equal_nan=False)
        result[label] = {"matched": int(match.sum()), "rows": len(joined), "tolerance": tolerance}
    total = sum(v["rows"] for v in result.values())
    matched = sum(v["matched"] for v in result.values())
    if matched != total:
        failed = [k for k, v in result.items() if v["matched"] != v["rows"]]
        raise TRAIExtractionError(
            f"The PDF's previous-month figures do not fully match the workbook for {month:%b %Y}. "
            f"Failed checks: {', '.join(failed)}. No data was appended."
        )
    return {"matched_fields": matched, "total_checks": total, "field_results": result}


def _rolling_values(history: pd.DataFrame, circle: str, source: str, latest_value: float, window: int) -> list[float]:
    hist = history.loc[history["circle"].eq(circle)].sort_values("report_month")
    previous = pd.to_numeric(hist[source], errors="coerce").dropna().astype(float).tolist()
    return (previous + [float(latest_value)])[-window:]


def build_model_input_rows(history: pd.DataFrame, extracted: pd.DataFrame, report_month: pd.Timestamp, features: list[str]) -> pd.DataFrame:
    """Create the 22 current-month rows required to predict the following month.

    Only accepts the immediately following month after the workbook's latest
    month. All lag and rolling fields are reconstructed from prior workbook
    rows plus the newly extracted month.
    """
    month = pd.Timestamp(report_month).to_period("M").to_timestamp()
    hist = history.copy()
    hist["report_month"] = pd.to_datetime(hist["report_month"]).dt.to_period("M").dt.to_timestamp()
    latest = hist["report_month"].max()
    if month != latest + pd.offsets.MonthBegin(1):
        raise TRAIExtractionError(
            f"This PDF reports {month:%b %Y}, but the workbook ends in {latest:%b %Y}. "
            "For an M+1 forecast, upload the immediately following month so no month is skipped."
        )
    if extracted["circle"].nunique() != 22 or len(extracted) != 22:
        raise TRAIExtractionError("The extracted report must contain exactly one row for each of the 22 circles.")
    expected_circles = set(hist.loc[hist["report_month"].eq(latest), "circle"].unique())
    if set(extracted["circle"].unique()) != expected_circles:
        raise TRAIExtractionError("The PDF circles do not match the 22 circles in the project workbook.")

    source = extracted.set_index("circle").copy()
    total_india = float(source["total_curr"].sum())
    output: list[dict] = []

    operator_specs = {
        "vi": ("vi_prev", "vi_curr"),
        "jio": ("jio_prev", "jio_curr"),
        "airtel": ("airtel_prev", "airtel_curr"),
    }

    for circle in sorted(expected_circles):
        src = source.loc[circle]
        row: dict = {
            "circle": circle,
            "year": int(month.year),
            "quarter": int(month.quarter),
            "month_num": int(month.month),
            "post_tariff_hike_jul2024": int(month >= pd.Timestamp("2024-07-01")),
            "total_prev": float(src["total_prev"]),
            "total_curr": float(src["total_curr"]),
            "total_net_add": float(src["total_curr"] - src["total_prev"]),
            "total_net_add_pct": float((src["total_curr"] - src["total_prev"]) / src["total_prev"] * 100),
            "circle_size_share_of_india_pct": float(src["total_curr"] / total_india * 100),
            "vi_prev": float(src["vi_prev"]),
            "vi_curr": float(src["vi_curr"]),
            "vi_vlr_pct": float(src["vi_vlr_pct"]),
            "vi_net_add": float(src["vi_curr"] - src["vi_prev"]),
            "vi_net_add_pct": float((src["vi_curr"] - src["vi_prev"]) / src["vi_prev"] * 100),
            "mnp_ports_month": float(src["mnp_ports_month"]),
            "mnp_ports_per_1000_subs": float(src["mnp_ports_month"] / src["total_prev"] * 1000),
            "mnp_kind": "monthly",
        }

        for op, (prev_col, curr_col) in operator_specs.items():
            prev = float(src[prev_col])
            curr = float(src[curr_col])
            net = curr - prev
            pct = net / prev * 100 if prev else np.nan
            row[f"{op}_prev"] = prev
            row[f"{op}_curr"] = curr
            row[f"{op}_net_add"] = net
            row[f"{op}_net_add_pct"] = pct
            row[f"{op}_share_prev_pct"] = prev / float(src["total_prev"]) * 100
            row[f"{op}_share_curr_pct"] = curr / float(src["total_curr"]) * 100
            row[f"{op}_share_change_pp"] = row[f"{op}_share_curr_pct"] - row[f"{op}_share_prev_pct"]

        row["vi_share_change_pp"] = row["vi_share_curr_pct"] - row["vi_share_prev_pct"]
        row["vi_minus_jio_net_add_pct"] = row["vi_net_add_pct"] - row["jio_net_add_pct"]
        row["vi_minus_airtel_net_add_pct"] = row["vi_net_add_pct"] - row["airtel_net_add_pct"]
        row["vi_minus_jio_share_pp"] = row["vi_share_curr_pct"] - row["jio_share_curr_pct"]
        row["vi_minus_airtel_share_pp"] = row["vi_share_curr_pct"] - row["airtel_share_curr_pct"]
        row["vi_vlr_pct_lag1"] = float(hist.loc[hist["circle"].eq(circle)].sort_values("report_month").iloc[-1]["vi_vlr_pct"])
        row["vi_vlr_change_pp"] = row["vi_vlr_pct"] - row["vi_vlr_pct_lag1"]

        for op in ("vi", "jio", "airtel"):
            pct_col = f"{op}_net_add_pct"
            share_col = f"{op}_share_change_pp"
            current_pct = float(row[pct_col])
            pct_hist = _rolling_values(hist, circle, pct_col, current_pct, 6)
            share_hist = _rolling_values(hist, circle, share_col, float(row[share_col]), 3)
            # The lags are from the preceding observations, not including current month.
            full_pct = pd.to_numeric(
                hist.loc[hist["circle"].eq(circle)].sort_values("report_month")[pct_col],
                errors="coerce"
            ).dropna().astype(float).tolist() + [current_pct]
            row[f"{op}_net_add_pct_lag1"] = full_pct[-2]
            row[f"{op}_net_add_pct_lag2"] = full_pct[-3]
            row[f"{op}_net_add_pct_lag3"] = full_pct[-4]
            row[f"{op}_net_add_pct_roll3"] = float(np.mean(pct_hist[-3:]))
            row[f"{op}_net_add_pct_roll6"] = float(np.mean(pct_hist[-6:]))
            row[f"{op}_share_change_pp_roll3"] = float(np.sum(share_hist[-3:]))

        prior_rows = hist.loc[hist["circle"].eq(circle)].sort_values("report_month")
        prev_streak = int(pd.to_numeric(prior_rows["vi_loss_streak"], errors="coerce").dropna().iloc[-1])
        row["vi_loss_streak"] = prev_streak + 1 if row["vi_net_add_pct"] < 0 else 0
        last6 = pd.to_numeric(prior_rows["vi_net_add_pct"], errors="coerce").dropna().tail(5).tolist() + [row["vi_net_add_pct"]]
        row["vi_loss_months_last6"] = int(sum(float(v) < 0 for v in last6))
        row["report_month"] = month
        output.append(row)

    rows = pd.DataFrame(output)
    missing = [c for c in features if c not in rows.columns]
    if missing:
        raise TRAIExtractionError(f"Unable to construct all model inputs from this TRAI PDF: {missing}")
    rows = rows[features + ["report_month"]].copy()
    if rows[features].isna().any().any():
        counts = rows[features].isna().sum()
        raise TRAIExtractionError(f"New model inputs contain missing feature values: {counts[counts > 0].to_dict()}")
    return rows


def predict_from_trai_import(history: pd.DataFrame, extracted: pd.DataFrame, report_month: pd.Timestamp, bundle: dict) -> pd.DataFrame:
    rows = build_model_input_rows(history, extracted, report_month, bundle["features"])
    classifier = bundle["classification_model"]
    regressor = bundle["regression_model"]
    x = rows[bundle["features"]]
    output = rows[["circle", "report_month"]].copy()
    output["predicted_significant_decline"] = classifier.predict(x).astype(int)
    output["classifier_risk_score"] = classifier.predict_proba(x)[:, 1] if hasattr(classifier, "predict_proba") else np.nan
    output["predicted_net_add_pct"] = regressor.predict(x).astype(float)
    output = output.merge(extracted[["circle", "vi_curr", "vi_share_curr_pct", "vi_vlr_pct"]], on="circle", how="left", validate="one_to_one")
    output["estimated_net_subscriber_change"] = output["vi_curr"] * output["predicted_net_add_pct"] / 100
    output["estimated_net_subscriber_loss"] = (-output["estimated_net_subscriber_change"]).clip(lower=0)
    both = output["predicted_significant_decline"].eq(1) & output["predicted_net_add_pct"].lt(-1.0)
    class_only = output["predicted_significant_decline"].eq(1) & ~output["predicted_net_add_pct"].lt(-1.0)
    reg_only = output["predicted_significant_decline"].eq(0) & output["predicted_net_add_pct"].lt(-1.0)
    output["priority_tier"] = np.select(
        [both, class_only, reg_only],
        ["Priority 1 - Both models flag", "Priority 2 - Classifier only", "Priority 2 - Regression only"],
        default="Priority 3 - Monitor",
    )
    return output.sort_values(["estimated_net_subscriber_loss", "predicted_net_add_pct"], ascending=[False, True]).reset_index(drop=True)


def _align_staging_month(working: pd.DataFrame, built: pd.DataFrame, report_month: pd.Timestamp) -> pd.DataFrame:
    """Create a history-shaped staging frame so the next month can use its lags."""
    staged = pd.DataFrame(index=range(len(built)), columns=working.columns)
    for col in working.columns:
        if col in built.columns:
            staged[col] = built[col].to_numpy()
    staged["report_month"] = pd.Timestamp(report_month).to_period("M").to_timestamp()
    if "mnp_kind" in staged.columns:
        staged["mnp_kind"] = "monthly"
    if "vi_loss_this_month" in staged.columns:
        staged["vi_loss_this_month"] = (pd.to_numeric(staged["vi_net_add_pct"], errors="coerce") < 0).astype(int)
    if "vi_significant_loss_this_month" in staged.columns:
        staged["vi_significant_loss_this_month"] = (pd.to_numeric(staged["vi_net_add_pct"], errors="coerce") < -1.0).astype(int)
    if "best_growing_operator" in staged.columns:
        rates = staged[["vi_net_add_pct", "jio_net_add_pct", "airtel_net_add_pct"]].rename(
            columns={"vi_net_add_pct": "VI", "jio_net_add_pct": "Jio", "airtel_net_add_pct": "Airtel"}
        )
        staged["best_growing_operator"] = rates.idxmax(axis=1)
    if "vi_share_rank_among_big3" in staged.columns:
        shares = staged[["vi_share_curr_pct", "jio_share_curr_pct", "airtel_share_curr_pct"]]
        staged["vi_share_rank_among_big3"] = shares.rank(axis=1, ascending=False, method="min")["vi_share_curr_pct"].astype(int)
    return staged


def stage_trai_report_sequence(history: pd.DataFrame, parsed_reports: list[dict], features: list[str]) -> dict:
    """Stage one or more sequential TRAI reports without writing the workbook.

    Reports already in history are accepted only when their extracted fields
    reconcile. New reports must be consecutive, and each report's previous-month
    subscriber/MNP values must match the history accumulated so far.
    """
    if not parsed_reports:
        raise TRAIExtractionError("Upload at least one TRAI PDF.")
    working = history.copy()
    working["report_month"] = pd.to_datetime(working["report_month"]).dt.to_period("M").dt.to_timestamp()
    parsed = sorted(parsed_reports, key=lambda r: pd.Timestamp(r["report_month"]))
    seen_months = [pd.Timestamp(r["report_month"]).to_period("M").to_timestamp() for r in parsed]
    if len(set(seen_months)) != len(seen_months):
        raise TRAIExtractionError("More than one uploaded PDF reports the same month. Keep only one report per month.")

    staged_frames: list[pd.DataFrame] = []
    statuses: list[dict] = []
    for report in parsed:
        month = pd.Timestamp(report["report_month"]).to_period("M").to_timestamp()
        previous = pd.Timestamp(report["previous_month"]).to_period("M").to_timestamp()
        extracted = report["data"].copy()
        latest = working["report_month"].max()

        if month <= latest:
            comparison = compare_with_workbook(working, extracted, month)
            if not comparison["month_in_workbook"]:
                raise TRAIExtractionError(
                    f"{month:%b %Y} is older than the current workbook end but is not present in the workbook. "
                    "The missing month must be restored before later reports can be appended."
                )
            if comparison["matched_fields"] != comparison["total_checks"]:
                raise TRAIExtractionError(
                    f"{month:%b %Y} does not fully match the workbook ({comparison['matched_fields']}/{comparison['total_checks']} checks)."
                )
            statuses.append({"month": month, "status": "Already present - cross-check passed", "checks": comparison})
            continue

        expected = latest + pd.offsets.MonthBegin(1)
        if month != expected or previous != latest:
            raise TRAIExtractionError(
                f"Upload sequence gap: workbook/staged history ends at {latest:%b %Y}; "
                f"next report must be {expected:%b %Y} with previous-month heading {latest:%b %Y}. "
                f"This PDF reports {month:%b %Y} and references {previous:%b %Y}."
            )

        continuity = validate_previous_month_link(working, extracted, previous)
        built = build_model_input_rows(working, extracted, month, features)
        staged_frames.append(built)
        staged_month = _align_staging_month(working, built, month)
        working = pd.concat([working, staged_month], ignore_index=True, sort=False)
        statuses.append({"month": month, "status": "Ready to append", "checks": continuity})

    combined = pd.concat(staged_frames, ignore_index=True) if staged_frames else pd.DataFrame(columns=list(features) + ["report_month"])
    return {"new_rows": combined, "staged_history": working, "statuses": statuses}
