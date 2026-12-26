"""Deterministic Pandas analytics, QA validation, FX/header normalization, and brief verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, IO, Mapping, Sequence

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "site",
    "month",
    "work_orders_opened",
    "work_orders_closed",
    "sla_compliance_pct",
    "hvac_energy_cost_usd",
    "vendor_maintenance_cost_usd",
    "open_critical_incidents",
    "incident_root_cause_note",
]

NUMERIC_COLUMNS: list[str] = [
    "work_orders_opened",
    "work_orders_closed",
    "sla_compliance_pct",
    "hvac_energy_cost_usd",
    "vendor_maintenance_cost_usd",
    "open_critical_incidents",
]

COLUMN_ALIASES: dict[str, str] = {
    "site": "site",
    "site_name": "site",
    "location": "site",
    "campus": "site",
    "hub": "site",
    "month": "month",
    "reporting_month": "month",
    "period": "month",
    "billing_month": "month",
    "work_orders_opened": "work_orders_opened",
    "wos_opened": "work_orders_opened",
    "wo_opened": "work_orders_opened",
    "tickets_opened": "work_orders_opened",
    "work_orders_closed": "work_orders_closed",
    "wos_closed": "work_orders_closed",
    "wo_closed": "work_orders_closed",
    "tickets_closed": "work_orders_closed",
    "sla_compliance_pct": "sla_compliance_pct",
    "sla": "sla_compliance_pct",
    "sla_pct": "sla_compliance_pct",
    "sla_compliance": "sla_compliance_pct",
    "hvac_energy_cost_usd": "hvac_energy_cost_usd",
    "hvac_energy_cost": "hvac_energy_cost_usd",
    "hvac_cost": "hvac_energy_cost_usd",
    "energy_cost": "hvac_energy_cost_usd",
    "vendor_maintenance_cost_usd": "vendor_maintenance_cost_usd",
    "vendor_maintenance_cost": "vendor_maintenance_cost_usd",
    "vendor_cost": "vendor_maintenance_cost_usd",
    "maintenance_cost": "vendor_maintenance_cost_usd",
    "open_critical_incidents": "open_critical_incidents",
    "critical_incidents": "open_critical_incidents",
    "open_p1_incidents": "open_critical_incidents",
    "incident_root_cause_note": "incident_root_cause_note",
    "root_cause_note": "incident_root_cause_note",
    "root_cause": "incident_root_cause_note",
    "notes": "incident_root_cause_note",
    "currency": "currency",
    "currency_code": "currency",
    "local_currency": "currency",
}

DEFAULT_FX_TO_USD: dict[str, float] = {
    "USD": 1.0000,
    "INR": 0.0118,
    "SGD": 0.7450,
    "AUD": 0.6550,
    "JPY": 0.0065,
    "HKD": 0.1280,
}

SLA_BREACH_THRESHOLD: float = 90.0
COST_SPIKE_MOM_PCT_THRESHOLD: float = 15.0
CRITICAL_INCIDENT_THRESHOLD: int = 2

_MONTH_FALLBACK_ORDER: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


@dataclass
class DataQAResult:
    """Structured Data QA & normalization report surfaced in the UI."""

    passed: bool
    files_loaded: int
    total_rows: int
    sites: list[str] = field(default_factory=list)
    months: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    normalizations: list[str] = field(default_factory=list)


@dataclass
class VerificationResult:
    """Audit result verifying numeric figures in an executive brief against Pandas outputs."""

    passed: bool
    total_numbers_checked: int
    matched_count: int
    unverified_figures: list[str] = field(default_factory=list)
    reconciliation_rows: list[dict[str, Any]] = field(default_factory=list)


def _normalize_header_token(col_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col_name).strip().lower()).strip("_")


def _parse_month_value(raw_month: object) -> tuple[str, str]:
    """Parse flexible month strings (e.g., '2026-12', 'Dec 2026', 'Dec') into (sort_key, label)."""
    text = str(raw_month).strip()
    if not text:
        raise ValueError("Empty month value encountered.")

    if re.fullmatch(r"\d{4}-\d{2}", text):
        dt = pd.to_datetime(f"{text}-01", format="%Y-%m-%d", errors="raise")
        return dt.strftime("%Y-%m"), dt.strftime("%b %Y")

    dt = pd.to_datetime(text, errors="coerce")
    if pd.notna(dt):
        return dt.strftime("%Y-%m"), dt.strftime("%b %Y")

    lowered = text.lower()
    if lowered in _MONTH_FALLBACK_ORDER:
        month_num = _MONTH_FALLBACK_ORDER[lowered]
        dt_fallback = pd.Timestamp(year=2026, month=month_num, day=1)
        return dt_fallback.strftime("%Y-%m"), dt_fallback.strftime("%b %Y")

    raise ValueError(f"Unrecognized month format: '{text}'")


def load_and_validate_csvs(
    sources: Sequence[Path | str | IO[bytes] | IO[str]],
    fx_rates: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, DataQAResult]:
    """Load CSV files, normalize regional headers & currencies to USD, and run strict QA."""
    issues: list[str] = []
    normalizations: list[str] = []
    frames: list[pd.DataFrame] = []
    active_fx = {k.upper(): float(v) for k, v in (fx_rates or DEFAULT_FX_TO_USD).items()}

    if not sources:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), DataQAResult(
            passed=False,
            files_loaded=0,
            total_rows=0,
            issues=["No CSV files provided."],
        )

    for src in sources:
        src_name = getattr(src, "name", str(src)) if not isinstance(src, (str, Path)) else Path(src).name
        try:
            if hasattr(src, "seek"):
                src.seek(0)
            df_raw = pd.read_csv(src)
        except Exception as exc:
            issues.append(f"{src_name}: Failed to read CSV ({exc}).")
            continue

        rename_map: dict[str, str] = {}
        mapped_aliases: list[str] = []
        for raw_col in df_raw.columns:
            clean_col = str(raw_col).strip()
            token = _normalize_header_token(clean_col)
            canonical = COLUMN_ALIASES.get(token)
            if canonical and canonical != clean_col and canonical not in rename_map.values():
                rename_map[raw_col] = canonical
                mapped_aliases.append(f"'{clean_col}'→'{canonical}'")
            else:
                rename_map[raw_col] = clean_col

        df_raw = df_raw.rename(columns=rename_map)
        if mapped_aliases:
            normalizations.append(
                f"{src_name}: Auto-mapped {len(mapped_aliases)} regional header(s) ({', '.join(mapped_aliases[:3])}"
                + ("..." if len(mapped_aliases) > 3 else "")
                + ")."
            )

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
        if missing_cols:
            issues.append(f"{src_name}: Missing required columns: {', '.join(missing_cols)}.")
            continue

        if df_raw.empty:
            issues.append(f"{src_name}: File contains zero data rows.")
            continue

        keep_cols = REQUIRED_COLUMNS + (["currency"] if "currency" in df_raw.columns else [])
        df_clean = df_raw[keep_cols].copy()
        df_clean["site"] = df_clean["site"].astype(str).str.strip()
        df_clean["incident_root_cause_note"] = (
            df_clean["incident_root_cause_note"].fillna("No root cause note recorded.").astype(str).str.strip()
        )

        if (df_clean["site"] == "").any() or df_clean["site"].str.lower().eq("nan").any():
            issues.append(f"{src_name}: Contains blank or missing 'site' values.")

        period_keys: list[str] = []
        month_labels: list[str] = []
        month_valid = True
        for row_idx, val in enumerate(df_clean["month"]):
            try:
                key, label = _parse_month_value(val)
                period_keys.append(key)
                month_labels.append(label)
            except ValueError as exc:
                issues.append(f"{src_name} (row {row_idx + 1}): {exc}")
                month_valid = False
        if not month_valid:
            continue

        df_clean["period_key"] = period_keys
        df_clean["month_label"] = month_labels

        numeric_valid = True
        for col in NUMERIC_COLUMNS:
            coerced = pd.to_numeric(df_clean[col], errors="coerce")
            if coerced.isna().any():
                bad_count = int(coerced.isna().sum())
                issues.append(f"{src_name}: Column '{col}' has {bad_count} missing or non-numeric value(s).")
                numeric_valid = False
            else:
                df_clean[col] = coerced
        if not numeric_valid:
            continue

        if "currency" in df_clean.columns:
            df_clean["source_currency"] = (
                df_clean["currency"].fillna("USD").astype(str).str.strip().str.upper()
            )
            unknown_curr = sorted(
                {c for c in df_clean["source_currency"].unique() if c not in active_fx}
            )
            if unknown_curr:
                issues.append(
                    f"{src_name}: Unsupported currency code(s): {', '.join(unknown_curr)}."
                )
                continue

            fx_series = df_clean["source_currency"].map(active_fx)
            non_usd = sorted({c for c in df_clean["source_currency"].unique() if c != "USD"})
            if non_usd:
                df_clean["hvac_energy_cost_usd"] = (df_clean["hvac_energy_cost_usd"] * fx_series).round(2)
                df_clean["vendor_maintenance_cost_usd"] = (
                    df_clean["vendor_maintenance_cost_usd"] * fx_series
                ).round(2)
                rate_summary = ", ".join(f"1 {c} = ${active_fx[c]:.4f}" for c in non_usd)
                normalizations.append(f"{src_name}: FX-normalized {', '.join(non_usd)} to USD ({rate_summary}).")
            df_clean = df_clean.drop(columns=["currency"])
        else:
            df_clean["source_currency"] = "USD"

        if ((df_clean["sla_compliance_pct"] < 0) | (df_clean["sla_compliance_pct"] > 100)).any():
            issues.append(f"{src_name}: 'sla_compliance_pct' contains values outside 0-100%.")
        for non_neg_col in [
            "work_orders_opened",
            "work_orders_closed",
            "hvac_energy_cost_usd",
            "vendor_maintenance_cost_usd",
            "open_critical_incidents",
        ]:
            if (df_clean[non_neg_col] < 0).any():
                issues.append(f"{src_name}: '{non_neg_col}' contains negative values.")

        frames.append(df_clean)

    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), DataQAResult(
            passed=False,
            files_loaded=len(sources),
            total_rows=0,
            issues=issues or ["No valid CSV data could be loaded."],
            normalizations=normalizations,
        )

    combined = pd.concat(frames, ignore_index=True)

    duplicates = combined.duplicated(subset=["site", "period_key"], keep=False)
    if duplicates.any():
        dup_pairs = (
            combined.loc[duplicates, ["site", "month_label"]]
            .drop_duplicates()
            .apply(lambda r: f"{r['site']} ({r['month_label']})", axis=1)
            .tolist()
        )
        issues.append(f"Duplicate site-month records detected: {', '.join(dup_pairs)}.")
        combined = combined.drop_duplicates(subset=["site", "period_key"], keep="last").reset_index(drop=True)

    consolidated = consolidate_data(combined)
    qa = DataQAResult(
        passed=len(issues) == 0,
        files_loaded=len(sources),
        total_rows=int(len(consolidated)),
        sites=sorted(consolidated["site"].unique().tolist()),
        months=consolidated.sort_values("period_key")["month_label"].drop_duplicates().tolist(),
        issues=issues,
        normalizations=normalizations,
    )
    return consolidated, qa


def consolidate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived totals, closure rates, and deterministic MoM deltas per site."""
    if df.empty:
        return df.copy()

    out = df.copy()
    if "period_key" not in out.columns or "month_label" not in out.columns:
        parsed = out["month"].apply(_parse_month_value)
        out["period_key"] = [p[0] for p in parsed]
        out["month_label"] = [p[1] for p in parsed]
    if "source_currency" not in out.columns:
        out["source_currency"] = "USD"

    out = out.sort_values(["site", "period_key"]).reset_index(drop=True)

    out["work_orders_opened"] = out["work_orders_opened"].astype(int)
    out["work_orders_closed"] = out["work_orders_closed"].astype(int)
    out["open_critical_incidents"] = out["open_critical_incidents"].astype(int)
    out["sla_compliance_pct"] = out["sla_compliance_pct"].astype(float).round(2)
    out["hvac_energy_cost_usd"] = out["hvac_energy_cost_usd"].astype(float).round(2)
    out["vendor_maintenance_cost_usd"] = out["vendor_maintenance_cost_usd"].astype(float).round(2)

    out["total_facilities_spend_usd"] = (
        out["hvac_energy_cost_usd"] + out["vendor_maintenance_cost_usd"]
    ).round(2)

    out["closure_rate_pct"] = np.where(
        out["work_orders_opened"] > 0,
        (out["work_orders_closed"] / out["work_orders_opened"] * 100.0).round(2),
        0.0,
    )

    grp = out.groupby("site", sort=False)
    prev_sla = grp["sla_compliance_pct"].shift(1)
    prev_hvac = grp["hvac_energy_cost_usd"].shift(1)
    prev_spend = grp["total_facilities_spend_usd"].shift(1)
    prev_incidents = grp["open_critical_incidents"].shift(1)

    out["sla_mom_delta_pp"] = (out["sla_compliance_pct"] - prev_sla).round(2)
    out["hvac_cost_mom_pct"] = (
        ((out["hvac_energy_cost_usd"] - prev_hvac) / prev_hvac.replace(0, np.nan)) * 100.0
    ).round(2)
    out["total_spend_mom_pct"] = (
        ((out["total_facilities_spend_usd"] - prev_spend) / prev_spend.replace(0, np.nan)) * 100.0
    ).round(2)
    out["incidents_mom_delta"] = out["open_critical_incidents"] - prev_incidents

    return out


def detect_anomalies(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Flag SLA breaches, MoM cost spikes (>15%), and elevated critical incidents (>2)."""
    anomalies: list[dict[str, Any]] = []
    if df.empty:
        return anomalies

    for row in df.sort_values(["period_key", "site"]).itertuples(index=False):
        if float(row.sla_compliance_pct) < SLA_BREACH_THRESHOLD:
            delta_text = ""
            if pd.notna(row.sla_mom_delta_pp):
                sign = "+" if float(row.sla_mom_delta_pp) > 0 else ""
                delta_text = f" ({sign}{float(row.sla_mom_delta_pp):.1f} pp MoM)"
            anomalies.append(
                {
                    "site": str(row.site),
                    "period_key": str(row.period_key),
                    "month_label": str(row.month_label),
                    "alert_type": "SLA_BREACH",
                    "severity": "HIGH",
                    "metric_value": round(float(row.sla_compliance_pct), 2),
                    "threshold": SLA_BREACH_THRESHOLD,
                    "summary": (
                        f"{row.site} ({row.month_label}): SLA compliance dropped to "
                        f"{float(row.sla_compliance_pct):.1f}%{delta_text}, below the "
                        f"{SLA_BREACH_THRESHOLD:.0f}% target."
                    ),
                    "root_cause_note": str(row.incident_root_cause_note),
                }
            )

        hvac_mom = float(row.hvac_cost_mom_pct) if pd.notna(row.hvac_cost_mom_pct) else None
        spend_mom = float(row.total_spend_mom_pct) if pd.notna(row.total_spend_mom_pct) else None

        if (hvac_mom is not None and hvac_mom > COST_SPIKE_MOM_PCT_THRESHOLD) or (
            spend_mom is not None and spend_mom > COST_SPIKE_MOM_PCT_THRESHOLD
        ):
            parts: list[str] = []
            trigger_val = 0.0
            if hvac_mom is not None and hvac_mom > COST_SPIKE_MOM_PCT_THRESHOLD:
                parts.append(
                    f"HVAC energy cost rose +{hvac_mom:.1f}% MoM to ${float(row.hvac_energy_cost_usd):,.0f}"
                )
                trigger_val = max(trigger_val, hvac_mom)
            if spend_mom is not None and spend_mom > COST_SPIKE_MOM_PCT_THRESHOLD:
                parts.append(
                    f"total facilities spend rose +{spend_mom:.2f}% MoM to ${float(row.total_facilities_spend_usd):,.0f}"
                )
                trigger_val = max(trigger_val, spend_mom)

            anomalies.append(
                {
                    "site": str(row.site),
                    "period_key": str(row.period_key),
                    "month_label": str(row.month_label),
                    "alert_type": "COST_SPIKE",
                    "severity": "HIGH" if trigger_val >= 20.0 else "MEDIUM",
                    "metric_value": round(trigger_val, 2),
                    "threshold": COST_SPIKE_MOM_PCT_THRESHOLD,
                    "summary": (
                        f"{row.site} ({row.month_label}): "
                        + " and ".join(parts)
                        + f", exceeding the +{COST_SPIKE_MOM_PCT_THRESHOLD:.0f}% MoM threshold."
                    ),
                    "root_cause_note": str(row.incident_root_cause_note),
                }
            )

        if int(row.open_critical_incidents) > CRITICAL_INCIDENT_THRESHOLD:
            anomalies.append(
                {
                    "site": str(row.site),
                    "period_key": str(row.period_key),
                    "month_label": str(row.month_label),
                    "alert_type": "CRITICAL_INCIDENTS",
                    "severity": "HIGH",
                    "metric_value": int(row.open_critical_incidents),
                    "threshold": CRITICAL_INCIDENT_THRESHOLD,
                    "summary": (
                        f"{row.site} ({row.month_label}): {int(row.open_critical_incidents)} open "
                        f"critical incidents, exceeding the threshold of {CRITICAL_INCIDENT_THRESHOLD}."
                    ),
                    "root_cause_note": str(row.incident_root_cause_note),
                }
            )

    return anomalies


def _safe_pct_change(current: float, previous: float) -> float:
    if previous == 0:
        return 0.0
    return round(((current - previous) / previous) * 100.0, 2)


def build_report_payload(
    df: pd.DataFrame,
    mode: str = "MBR",
    selected_site: str = "All APAC",
    target_month_label: str | None = None,
) -> dict[str, Any]:
    """Build a 100% deterministic, NaN-free JSON payload for dashboards, briefs, decks, and chat."""
    if df.empty:
        raise ValueError("Cannot build report payload from an empty dataset.")

    mode_upper = mode.upper().strip()
    if mode_upper not in {"MBR", "QBR"}:
        raise ValueError("mode must be 'MBR' or 'QBR'.")

    scoped_df = df.copy()
    if selected_site != "All APAC":
        scoped_df = scoped_df[scoped_df["site"] == selected_site].copy()
        if scoped_df.empty:
            raise ValueError(f"Selected site '{selected_site}' not found in dataset.")

    ordered_periods = (
        scoped_df[["period_key", "month_label"]]
        .drop_duplicates()
        .sort_values("period_key")
        .to_dict(orient="records")
    )
    period_keys = [p["period_key"] for p in ordered_periods]
    month_labels = [p["month_label"] for p in ordered_periods]
    label_to_key = {p["month_label"]: p["period_key"] for p in ordered_periods}

    if target_month_label and target_month_label in label_to_key:
        active_key = label_to_key[target_month_label]
        active_label = target_month_label
    else:
        active_key = period_keys[-1]
        active_label = month_labels[-1]

    active_idx = period_keys.index(active_key)
    prev_key = period_keys[active_idx - 1] if active_idx > 0 else None
    prev_label = month_labels[active_idx - 1] if active_idx > 0 else None

    if mode_upper == "MBR":
        period_df = scoped_df[scoped_df["period_key"] == active_key].copy()
        reporting_period_label = f"{active_label} (Monthly Business Review)"
    else:
        period_df = scoped_df.copy()
        reporting_period_label = f"{month_labels[0]} - {month_labels[-1]} (Quarterly Business Review)"

    curr_month_df = scoped_df[scoped_df["period_key"] == active_key]
    prev_month_df = scoped_df[scoped_df["period_key"] == prev_key] if prev_key else pd.DataFrame()

    total_wo_opened = int(period_df["work_orders_opened"].sum())
    total_wo_closed = int(period_df["work_orders_closed"].sum())
    closure_rate_pct = round((total_wo_closed / total_wo_opened) * 100.0, 2) if total_wo_opened > 0 else 0.0
    avg_sla_pct = round(float(period_df["sla_compliance_pct"].mean()), 2)
    total_hvac_usd = round(float(period_df["hvac_energy_cost_usd"].sum()), 2)
    total_vendor_usd = round(float(period_df["vendor_maintenance_cost_usd"].sum()), 2)
    total_spend_usd = round(float(period_df["total_facilities_spend_usd"].sum()), 2)
    end_period_open_incidents = int(curr_month_df["open_critical_incidents"].sum())
    cumulative_incidents = int(period_df["open_critical_incidents"].sum())

    mom_comparison: dict[str, Any] = {
        "available": bool(prev_key is not None and not prev_month_df.empty),
        "comparison_label": f"{active_label} vs {prev_label}" if prev_label else "Baseline period",
    }
    if mom_comparison["available"]:
        curr_wo = int(curr_month_df["work_orders_closed"].sum())
        prev_wo = int(prev_month_df["work_orders_closed"].sum())
        curr_sla = round(float(curr_month_df["sla_compliance_pct"].mean()), 2)
        prev_sla = round(float(prev_month_df["sla_compliance_pct"].mean()), 2)
        curr_spend = round(float(curr_month_df["total_facilities_spend_usd"].sum()), 2)
        prev_spend = round(float(prev_month_df["total_facilities_spend_usd"].sum()), 2)
        curr_hvac = round(float(curr_month_df["hvac_energy_cost_usd"].sum()), 2)
        prev_hvac = round(float(prev_month_df["hvac_energy_cost_usd"].sum()), 2)
        curr_inc = int(curr_month_df["open_critical_incidents"].sum())
        prev_inc = int(prev_month_df["open_critical_incidents"].sum())

        mom_comparison.update(
            {
                "work_orders_closed_delta": curr_wo - prev_wo,
                "work_orders_closed_delta_pct": _safe_pct_change(curr_wo, prev_wo),
                "sla_delta_pp": round(curr_sla - prev_sla, 2),
                "total_spend_delta_usd": round(curr_spend - prev_spend, 2),
                "total_spend_delta_pct": _safe_pct_change(curr_spend, prev_spend),
                "hvac_cost_delta_usd": round(curr_hvac - prev_hvac, 2),
                "hvac_cost_delta_pct": _safe_pct_change(curr_hvac, prev_hvac),
                "open_critical_incidents_delta": curr_inc - prev_inc,
            }
        )

    site_summaries: list[dict[str, Any]] = []
    for site_name in sorted(period_df["site"].unique().tolist()):
        s_df = period_df[period_df["site"] == site_name].sort_values("period_key")
        latest_row = s_df.iloc[-1]
        s_opened = int(s_df["work_orders_opened"].sum())
        s_closed = int(s_df["work_orders_closed"].sum())

        entry: dict[str, Any] = {
            "site": site_name,
            "months_covered": s_df["month_label"].tolist(),
            "latest_month": str(latest_row["month_label"]),
            "work_orders_opened": s_opened,
            "work_orders_closed": s_closed,
            "closure_rate_pct": round((s_closed / s_opened) * 100.0, 2) if s_opened > 0 else 0.0,
            "avg_sla_compliance_pct": round(float(s_df["sla_compliance_pct"].mean()), 2),
            "latest_sla_compliance_pct": round(float(latest_row["sla_compliance_pct"]), 2),
            "min_sla_compliance_pct": round(float(s_df["sla_compliance_pct"].min()), 2),
            "max_sla_compliance_pct": round(float(s_df["sla_compliance_pct"].max()), 2),
            "hvac_energy_cost_usd": round(float(s_df["hvac_energy_cost_usd"].sum()), 2),
            "latest_hvac_energy_cost_usd": round(float(latest_row["hvac_energy_cost_usd"]), 2),
            "vendor_maintenance_cost_usd": round(float(s_df["vendor_maintenance_cost_usd"].sum()), 2),
            "total_facilities_spend_usd": round(float(s_df["total_facilities_spend_usd"].sum()), 2),
            "latest_total_spend_usd": round(float(latest_row["total_facilities_spend_usd"]), 2),
            "open_critical_incidents": int(latest_row["open_critical_incidents"]),
            "cumulative_critical_incidents": int(s_df["open_critical_incidents"].sum()),
            "latest_root_cause_note": str(latest_row["incident_root_cause_note"]),
            "monthly_notes": [
                {"month": str(r.month_label), "note": str(r.incident_root_cause_note)}
                for r in s_df.itertuples(index=False)
            ],
        }

        if pd.notna(latest_row["sla_mom_delta_pp"]):
            entry["latest_sla_mom_delta_pp"] = round(float(latest_row["sla_mom_delta_pp"]), 2)
        if pd.notna(latest_row["hvac_cost_mom_pct"]):
            entry["latest_hvac_cost_mom_pct"] = round(float(latest_row["hvac_cost_mom_pct"]), 2)
        if pd.notna(latest_row["total_spend_mom_pct"]):
            entry["latest_total_spend_mom_pct"] = round(float(latest_row["total_spend_mom_pct"]), 2)
        if pd.notna(latest_row["incidents_mom_delta"]):
            entry["latest_incidents_mom_delta"] = int(latest_row["incidents_mom_delta"])

        site_summaries.append(entry)

    monthly_trend: list[dict[str, Any]] = []
    for p in ordered_periods:
        m_df = scoped_df[scoped_df["period_key"] == p["period_key"]]
        monthly_trend.append(
            {
                "period_key": p["period_key"],
                "month_label": p["month_label"],
                "work_orders_opened": int(m_df["work_orders_opened"].sum()),
                "work_orders_closed": int(m_df["work_orders_closed"].sum()),
                "avg_sla_compliance_pct": round(float(m_df["sla_compliance_pct"].mean()), 2),
                "hvac_energy_cost_usd": round(float(m_df["hvac_energy_cost_usd"].sum()), 2),
                "vendor_maintenance_cost_usd": round(float(m_df["vendor_maintenance_cost_usd"].sum()), 2),
                "total_facilities_spend_usd": round(float(m_df["total_facilities_spend_usd"].sum()), 2),
                "open_critical_incidents": int(m_df["open_critical_incidents"].sum()),
            }
        )

    all_anomalies = detect_anomalies(scoped_df)
    active_anomalies = (
        [a for a in all_anomalies if a["period_key"] == active_key]
        if mode_upper == "MBR"
        else all_anomalies
    )

    benchmark_site = max(site_summaries, key=lambda s: s["avg_sla_compliance_pct"])["site"]
    lowest_sla_site = min(site_summaries, key=lambda s: s["latest_sla_compliance_pct"])["site"]

    return {
        "report_mode": mode_upper,
        "reporting_period": reporting_period_label,
        "scope_site": selected_site,
        "active_month": active_label,
        "previous_month": prev_label or "N/A",
        "available_sites": sorted(df["site"].unique().tolist()),
        "available_months": df.sort_values("period_key")["month_label"].drop_duplicates().tolist(),
        "kpis": {
            "total_work_orders_opened": total_wo_opened,
            "total_work_orders_closed": total_wo_closed,
            "closure_rate_pct": closure_rate_pct,
            "avg_sla_compliance_pct": avg_sla_pct,
            "total_hvac_energy_cost_usd": total_hvac_usd,
            "total_vendor_maintenance_cost_usd": total_vendor_usd,
            "total_facilities_spend_usd": total_spend_usd,
            "open_critical_incidents": end_period_open_incidents,
            "cumulative_critical_incidents": cumulative_incidents,
        },
        "mom_comparison": mom_comparison,
        "benchmark_site": benchmark_site,
        "lowest_sla_site": lowest_sla_site,
        "site_summaries": site_summaries,
        "monthly_trend": monthly_trend,
        "anomalies": active_anomalies,
        "thresholds": {
            "sla_breach_pct": SLA_BREACH_THRESHOLD,
            "cost_spike_mom_pct": COST_SPIKE_MOM_PCT_THRESHOLD,
            "critical_incidents_max": CRITICAL_INCIDENT_THRESHOLD,
        },
    }


def _collect_verified_numbers(obj: Any, bucket: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            bucket.add(round(float(obj), 2))
            bucket.add(round(abs(float(obj)), 2))
            bucket.add(round(float(obj), 1))
            bucket.add(round(abs(float(obj)), 1))
            bucket.add(float(round(obj)))
            bucket.add(float(round(abs(obj))))
    elif isinstance(obj, str):
        for match in re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", obj):
            try:
                val = float(match.replace(",", ""))
                bucket.add(round(val, 2))
                bucket.add(round(abs(val), 2))
            except ValueError:
                continue
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_verified_numbers(v, bucket)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_verified_numbers(item, bucket)


def verify_brief_numbers(brief_text: str, payload: dict[str, Any]) -> VerificationResult:
    """Audit numeric figures cited in the generated brief against the deterministic Pandas payload."""
    verified_pool: set[float] = set()
    _collect_verified_numbers(payload, verified_pool)
    verified_pool.update(
        {
            float(len(payload.get("available_sites", []))),
            float(len(payload.get("available_months", []))),
            float(len(payload.get("anomalies", []))),
            30.0,
            60.0,
            90.0,
        }
    )

    cleaned_lines: list[str] = []
    for line in brief_text.splitlines():
        stripped = re.sub(r"^\s*\d+\.\s+", "", line)
        stripped = re.sub(r"\bQ[1-4]\b", "", stripped)
        stripped = re.sub(r"\b20\d{2}\b", "", stripped)
        cleaned_lines.append(stripped)
    cleaned_text = "\n".join(cleaned_lines)

    token_pattern = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
    raw_tokens = token_pattern.findall(cleaned_text)

    unverified: list[str] = []
    matched_count = 0

    for token in raw_tokens:
        numeric_str = token.replace("$", "").replace("%", "").replace(",", "").lstrip("+")
        try:
            val = float(numeric_str)
        except ValueError:
            continue

        is_match = any(
            abs(val - v) <= 0.05 or abs(abs(val) - v) <= 0.05 for v in verified_pool
        )
        if is_match:
            matched_count += 1
        else:
            unverified.append(token)

    kpis = payload["kpis"]
    key_checks: list[tuple[str, str, list[str]]] = [
        (
            "Total Work Orders Closed",
            f"{kpis['total_work_orders_closed']:,}",
            [f"{kpis['total_work_orders_closed']:,}", str(kpis["total_work_orders_closed"])],
        ),
        (
            "Avg SLA Compliance %",
            f"{kpis['avg_sla_compliance_pct']:.2f}%",
            [f"{kpis['avg_sla_compliance_pct']:.2f}%", f"{kpis['avg_sla_compliance_pct']:.1f}%"],
        ),
        (
            "Total Facilities Spend (USD)",
            f"${kpis['total_facilities_spend_usd']:,.0f}",
            [
                f"${kpis['total_facilities_spend_usd']:,.0f}",
                f"${kpis['total_facilities_spend_usd']:,.2f}",
            ],
        ),
        (
            "Open Critical Incidents",
            str(kpis["open_critical_incidents"]),
            [str(kpis["open_critical_incidents"])],
        ),
    ]

    reconciliation_rows: list[dict[str, Any]] = []
    for metric_name, truth_display, candidate_strings in key_checks:
        present = any(c in brief_text for c in candidate_strings)
        reconciliation_rows.append(
            {
                "Metric": metric_name,
                "Pandas Ground Truth": truth_display,
                "Status": "Matched" if present else "Not Cited",
            }
        )

    total_checked = matched_count + len(unverified)
    return VerificationResult(
        passed=(len(unverified) == 0 and total_checked > 0),
        total_numbers_checked=total_checked,
        matched_count=matched_count,
        unverified_figures=sorted(set(unverified)),
        reconciliation_rows=reconciliation_rows,
    )
