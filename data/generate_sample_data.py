"""Generate deterministic synthetic Q4 APAC IFM datasets plus a Tokyo pilot-scaling CSV."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

SAMPLE_DATA: dict[str, list[dict[str, object]]] = {
    "bengaluru_ifm.csv": [
        {
            "site": "Bengaluru",
            "month": "2026-10",
            "work_orders_opened": 410,
            "work_orders_closed": 402,
            "sla_compliance_pct": 96.8,
            "hvac_energy_cost_usd": 42500.00,
            "vendor_maintenance_cost_usd": 31200.00,
            "open_critical_incidents": 1,
            "incident_root_cause_note": (
                "Routine campus operations; minor UPS battery replacement completed within SLA."
            ),
        },
        {
            "site": "Bengaluru",
            "month": "2026-11",
            "work_orders_opened": 425,
            "work_orders_closed": 414,
            "sla_compliance_pct": 96.5,
            "hvac_energy_cost_usd": 43100.00,
            "vendor_maintenance_cost_usd": 31800.00,
            "open_critical_incidents": 1,
            "incident_root_cause_note": (
                "Early signs of mechanical vendor technician attrition; temporary shift overtime "
                "absorbed preventive maintenance load."
            ),
        },
        {
            "site": "Bengaluru",
            "month": "2026-12",
            "work_orders_opened": 468,
            "work_orders_closed": 394,
            "sla_compliance_pct": 84.2,
            "hvac_energy_cost_usd": 44200.00,
            "vendor_maintenance_cost_usd": 34600.00,
            "open_critical_incidents": 4,
            "incident_root_cause_note": (
                "Sharp SLA compliance drop (-12.3 pp MoM) driven by HVAC vendor technician shortage "
                "(5 unfilled roles), creating a 74-ticket backlog in preventive HVAC work orders "
                "and delayed response on 4 critical AHU faults."
            ),
        },
    ],
    "singapore_ifm.csv": [
        {
            "site": "Singapore",
            "month": "2026-10",
            "work_orders_opened": 315,
            "work_orders_closed": 310,
            "sla_compliance_pct": 95.6,
            "hvac_energy_cost_usd": 61000.00,
            "vendor_maintenance_cost_usd": 28500.00,
            "open_critical_incidents": 1,
            "incident_root_cause_note": (
                "Normal commercial tower operation; scheduled BMS sensor calibration completed on Tower B."
            ),
        },
        {
            "site": "Singapore",
            "month": "2026-11",
            "work_orders_opened": 320,
            "work_orders_closed": 314,
            "sla_compliance_pct": 95.2,
            "hvac_energy_cost_usd": 62500.00,
            "vendor_maintenance_cost_usd": 29000.00,
            "open_critical_incidents": 2,
            "incident_root_cause_note": (
                "Chiller #2 condenser fouling flagged during routine inspection; elevated kW/TR "
                "energy draw observed in final week of November."
            ),
        },
        {
            "site": "Singapore",
            "month": "2026-12",
            "work_orders_opened": 338,
            "work_orders_closed": 326,
            "sla_compliance_pct": 94.1,
            "hvac_energy_cost_usd": 77500.00,
            "vendor_maintenance_cost_usd": 33500.00,
            "open_critical_incidents": 2,
            "incident_root_cause_note": (
                "HVAC energy cost spiked +24.0% MoM due to Chiller #2 plant inefficiency "
                "(fouled condenser tubes) combined with extended after-hours cooling for year-end "
                "operations and emergency descaling maintenance."
            ),
        },
    ],
    "sydney_ifm.csv": [
        {
            "site": "Sydney",
            "month": "2026-10",
            "work_orders_opened": 260,
            "work_orders_closed": 258,
            "sla_compliance_pct": 97.9,
            "hvac_energy_cost_usd": 34200.00,
            "vendor_maintenance_cost_usd": 24100.00,
            "open_critical_incidents": 0,
            "incident_root_cause_note": (
                "Benchmark performance; predictive BMS scheduling stabilized HVAC load with zero critical incidents."
            ),
        },
        {
            "site": "Sydney",
            "month": "2026-11",
            "work_orders_opened": 268,
            "work_orders_closed": 266,
            "sla_compliance_pct": 98.1,
            "hvac_energy_cost_usd": 34900.00,
            "vendor_maintenance_cost_usd": 24400.00,
            "open_critical_incidents": 1,
            "incident_root_cause_note": (
                "Sustained 98%+ SLA performance; single minor fire-panel false alarm resolved within 25 minutes."
            ),
        },
        {
            "site": "Sydney",
            "month": "2026-12",
            "work_orders_opened": 274,
            "work_orders_closed": 272,
            "sla_compliance_pct": 98.4,
            "hvac_energy_cost_usd": 35800.00,
            "vendor_maintenance_cost_usd": 24700.00,
            "open_critical_incidents": 0,
            "incident_root_cause_note": (
                "APAC benchmark site; 98.4% SLA compliance achieved via disciplined preventive "
                "maintenance cadence and cross-trained on-site engineering technicians."
            ),
        },
    ],
}

TOKYO_PILOT_DATA: list[dict[str, object]] = [
    {
        "Site Name": "Tokyo",
        "Reporting Month": "Oct 2026",
        "WOs Opened": 295,
        "WOs Closed": 289,
        "SLA %": 96.4,
        "HVAC Energy Cost": 8200000.00,
        "Vendor Maintenance Cost": 4100000.00,
        "Critical Incidents": 0,
        "Root Cause Note": "Steady Tokyo hub operations; automated VAV damper tuning completed on floors 12-18.",
        "Currency": "JPY",
    },
    {
        "Site Name": "Tokyo",
        "Reporting Month": "Nov 2026",
        "WOs Opened": 304,
        "WOs Closed": 296,
        "SLA %": 95.8,
        "HVAC Energy Cost": 8450000.00,
        "Vendor Maintenance Cost": 4250000.00,
        "Critical Incidents": 1,
        "Root Cause Note": "Single critical alert from seismic backup generator transfer switch test; resolved in 40 mins.",
        "Currency": "JPY",
    },
    {
        "Site Name": "Tokyo",
        "Reporting Month": "Dec 2026",
        "WOs Opened": 312,
        "WOs Closed": 305,
        "SLA %": 96.2,
        "HVAC Energy Cost": 8600000.00,
        "Vendor Maintenance Cost": 4300000.00,
        "Critical Incidents": 0,
        "Root Cause Note": "Strong winter heating efficiency; all preventive boiler and BMS checks closed on schedule.",
        "Currency": "JPY",
    },
]


def generate_sample_csvs(output_dir: Path | str | None = None) -> list[Path]:
    """Write the 3 base APAC IFM CSV files to `output_dir` and return their paths."""
    target_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent
    target_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    for filename, rows in SAMPLE_DATA.items():
        file_path = target_dir / filename
        pd.DataFrame(rows).to_csv(file_path, index=False)
        written_paths.append(file_path)

    return written_paths


def generate_tokyo_pilot_csv(output_dir: Path | str | None = None) -> Path:
    """Write the optional Tokyo expansion CSV (regional headers + JPY currency)."""
    base_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "extra_sites"
    base_dir.mkdir(parents=True, exist_ok=True)
    tokyo_path = base_dir / "tokyo_ifm.csv"
    pd.DataFrame(TOKYO_PILOT_DATA).to_csv(tokyo_path, index=False)
    return tokyo_path


if __name__ == "__main__":
    paths = generate_sample_csvs()
    tokyo_path = generate_tokyo_pilot_csv()
    print(f"Generated {len(paths)} base APAC IFM CSV files:")
    for path in paths:
        print(f"  - {path}")
    print("Generated optional Pilot-to-APAC expansion CSV (JPY + regional headers):")
    print(f"  - {tokyo_path}")
