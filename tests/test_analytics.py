"""Unit & integration tests for deterministic APAC IFM analytics, PPTX export, and agent guardrails."""

from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from pptx import Presentation
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.generate_sample_data import generate_sample_csvs, generate_tokyo_pilot_csv
from src.agent import (
    LLMConfig,
    answer_ops_question,
    generate_escalation_draft,
    generate_executive_brief,
)
from src.analytics import (
    build_report_payload,
    detect_anomalies,
    load_and_validate_csvs,
    verify_brief_numbers,
)
from src.deck_generator import build_executive_deck


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert v is not None, f"Unexpected None value at {path}.{k}"
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert item is not None, f"Unexpected None item at {path}[{i}]"
            _assert_no_nan_or_inf(item, f"{path}[{i}]")


@pytest.fixture()
def sample_csv_paths(tmp_path: Path) -> list[Path]:
    return generate_sample_csvs(tmp_path)


def test_schema_validation_passes_on_sample_data(sample_csv_paths: list[Path]) -> None:
    df, qa = load_and_validate_csvs(sample_csv_paths)
    assert qa.passed is True
    assert qa.files_loaded == 3
    assert qa.total_rows == 9
    assert qa.sites == ["Bengaluru", "Singapore", "Sydney"]
    assert qa.months == ["Oct 2026", "Nov 2026", "Dec 2026"]
    assert qa.issues == []
    assert len(df) == 9


def test_schema_validation_catches_missing_columns_and_bad_ranges(tmp_path: Path) -> None:
    bad_schema_csv = tmp_path / "bad_schema.csv"
    pd.DataFrame([{"site": "Bengaluru", "month": "2026-12"}]).to_csv(bad_schema_csv, index=False)
    _, qa_missing = load_and_validate_csvs([bad_schema_csv])
    assert qa_missing.passed is False
    assert any("Missing required columns" in msg for msg in qa_missing.issues)

    bad_range_csv = tmp_path / "bad_range.csv"
    pd.DataFrame(
        [
            {
                "site": "Bengaluru",
                "month": "2026-12",
                "work_orders_opened": 100,
                "work_orders_closed": 95,
                "sla_compliance_pct": 112.5,
                "hvac_energy_cost_usd": -500.0,
                "vendor_maintenance_cost_usd": 1000.0,
                "open_critical_incidents": 1,
                "incident_root_cause_note": "Range check test",
            }
        ]
    ).to_csv(bad_range_csv, index=False)
    _, qa_range = load_and_validate_csvs([bad_range_csv])
    assert qa_range.passed is False
    assert any("outside 0-100%" in msg for msg in qa_range.issues)
    assert any("negative values" in msg for msg in qa_range.issues)


def test_regional_header_mapping_and_jpy_fx_normalization(tmp_path: Path) -> None:
    base_paths = generate_sample_csvs(tmp_path / "base")
    tokyo_path = generate_tokyo_pilot_csv(tmp_path / "extra")

    df, qa = load_and_validate_csvs(base_paths + [tokyo_path])
    assert qa.passed is True
    assert qa.total_rows == 12
    assert "Tokyo" in qa.sites
    assert any("Auto-mapped" in msg for msg in qa.normalizations)
    assert any("FX-normalized JPY" in msg for msg in qa.normalizations)

    tokyo_dec = df[(df["site"] == "Tokyo") & (df["period_key"] == "2026-12")].iloc[0]
    assert tokyo_dec["hvac_energy_cost_usd"] == pytest.approx(55900.0)
    assert tokyo_dec["sla_compliance_pct"] == pytest.approx(96.2)
    assert tokyo_dec["source_currency"] == "JPY"


def test_deterministic_sla_mom_and_qbr_calculations(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)

    blr_dec = df[(df["site"] == "Bengaluru") & (df["period_key"] == "2026-12")].iloc[0]
    assert blr_dec["sla_compliance_pct"] == pytest.approx(84.2)
    assert blr_dec["sla_mom_delta_pp"] == pytest.approx(-12.3)

    sg_dec = df[(df["site"] == "Singapore") & (df["period_key"] == "2026-12")].iloc[0]
    assert sg_dec["hvac_cost_mom_pct"] == pytest.approx(24.0)
    assert sg_dec["total_facilities_spend_usd"] == pytest.approx(111000.0)

    mbr_dec = build_report_payload(df, mode="MBR", selected_site="All APAC", target_month_label="Dec 2026")
    assert mbr_dec["kpis"]["total_work_orders_closed"] == 992
    assert mbr_dec["kpis"]["avg_sla_compliance_pct"] == pytest.approx(92.23)
    assert mbr_dec["kpis"]["total_facilities_spend_usd"] == pytest.approx(250300.0)
    assert mbr_dec["kpis"]["open_critical_incidents"] == 6
    assert mbr_dec["benchmark_site"] == "Sydney"

    qbr = build_report_payload(df, mode="QBR", selected_site="All APAC")
    assert qbr["kpis"]["total_work_orders_closed"] == 2956
    assert qbr["kpis"]["total_facilities_spend_usd"] == pytest.approx(697500.0)


def test_anomaly_flagging_accuracy(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)
    anomalies = detect_anomalies(df)

    alert_keys = {(a["site"], a["period_key"], a["alert_type"]) for a in anomalies}
    assert ("Bengaluru", "2026-12", "SLA_BREACH") in alert_keys
    assert ("Bengaluru", "2026-12", "CRITICAL_INCIDENTS") in alert_keys
    assert ("Singapore", "2026-12", "COST_SPIKE") in alert_keys
    assert not any(a["site"] == "Sydney" for a in anomalies)


def test_zero_nan_or_missing_figures_in_report_outputs(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)
    for mode in ("MBR", "QBR"):
        for site in ("All APAC", "Bengaluru", "Singapore", "Sydney"):
            payload = build_report_payload(df, mode=mode, selected_site=site)
            _assert_no_nan_or_inf(payload)


def test_brief_verification_passes_and_catches_hallucinations(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)
    offline_cfg = LLMConfig(api_key=None, base_url=None, model="offline")

    for mode in ("MBR", "QBR"):
        payload = build_report_payload(df, mode=mode, selected_site="All APAC")
        brief_md, _ = generate_executive_brief(payload, config=offline_cfg)
        result = verify_brief_numbers(brief_md, payload)
        assert result.passed is True, f"Unverified figures in {mode} brief: {result.unverified_figures}"

        tampered_brief = brief_md + "\n\nFabricated spend figure: $999,999 with 41.7% savings."
        tampered_result = verify_brief_numbers(tampered_brief, payload)
        assert tampered_result.passed is False
        assert "$999,999" in tampered_result.unverified_figures


def test_pptx_deck_generation_valid_slides(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)
    for mode in ("MBR", "QBR"):
        payload = build_report_payload(df, mode=mode, selected_site="All APAC")
        deck_bytes = build_executive_deck(payload, df)
        assert len(deck_bytes) > 10_000

        prs = Presentation(BytesIO(deck_bytes))
        assert len(prs.slides) == 5
        slide_3_charts = [shape for shape in prs.slides[2].shapes if shape.has_chart]
        assert len(slide_3_charts) == 2


def test_chat_agent_grounding_and_tokyo_escalation(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)
    offline_cfg = LLMConfig(api_key=None, base_url=None, model="offline")

    answer_tokyo, ctx_tokyo, _ = answer_ops_question(
        "What is the Tokyo site's SLA compliance?", df, config=offline_cfg
    )
    assert ctx_tokyo["missing_site_requested"] == "Tokyo"
    assert "not available" in answer_tokyo.lower()
    assert "escalate" in answer_tokyo.lower()

    answer_sla, _, _ = answer_ops_question(
        "Which APAC site had the worst SLA drop in December and why?", df, config=offline_cfg
    )
    assert "Bengaluru" in answer_sla
    assert "84.2%" in answer_sla

    answer_cost, _, _ = answer_ops_question(
        "Why did Singapore's facilities spend increase last month?", df, config=offline_cfg
    )
    assert "Singapore" in answer_cost
    assert "+24.0%" in answer_cost


def test_escalation_draft_generation_cites_verified_metrics(sample_csv_paths: list[Path]) -> None:
    df, _ = load_and_validate_csvs(sample_csv_paths)
    anomalies = detect_anomalies(df)
    sla_alert = next(a for a in anomalies if a["site"] == "Bengaluru" and a["alert_type"] == "SLA_BREACH")

    draft = generate_escalation_draft(alert=sla_alert, reporting_period="Dec 2026 (MBR)")
    assert "Bengaluru" in draft
    assert "84.2%" in draft
    assert "SLA_BREACH" in draft

    missing_draft = generate_escalation_draft(missing_site="Tokyo", reporting_period="Dec 2026 (MBR)")
    assert "Tokyo" in missing_draft
    assert "ACTION REQUIRED" in missing_draft
