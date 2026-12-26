"""Deterministic 5-slide Executive MBR/QBR PowerPoint (.pptx) generator using native PPTX charts."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY_RGB = RGBColor(0x1B, 0x2A, 0x41)
TEAL_RGB = RGBColor(0x2E, 0x86, 0xAB)
SLATE_RGB = RGBColor(0x64, 0x74, 0x8B)
TEXT_RGB = RGBColor(0x0F, 0x17, 0x2A)
CANVAS_RGB = RGBColor(0xF4, 0xF6, 0xF9)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)
BORDER_RGB = RGBColor(0xE2, 0xE8, 0xF0)
ALERT_RED_RGB = RGBColor(0xB9, 0x1C, 0x1C)
ALERT_BG_RGB = RGBColor(0xFE, 0xF2, 0xF2)
OK_GREEN_RGB = RGBColor(0x0F, 0x76, 0x6E)
OK_BG_RGB = RGBColor(0xEC, 0xFD, 0xF5)


def _set_slide_bg(slide: Any, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header_bar(slide: Any, title: str, subtitle: str) -> None:
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY_RGB
    band.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL_RGB
    accent.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.14), Inches(11.8), Inches(0.45))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_RGB

    sub_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.58), Inches(11.8), Inches(0.35))
    stf = sub_box.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.size = Pt(11)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)


def _add_footer(slide: Any, page_num: int) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12.1), Inches(0.3))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = f"APAC GREF Integrated Facilities Management  |  100% Deterministic Pandas Analytics  |  Slide {page_num} of 5"
    p.font.size = Pt(8.5)
    p.font.color.rgb = SLATE_RGB


def _add_kpi_card(
    slide: Any, left: float, top: float, width: float, height: float, label: str, value: str, delta: str
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE_RGB
    card.line.color.rgb = BORDER_RGB
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.07))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL_RGB
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.18), Inches(width - 0.36), Inches(height - 0.25))
    tf = tb.text_frame
    tf.word_wrap = True

    p1 = tf.paragraphs[0]
    p1.text = label.upper()
    p1.font.size = Pt(9.5)
    p1.font.bold = True
    p1.font.color.rgb = SLATE_RGB

    p2 = tf.add_paragraph()
    p2.text = value
    p2.space_before = Pt(6)
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = NAVY_RGB

    p3 = tf.add_paragraph()
    p3.text = delta
    p3.space_before = Pt(4)
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = SLATE_RGB


def build_executive_deck(payload: dict[str, Any], trend_df: pd.DataFrame) -> bytes:
    """Compile a 5-slide executive MBR/QBR PowerPoint deck from verified Pandas data."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    mode = payload["report_mode"]
    scope = payload["scope_site"]
    period = payload["reporting_period"]
    kpis = payload["kpis"]
    mom = payload["mom_comparison"]
    anomalies = payload["anomalies"]

    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, NAVY_RGB)

    accent_left = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(1.75), Inches(0.1), Inches(3.7))
    accent_left.fill.solid()
    accent_left.fill.fore_color.rgb = TEAL_RGB
    accent_left.line.fill.background()

    cover_box = s1.shapes.add_textbox(Inches(1.15), Inches(1.75), Inches(10.8), Inches(3.8))
    ctf = cover_box.text_frame
    ctf.word_wrap = True

    cp0 = ctf.paragraphs[0]
    cp0.text = "GLOBAL REAL ESTATE & FACILITIES (GREF)  •  APAC IFM"
    cp0.font.size = Pt(12)
    cp0.font.bold = True
    cp0.font.color.rgb = TEAL_RGB

    cp1 = ctf.add_paragraph()
    cp1.text = f"APAC IFM {mode} Executive Business Review"
    cp1.space_before = Pt(14)
    cp1.font.size = Pt(36)
    cp1.font.bold = True
    cp1.font.color.rgb = WHITE_RGB

    cp2 = ctf.add_paragraph()
    cp2.text = f"Portfolio Scope: {scope}   |   {period}"
    cp2.space_before = Pt(14)
    cp2.font.size = Pt(16)
    cp2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    cp3 = ctf.add_paragraph()
    cp3.text = (
        f"Sites Covered: {', '.join(payload['available_sites'])}   |   "
        f"Active Risk Alerts: {len(anomalies)}   |   Benchmark Hub: {payload['benchmark_site']}"
    )
    cp3.space_before = Pt(28)
    cp3.font.size = Pt(12)
    cp3.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    s2 = prs.slides.add_slide(blank)
    _set_slide_bg(s2, CANVAS_RGB)
    _add_header_bar(s2, f"{mode} Executive KPI Scorecard", f"{scope}  •  {period}")

    comp_lbl = mom.get("comparison_label", "Baseline")
    wo_delta = (
        f"{mom['work_orders_closed_delta']:+,} ({mom['work_orders_closed_delta_pct']:+.1f}%) {comp_lbl}"
        if mom.get("available")
        else f"Closure Rate: {kpis['closure_rate_pct']:.1f}%"
    )
    sla_delta = (
        f"{mom['sla_delta_pp']:+.2f} pp ({comp_lbl})"
        if mom.get("available")
        else f"Contract Floor: {payload['thresholds']['sla_breach_pct']:.0f}%"
    )
    spend_delta = (
        f"{mom['total_spend_delta_usd']:+,.0f} USD ({mom['total_spend_delta_pct']:+.1f}%) {comp_lbl}"
        if mom.get("available")
        else f"HVAC Share: ${kpis['total_hvac_energy_cost_usd']:,.0f}"
    )
    inc_delta = (
        f"{mom['open_critical_incidents_delta']:+d} ({comp_lbl})"
        if mom.get("available")
        else "Threshold <= 2 / site"
    )

    _add_kpi_card(s2, 0.6, 1.45, 2.85, 1.55, "Work Orders Closed", f"{kpis['total_work_orders_closed']:,}", wo_delta)
    _add_kpi_card(s2, 3.68, 1.45, 2.85, 1.55, "Avg SLA Compliance", f"{kpis['avg_sla_compliance_pct']:.2f}%", sla_delta)
    _add_kpi_card(s2, 6.76, 1.45, 2.85, 1.55, "Total Facilities Spend", f"${kpis['total_facilities_spend_usd']:,.0f}", spend_delta)
    _add_kpi_card(s2, 9.84, 1.45, 2.85, 1.55, "Open Critical Incidents", f"{kpis['open_critical_incidents']}", inc_delta)

    sum_card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(3.3), Inches(12.09), Inches(3.4))
    sum_card.fill.solid()
    sum_card.fill.fore_color.rgb = WHITE_RGB
    sum_card.line.color.rgb = BORDER_RGB
    sum_card.line.width = Pt(1)

    st_box = s2.shapes.add_textbox(Inches(0.88), Inches(3.52), Inches(11.5), Inches(3.0))
    stf = st_box.text_frame
    stf.word_wrap = True

    sp0 = stf.paragraphs[0]
    sp0.text = "EXECUTIVE HIGHLIGHTS"
    sp0.font.size = Pt(11)
    sp0.font.bold = True
    sp0.font.color.rgb = TEAL_RGB

    bullets = [
        (
            f"Operational Volume: Closed {kpis['total_work_orders_closed']:,} of "
            f"{kpis['total_work_orders_opened']:,} opened work orders ({kpis['closure_rate_pct']:.2f}% closure rate) "
            f"with an average SLA compliance of {kpis['avg_sla_compliance_pct']:.2f}%."
        ),
        (
            f"Cost Structure: Total facilities spend reached ${kpis['total_facilities_spend_usd']:,.0f} "
            f"(HVAC Energy: ${kpis['total_hvac_energy_cost_usd']:,.0f}; Vendor Maintenance: "
            f"${kpis['total_vendor_maintenance_cost_usd']:,.0f})."
        ),
        (
            f"Benchmark Leadership: {payload['benchmark_site']} led regional SLA reliability; "
            f"{len(anomalies)} automated threshold alert(s) flagged for leadership intervention."
        ),
    ]
    for b_text in bullets:
        bp = stf.add_paragraph()
        bp.text = f"•  {b_text}"
        bp.space_before = Pt(10)
        bp.font.size = Pt(13)
        bp.font.color.rgb = TEXT_RGB

    _add_footer(s2, 2)

    s3 = prs.slides.add_slide(blank)
    _set_slide_bg(s3, CANVAS_RGB)
    _add_header_bar(s3, "Regional SLA & Facilities Spend Trends", f"Multi-Month Portfolio Trajectory  •  {scope}")

    ordered_months = (
        trend_df[["period_key", "month_label"]]
        .drop_duplicates()
        .sort_values("period_key")["month_label"]
        .tolist()
    )
    sites_sorted = sorted(trend_df["site"].unique().tolist())

    sla_pivot = (
        trend_df.pivot_table(index="month_label", columns="site", values="sla_compliance_pct", aggfunc="mean")
        .reindex(ordered_months)
        .fillna(0.0)
    )
    sla_chart_data = CategoryChartData()
    sla_chart_data.categories = ordered_months
    for site_name in sites_sorted:
        sla_chart_data.add_series(site_name, [round(float(v), 2) for v in sla_pivot[site_name].tolist()])

    sla_shape = s3.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.45), Inches(5.9), Inches(5.25), sla_chart_data
    )
    sla_chart = sla_shape.chart
    sla_chart.has_title = True
    sla_chart.chart_title.text_frame.text = "SLA Compliance (%) by Site"
    sla_chart.chart_title.text_frame.paragraphs[0].font.size = Pt(13)
    sla_chart.chart_title.text_frame.paragraphs[0].font.bold = True
    sla_chart.has_legend = True
    sla_chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    sla_chart.legend.include_in_layout = False
    sla_chart.value_axis.minimum_scale = 75.0
    sla_chart.value_axis.maximum_scale = 100.0

    spend_pivot = (
        trend_df.pivot_table(
            index="month_label", columns="site", values="total_facilities_spend_usd", aggfunc="sum"
        )
        .reindex(ordered_months)
        .fillna(0.0)
    )
    spend_chart_data = CategoryChartData()
    spend_chart_data.categories = ordered_months
    for site_name in sites_sorted:
        spend_chart_data.add_series(site_name, [round(float(v), 0) for v in spend_pivot[site_name].tolist()])

    spend_shape = s3.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.8), Inches(1.45), Inches(5.9), Inches(5.25), spend_chart_data
    )
    spend_chart = spend_shape.chart
    spend_chart.has_title = True
    spend_chart.chart_title.text_frame.text = "Monthly Facilities Spend (USD) by Site"
    spend_chart.chart_title.text_frame.paragraphs[0].font.size = Pt(13)
    spend_chart.chart_title.text_frame.paragraphs[0].font.bold = True
    spend_chart.has_legend = True
    spend_chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    spend_chart.legend.include_in_layout = False

    _add_footer(s3, 3)

    s4 = prs.slides.add_slide(blank)
    _set_slide_bg(s4, CANVAS_RGB)
    _add_header_bar(s4, "Site-by-Site Consolidated Performance", f"Verified Pandas Rollup  •  {period}")

    headers = [
        "Site",
        "WO Closed",
        "Closure %",
        "Avg SLA %",
        "Latest SLA %",
        "HVAC Energy ($)",
        "Total Spend ($)",
        "Critical Inc.",
    ]
    rows_data = payload["site_summaries"]
    table_shape = s4.shapes.add_table(
        len(rows_data) + 1, len(headers), Inches(0.6), Inches(1.5), Inches(12.1), Inches(0.55 * (len(rows_data) + 1))
    )
    table = table_shape.table

    col_widths = [1.7, 1.3, 1.3, 1.35, 1.45, 1.85, 1.85, 1.3]
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY_RGB
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = WHITE_RGB
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT

    for r_idx, s in enumerate(rows_data, start=1):
        bg = WHITE_RGB if r_idx % 2 == 1 else RGBColor(0xF8, 0xFA, 0xFC)
        vals = [
            s["site"],
            f"{s['work_orders_closed']:,}",
            f"{s['closure_rate_pct']:.1f}%",
            f"{s['avg_sla_compliance_pct']:.2f}%",
            f"{s['latest_sla_compliance_pct']:.1f}%",
            f"${s['hvac_energy_cost_usd']:,.0f}",
            f"${s['total_facilities_spend_usd']:,.0f}",
            str(s["open_critical_incidents"]),
        ]
        for c_idx, val_str in enumerate(vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val_str
            p.font.size = Pt(10.5)
            p.font.bold = c_idx == 0
            p.font.color.rgb = ALERT_RED_RGB if (c_idx == 4 and s["latest_sla_compliance_pct"] < 90.0) else TEXT_RGB
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT

    _add_footer(s4, 4)

    s5 = prs.slides.add_slide(blank)
    _set_slide_bg(s5, CANVAS_RGB)
    _add_header_bar(s5, "Automated Risk Register & Next-Month Action Plan", f"Decision & Escalation Brief  •  {scope}")

    left_card = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(1.45), Inches(5.9), Inches(5.3))
    left_card.fill.solid()
    left_card.fill.fore_color.rgb = ALERT_BG_RGB if anomalies else OK_BG_RGB
    left_card.line.color.rgb = ALERT_RED_RGB if anomalies else OK_GREEN_RGB
    left_card.line.width = Pt(1)

    ltb = s5.shapes.add_textbox(Inches(0.85), Inches(1.65), Inches(5.4), Inches(4.9))
    ltf = ltb.text_frame
    ltf.word_wrap = True
    lp0 = ltf.paragraphs[0]
    lp0.text = "FLAGGED ANOMALIES & VERIFIED ROOT CAUSES"
    lp0.font.size = Pt(11)
    lp0.font.bold = True
    lp0.font.color.rgb = ALERT_RED_RGB if anomalies else OK_GREEN_RGB

    if anomalies:
        for alert in anomalies[:5]:
            ap = ltf.add_paragraph()
            ap.text = f"• [{alert['severity']} | {alert['alert_type']}] {alert['summary']}"
            ap.space_before = Pt(9)
            ap.font.size = Pt(10.5)
            ap.font.bold = True
            ap.font.color.rgb = TEXT_RGB

            np_p = ltf.add_paragraph()
            np_p.text = f"  Cause: {alert['root_cause_note']}"
            np_p.space_before = Pt(2)
            np_p.font.size = Pt(9.5)
            np_p.font.color.rgb = SLATE_RGB
    else:
        ap = ltf.add_paragraph()
        ap.text = "All loaded sites operated within SLA (>=90%), cost variance (<=15% MoM), and critical incident (<=2) thresholds."
        ap.space_before = Pt(12)
        ap.font.size = Pt(11.5)
        ap.font.color.rgb = TEXT_RGB

    right_card = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.45), Inches(5.9), Inches(5.3))
    right_card.fill.solid()
    right_card.fill.fore_color.rgb = WHITE_RGB
    right_card.line.color.rgb = BORDER_RGB
    right_card.line.width = Pt(1)

    rtb = s5.shapes.add_textbox(Inches(7.05), Inches(1.65), Inches(5.4), Inches(4.9))
    rtf = rtb.text_frame
    rtf.word_wrap = True
    rp0 = rtf.paragraphs[0]
    rp0.text = "RECOMMENDED ACTIONS FOR NEXT MONTH"
    rp0.font.size = Pt(11)
    rp0.font.bold = True
    rp0.font.color.rgb = TEAL_RGB

    actions: list[str] = []
    seen_actions: set[tuple[str, str]] = set()
    for alert in anomalies:
        key = (alert["site"], alert["alert_type"])
        if key in seen_actions:
            continue
        seen_actions.add(key)
        if alert["alert_type"] == "SLA_BREACH":
            actions.append(
                f"{alert['site']} — SLA Recovery Plan: Deploy contingency HVAC vendor technicians, "
                "track daily preventive-maintenance burn-down, and restore SLA >= 90%."
            )
        elif alert["alert_type"] == "COST_SPIKE":
            actions.append(
                f"{alert['site']} — Energy Efficiency Audit: Complete chiller condenser descaling, "
                "verify kW/TR draw, and tighten after-hours BMS cooling schedules."
            )
        elif alert["alert_type"] == "CRITICAL_INCIDENTS":
            actions.append(
                f"{alert['site']} — P1 Incident Closure: Convene joint IFM engineering triage to close "
                "open critical faults back below the <= 2 threshold."
            )
    actions.append(
        f"APAC Playbook Rollout ({payload['benchmark_site']}): Standardize preventive maintenance cadence "
        f"and cross-trained shift coverage modeled on {payload['benchmark_site']} across regional hubs."
    )

    for act in actions:
        ap = rtf.add_paragraph()
        ap.text = f"•  {act}"
        ap.space_before = Pt(10)
        ap.font.size = Pt(11)
        ap.font.color.rgb = TEXT_RGB

    _add_footer(s5, 5)

    buffer = BytesIO()
    prs.save(buffer)
    return buffer.getvalue()
