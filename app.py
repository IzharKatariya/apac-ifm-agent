"""APAC IFM Business Review & Chat Agent — Executive Streamlit Workspace."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.generate_sample_data import generate_sample_csvs, generate_tokyo_pilot_csv
from src.agent import (
    LLMConfig,
    answer_ops_question,
    generate_escalation_draft,
    generate_executive_brief,
    load_llm_config,
)
from src.analytics import (
    DEFAULT_FX_TO_USD,
    SLA_BREACH_THRESHOLD,
    DataQAResult,
    build_report_payload,
    load_and_validate_csvs,
    verify_brief_numbers,
)
from src.deck_generator import build_executive_deck

NAVY = "#1B2A41"
TEAL = "#2E86AB"
SLATE = "#64748B"
BORDER = "#E2E8F0"
SITE_COLORS = {
    "Bengaluru": "#C0392B",
    "Singapore": "#2E86AB",
    "Sydney": "#1B2A41",
    "Tokyo": "#0F766E",
}

STARTER_QUESTIONS = [
    "Which APAC site had the worst SLA drop in December and why?",
    "Summarize the key risks I should highlight in the Q4 APAC QBR.",
    "Why did Singapore's facilities spend increase last month?",
    "What is the Tokyo site's SLA compliance?",
]

st.set_page_config(
    page_title="APAC IFM Business Review & Chat Agent",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        .block-container {{
            padding-top: 3.2rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid {BORDER};
        }}
        .sidebar-brand {{
            border-bottom: 2px solid {NAVY};
            padding-bottom: 0.7rem;
            margin-bottom: 0.9rem;
        }}
        .sidebar-brand-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {NAVY};
            letter-spacing: -0.01em;
        }}
        .sidebar-brand-sub {{
            font-size: 0.76rem;
            color: {SLATE};
            margin-top: 0.15rem;
        }}
        .hero-banner {{
            background: linear-gradient(135deg, {NAVY} 0%, #243B55 100%);
            border-radius: 10px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            box-shadow: 0 4px 12px rgba(27, 42, 65, 0.12);
        }}
        .hero-title {{
            color: #FFFFFF !important;
            font-size: 1.5rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.25;
        }}
        .hero-sub {{
            color: #CBD5E1 !important;
            font-size: 0.88rem;
            margin: 0.3rem 0 0 0;
        }}
        .pill-row {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}
        .pill {{
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            color: #F8FAFC;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }}
        .pill-ok {{
            background: rgba(16, 185, 129, 0.2);
            border-color: rgba(16, 185, 129, 0.45);
            color: #A7F3D0;
        }}
        .pill-warn {{
            background: rgba(239, 68, 68, 0.25);
            border-color: rgba(239, 68, 68, 0.5);
            color: #FECACA;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            min-height: 142px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            position: relative;
            overflow: hidden;
        }}
        .kpi-accent {{
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: {TEAL};
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {SLATE};
            margin-bottom: 0.4rem;
        }}
        .kpi-value {{
            font-size: 1.72rem;
            font-weight: 700;
            color: {NAVY};
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }}
        .kpi-delta {{
            display: inline-block;
            width: fit-content;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-top: 0.5rem;
            white-space: nowrap;
        }}
        .delta-pos {{ background: #ECFDF5; color: #0F766E; }}
        .delta-neg {{ background: #FEF2F2; color: #B91C1C; }}
        .delta-neutral {{ background: #F1F5F9; color: #475569; }}
        .section-heading {{
            font-size: 0.92rem;
            font-weight: 700;
            color: {NAVY};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin: 1.1rem 0 0.55rem 0;
        }}
        .alert-row {{
            background: #FFFFFF;
            border: 1px solid #FECACA;
            border-left: 4px solid #C0392B;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .alert-badge {{
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 700;
            padding: 0.12rem 0.45rem;
            border-radius: 4px;
            background: #FEE2E2;
            color: #991B1B;
            margin-right: 0.45rem;
            vertical-align: middle;
        }}
        .alert-ok {{
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 4px solid #0F766E;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            color: #065F46;
            font-size: 0.88rem;
        }}
        .qa-card-pass {{
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-radius: 8px;
            padding: 0.7rem 0.85rem;
            font-size: 0.8rem;
            color: #166534;
        }}
        .qa-card-fail {{
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-radius: 8px;
            padding: 0.7rem 0.85rem;
            font-size: 0.8rem;
            color: #991B1B;
        }}
        .brief-surface {{
            background: #FFFFFF;
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.5rem 1.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .gov-card {{
            background: #FFFFFF;
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            height: 100%;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            background: #FFFFFF;
            padding: 0.35rem 0.45rem;
            border-radius: 10px;
            border: 1px solid {BORDER};
            margin-bottom: 1rem;
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}
        .stTabs button[data-baseweb="tab"] {{
            border-radius: 7px !important;
            padding: 0.5rem 1.15rem !important;
            font-weight: 600;
            font-size: 0.86rem;
            color: #475569;
            background: transparent;
            border: none !important;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {NAVY} !important;
            color: #FFFFFF !important;
        }}
        .stTabs [aria-selected="true"] p {{
            color: #FFFFFF !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _resolve_llm_config() -> LLMConfig:
    """Load credentials from environment variables first, falling back to Streamlit Cloud Secrets."""
    cfg = load_llm_config()
    if cfg.is_configured:
        return cfg
    try:
        secrets = st.secrets
        api_key = secrets.get("LLM_API_KEY") or secrets.get("OPENAI_API_KEY") or secrets.get("GROQ_API_KEY")
        base_url = secrets.get("LLM_BASE_URL")
        if not base_url and secrets.get("GROQ_API_KEY") and not secrets.get("OPENAI_API_KEY"):
            base_url = "https://api.groq.com/openai/v1"
        model = secrets.get("LLM_MODEL") or "gpt-4o-mini"
        return LLMConfig(api_key=api_key, base_url=base_url, model=model)
    except Exception:
        return cfg


def _ensure_sample_files() -> tuple[list[Path], Path]:
    """Ensure base APAC CSVs and optional Tokyo pilot CSV exist on disk."""
    data_dir = ROOT_DIR / "data"
    expected = [
        data_dir / "bengaluru_ifm.csv",
        data_dir / "singapore_ifm.csv",
        data_dir / "sydney_ifm.csv",
    ]
    if not all(p.exists() for p in expected):
        expected = generate_sample_csvs(data_dir)
    tokyo_path = data_dir / "extra_sites" / "tokyo_ifm.csv"
    if not tokyo_path.exists():
        tokyo_path = generate_tokyo_pilot_csv(data_dir / "extra_sites")
    return expected, tokyo_path


@st.cache_data(show_spinner=False)
def _load_cached_csv_bundle(
    named_bytes: tuple[tuple[str, bytes], ...],
    fx_items: tuple[tuple[str, float], ...],
) -> tuple[pd.DataFrame, DataQAResult]:
    """Cache deterministic CSV parsing, alias normalization, FX conversion, and Pandas consolidation."""
    buffers: list[BytesIO] = []
    for fname, raw in named_bytes:
        bio = BytesIO(raw)
        bio.name = fname
        buffers.append(bio)
    return load_and_validate_csvs(buffers, fx_rates=dict(fx_items))


def _render_kpi_card(label: str, value: str, delta_text: str, tone: str = "neutral", accent: str = TEAL) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent" style="background:{accent};"></div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta delta-{tone}">{delta_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    llm_config = _resolve_llm_config()
    base_csv_paths, tokyo_pilot_path = _ensure_sample_files()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">GREF APAC IFM Console</div>
                <div class="sidebar-brand-sub">Deterministic Business Review & Grounded Ops AI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### 1. Data Ingestion")
        data_mode = st.radio(
            "Dataset Mode",
            options=["APAC Pilot + Optional Expansion", "Upload Custom CSVs Only"],
            index=0,
            label_visibility="collapsed",
        )

        named_payloads: list[tuple[str, bytes]] = []
        if data_mode == "APAC Pilot + Optional Expansion":
            for p in base_csv_paths:
                named_payloads.append((p.name, p.read_bytes()))
            extra_uploads = st.file_uploader(
                "Add Expansion Site CSVs (Pilot → APAC)",
                type=["csv"],
                accept_multiple_files=True,
                help="Upload additional regional hubs (supports local currencies & regional headers).",
            )
            for uf in extra_uploads or []:
                named_payloads.append((uf.name, uf.getvalue()))

            st.download_button(
                label="Download Sample: tokyo_ifm.csv (JPY)",
                data=tokyo_pilot_path.read_bytes(),
                file_name="tokyo_ifm.csv",
                mime="text/csv",
                width="stretch",
                help="Contains messy regional headers + JPY costs to test auto-normalization & scaling.",
            )
        else:
            custom_uploads = st.file_uploader(
                "Upload Site CSV Files",
                type=["csv"],
                accept_multiple_files=True,
            )
            for uf in custom_uploads or []:
                named_payloads.append((uf.name, uf.getvalue()))

        with st.expander("Multi-Currency FX Rates (→ USD)", expanded=False):
            fx_rates = dict(DEFAULT_FX_TO_USD)
            c1, c2 = st.columns(2)
            with c1:
                fx_rates["JPY"] = st.number_input("JPY→USD", value=DEFAULT_FX_TO_USD["JPY"], format="%.4f", step=0.0005)
                fx_rates["SGD"] = st.number_input("SGD→USD", value=DEFAULT_FX_TO_USD["SGD"], format="%.4f", step=0.01)
            with c2:
                fx_rates["INR"] = st.number_input("INR→USD", value=DEFAULT_FX_TO_USD["INR"], format="%.4f", step=0.0005)
                fx_rates["AUD"] = st.number_input("AUD→USD", value=DEFAULT_FX_TO_USD["AUD"], format="%.4f", step=0.01)

        df, qa = _load_cached_csv_bundle(
            tuple(named_payloads),
            tuple(sorted(fx_rates.items())),
        )

        st.divider()
        st.markdown("##### 2. Reporting Scope")
        if not df.empty:
            report_mode_label = st.radio(
                "Reporting Cadence",
                options=["Monthly (MBR)", "Quarterly (QBR)"],
                index=0,
                horizontal=True,
            )
            report_mode = "MBR" if "MBR" in report_mode_label else "QBR"

            available_months = df.sort_values("period_key")["month_label"].drop_duplicates().tolist()
            selected_month = available_months[-1]
            if report_mode == "MBR":
                selected_month = st.selectbox(
                    "MBR Target Month",
                    options=available_months,
                    index=len(available_months) - 1,
                )

            site_options = ["All APAC"] + sorted(df["site"].unique().tolist())
            selected_site = st.selectbox("Site Filter", options=site_options, index=0)
        else:
            report_mode = "MBR"
            selected_month = None
            selected_site = "All APAC"

        st.divider()
        st.markdown("##### 3. Data QA & Normalization")
        if qa.passed:
            norm_html = ""
            if qa.normalizations:
                norm_items = "<br/>".join(f"• {n}" for n in qa.normalizations)
                norm_html = f"<hr style='margin:0.45rem 0;border-color:#BBF7D0;'/><strong>Auto-Normalized:</strong><br/>{norm_items}"
            st.markdown(
                f"""
                <div class="qa-card-pass">
                    <strong>✓ Schema & Range Checks Passed</strong><br/>
                    Files: {qa.files_loaded} &nbsp;|&nbsp; Rows: {qa.total_rows}<br/>
                    Sites: {', '.join(qa.sites)}
                    {norm_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            issues_html = "<br/>".join(f"• {i}" for i in qa.issues[:4])
            st.markdown(
                f"""
                <div class="qa-card-fail">
                    <strong>✕ QA Issues Flagged</strong><br/>
                    Rows Loaded: {qa.total_rows}<br/>
                    {issues_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    engine_pill = f"LLM: {llm_config.model}" if llm_config.is_configured else "Engine: Deterministic Offline"
    qa_pill_cls = "pill-ok" if qa.passed else "pill-warn"
    qa_pill_txt = f"QA Passed • {qa.total_rows} Rows" if qa.passed else "QA Action Needed"
    scope_pill = f"{report_mode} • {selected_site}" if not df.empty else "Awaiting Data"

    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <div class="hero-title">APAC IFM Business Review &amp; Ops Agent</div>
                <p class="hero-sub">Global Real Estate & Facilities (GREF) — 100% Deterministic Pandas Analytics + Grounded AI Synthesis</p>
            </div>
            <div class="pill-row">
                <span class="pill">{scope_pill}</span>
                <span class="pill {qa_pill_cls}">{qa_pill_txt}</span>
                <span class="pill">{engine_pill}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df.empty:
        st.warning("Upload one or more valid APAC IFM CSV files in the sidebar to initialize the workspace.")
        return

    payload = build_report_payload(
        df=df,
        mode=report_mode,
        selected_site=selected_site,
        target_month_label=selected_month,
    )
    trend_df = (df if selected_site == "All APAC" else df[df["site"] == selected_site]).sort_values(
        ["period_key", "site"]
    )

    tab_dash, tab_studio, tab_chat, tab_gov = st.tabs(
        [
            "Executive Dashboard",
            "Report & Deck Studio",
            "GREF Ops Chat Agent",
            "Architecture, Governance & ROI",
        ]
    )

    with tab_dash:
        kpis = payload["kpis"]
        mom = payload["mom_comparison"]
        comp_lbl = mom.get("comparison_label", "Baseline")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            if mom.get("available"):
                wo_d, wo_pct = mom["work_orders_closed_delta"], mom["work_orders_closed_delta_pct"]
                _render_kpi_card(
                    "Work Orders Closed",
                    f"{kpis['total_work_orders_closed']:,}",
                    f"{wo_d:+,} ({wo_pct:+.1f}%) MoM",
                    "pos" if wo_d >= 0 else "neg",
                    NAVY,
                )
            else:
                _render_kpi_card(
                    "Work Orders Closed",
                    f"{kpis['total_work_orders_closed']:,}",
                    f"Closure Rate: {kpis['closure_rate_pct']:.1f}%",
                    "neutral",
                    NAVY,
                )

        with k2:
            sla_accent = "#C0392B" if kpis["avg_sla_compliance_pct"] < SLA_BREACH_THRESHOLD else TEAL
            if mom.get("available"):
                sla_d = mom["sla_delta_pp"]
                _render_kpi_card(
                    "Avg SLA Compliance",
                    f"{kpis['avg_sla_compliance_pct']:.2f}%",
                    f"{sla_d:+.2f} pp MoM",
                    "pos" if sla_d >= 0 else "neg",
                    sla_accent,
                )
            else:
                _render_kpi_card(
                    "Avg SLA Compliance",
                    f"{kpis['avg_sla_compliance_pct']:.2f}%",
                    f"Target Floor >= {SLA_BREACH_THRESHOLD:.0f}%",
                    "neutral",
                    sla_accent,
                )

        with k3:
            if mom.get("available"):
                sp_d, sp_pct = mom["total_spend_delta_usd"], mom["total_spend_delta_pct"]
                _render_kpi_card(
                    "Total Facilities Spend",
                    f"${kpis['total_facilities_spend_usd']:,.0f}",
                    f"{'+' if sp_d >= 0 else '-'}${abs(sp_d):,.0f} ({sp_pct:+.1f}%) MoM",
                    "neg" if sp_pct > 10 else ("pos" if sp_pct <= 0 else "neutral"),
                    TEAL,
                )
            else:
                _render_kpi_card(
                    "Total Facilities Spend",
                    f"${kpis['total_facilities_spend_usd']:,.0f}",
                    f"HVAC Energy: ${kpis['total_hvac_energy_cost_usd']:,.0f}",
                    "neutral",
                    TEAL,
                )

        with k4:
            inc_accent = "#C0392B" if kpis["open_critical_incidents"] > 2 else "#0F766E"
            if mom.get("available"):
                inc_d = mom["open_critical_incidents_delta"]
                suffix = f" | Q4: {kpis['cumulative_critical_incidents']}" if report_mode == "QBR" else ""
                _render_kpi_card(
                    "Open Critical Incidents",
                    f"{kpis['open_critical_incidents']}",
                    f"{inc_d:+d} MoM{suffix}",
                    "neg" if inc_d > 0 else "pos",
                    inc_accent,
                )
            else:
                _render_kpi_card(
                    "Open Critical Incidents",
                    f"{kpis['open_critical_incidents']}",
                    "Threshold <= 2 per site",
                    "neutral",
                    inc_accent,
                )

        st.markdown('<div class="section-heading">Automated Anomaly & Risk Alerts</div>', unsafe_allow_html=True)
        if payload["anomalies"]:
            for idx, alert in enumerate(payload["anomalies"]):
                a_col, btn_col = st.columns([5, 1.35], vertical_alignment="center")
                with a_col:
                    st.markdown(
                        f"""
                        <div class="alert-row">
                            <span class="alert-badge">{alert['severity']} • {alert['alert_type']}</span>
                            <strong>{alert['summary']}</strong><br/>
                            <span style="font-size:0.82rem; color:{SLATE};">
                                <strong>Verified Root Cause:</strong> {alert['root_cause_note']}
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with btn_col:
                    if st.button("Draft Escalation", key=f"esc_btn_{idx}_{alert['site']}_{alert['alert_type']}", width="stretch"):
                        st.session_state["active_escalation_draft"] = generate_escalation_draft(
                            alert=alert, reporting_period=payload["reporting_period"]
                        )

            if st.session_state.get("active_escalation_draft"):
                with st.expander("Ready-to-Send Teams / Email Escalation Draft", expanded=True):
                    st.code(st.session_state["active_escalation_draft"], language="text")
                    if st.button("Dismiss Draft", key="dismiss_esc"):
                        st.session_state["active_escalation_draft"] = None
                        st.rerun()
        else:
            st.markdown(
                f"""
                <div class="alert-ok">
                    <strong>✓ Portfolio Within Thresholds:</strong> Zero SLA breaches (&lt;90%),
                    MoM cost spikes (&gt;15%), or critical incident exceedances (&gt;2) for
                    <strong>{payload['scope_site']}</strong> in <strong>{payload['reporting_period']}</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-heading">Regional Performance Analytics</div>', unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            with st.container(border=True):
                fig_sla = px.line(
                    trend_df,
                    x="month_label",
                    y="sla_compliance_pct",
                    color="site",
                    markers=True,
                    color_discrete_map=SITE_COLORS,
                    labels={"month_label": "", "sla_compliance_pct": "SLA Compliance (%)", "site": "Site"},
                    title="SLA Compliance (%) by Site Over Time",
                )
                fig_sla.update_traces(line=dict(width=2.6), marker=dict(size=8))
                fig_sla.add_hline(
                    y=SLA_BREACH_THRESHOLD,
                    line_dash="dash",
                    line_color="#C0392B",
                    annotation_text="90% SLA Floor",
                    annotation_position="bottom right",
                )
                fig_sla.update_layout(
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    yaxis_range=[78, 101],
                    yaxis=dict(gridcolor="#F1F5F9"),
                    margin=dict(l=12, r=12, t=42, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5, title_text=""),
                )
                st.plotly_chart(fig_sla, width="stretch", config={"displayModeBar": False})

        with ch2:
            with st.container(border=True):
                fig_spend = go.Figure()
                for site_name in sorted(trend_df["site"].unique()):
                    s_sub = trend_df[trend_df["site"] == site_name]
                    fig_spend.add_trace(
                        go.Bar(
                            name=site_name,
                            x=s_sub["month_label"],
                            y=s_sub["total_facilities_spend_usd"],
                            marker_color=SITE_COLORS.get(site_name, TEAL),
                            hovertemplate=f"<b>{site_name}</b><br>%{{x}}<br>Total Spend: $%{{y:,.0f}}<extra></extra>",
                        )
                    )
                fig_spend.update_layout(
                    barmode="group",
                    title="Monthly Facilities Spend (USD) by Site",
                    yaxis_title="Total Spend (USD)",
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    yaxis=dict(gridcolor="#F1F5F9"),
                    margin=dict(l=12, r=12, t=42, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5, title_text=""),
                )
                st.plotly_chart(fig_spend, width="stretch", config={"displayModeBar": False})

        st.markdown('<div class="section-heading">Consolidated Site Performance Table</div>', unsafe_allow_html=True)
        table_df = trend_df.copy()
        if report_mode == "MBR" and selected_month:
            table_df = table_df[table_df["month_label"] == selected_month]

        display_cols = [
            "site",
            "month_label",
            "source_currency",
            "work_orders_opened",
            "work_orders_closed",
            "sla_compliance_pct",
            "sla_mom_delta_pp",
            "hvac_energy_cost_usd",
            "hvac_cost_mom_pct",
            "vendor_maintenance_cost_usd",
            "total_facilities_spend_usd",
            "open_critical_incidents",
            "incident_root_cause_note",
        ]
        renamed = table_df[display_cols].rename(
            columns={
                "site": "Site",
                "month_label": "Month",
                "source_currency": "Src FX",
                "work_orders_opened": "WO Opened",
                "work_orders_closed": "WO Closed",
                "sla_compliance_pct": "SLA %",
                "sla_mom_delta_pp": "SLA MoM",
                "hvac_energy_cost_usd": "HVAC ($)",
                "hvac_cost_mom_pct": "HVAC MoM",
                "vendor_maintenance_cost_usd": "Vendor ($)",
                "total_facilities_spend_usd": "Total Spend ($)",
                "open_critical_incidents": "P1 Inc.",
                "incident_root_cause_note": "Root Cause Note",
            }
        )
        with st.container(border=True):
            st.dataframe(
                renamed,
                width="stretch",
                hide_index=True,
                column_config={
                    "SLA %": st.column_config.ProgressColumn(
                        "SLA %", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                    "SLA MoM": st.column_config.NumberColumn(format="%+.1f pp"),
                    "HVAC ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "HVAC MoM": st.column_config.NumberColumn(format="%+.1f%%"),
                    "Vendor ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Total Spend ($)": st.column_config.NumberColumn(format="$%,.0f"),
                },
            )

    with tab_studio:
        brief_key = f"{report_mode}|{payload['scope_site']}|{payload['active_month']}|{qa.total_rows}|{','.join(qa.sites)}"
        if st.session_state.get("brief_cache_key") != brief_key:
            st.session_state["generated_brief"] = None
            st.session_state["brief_engine"] = None

        slug = f"apac_ifm_{report_mode.lower()}_{payload['scope_site'].lower().replace(' ', '_')}"
        pptx_bytes = build_executive_deck(payload, trend_df)

        with st.container(border=True):
            c_info, c_gen, c_pptx, c_md = st.columns([2.2, 1.2, 1.3, 1.1], vertical_alignment="center")
            with c_info:
                st.markdown(f"**{report_mode} Executive Deliverables** — {payload['scope_site']}")
                st.caption(payload["reporting_period"])
            with c_gen:
                if st.button(f"Generate {report_mode} Brief", type="primary", width="stretch"):
                    with st.spinner("Synthesizing brief from verified Pandas tables..."):
                        brief_md, engine_used = generate_executive_brief(payload, llm_config)
                        st.session_state["generated_brief"] = brief_md
                        st.session_state["brief_engine"] = engine_used
                        st.session_state["brief_cache_key"] = brief_key
            with c_pptx:
                st.download_button(
                    label="Download Deck (.pptx)",
                    data=pptx_bytes,
                    file_name=f"{slug}_deck.pptx",
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    width="stretch",
                )
            with c_md:
                brief_ready = st.session_state.get("generated_brief")
                st.download_button(
                    label="Download Brief (.md)",
                    data=brief_ready or "Generate the brief first.",
                    file_name=f"{slug}_brief.md",
                    mime="text/markdown",
                    disabled=not bool(brief_ready),
                    width="stretch",
                )

        brief_md = st.session_state.get("generated_brief")
        if brief_md:
            left_doc, right_audit = st.columns([2.1, 1.0], gap="large")
            with left_doc:
                st.caption(f"Synthesis Engine: **{st.session_state.get('brief_engine')}**")
                st.markdown(f'<div class="brief-surface">\n\n{brief_md}\n\n</div>', unsafe_allow_html=True)

            with right_audit:
                with st.container(border=True):
                    st.markdown("##### Deterministic Verification Audit")
                    ver = verify_brief_numbers(brief_md, payload)
                    if ver.passed:
                        st.success(
                            f"✓ Passed: {ver.matched_count}/{ver.total_numbers_checked} figures reconciled "
                            "against Pandas ground truth (0 unverified)."
                        )
                    else:
                        st.error(
                            f"✕ Flagged {len(ver.unverified_figures)} unverified figure(s): "
                            f"{', '.join(ver.unverified_figures)}"
                        )
                    st.dataframe(
                        pd.DataFrame(ver.reconciliation_rows),
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(
                        "The 5-slide PowerPoint deck above embeds native editable charts directly from Pandas—zero "
                        "LLM math is permitted in either deliverable."
                    )
        else:
            st.info(
                f"Click **Generate {report_mode} Brief** to compile an audited narrative brief, or click "
                "**Download Deck (.pptx)** immediately to export a 5-slide boardroom PowerPoint presentation."
            )

    with tab_chat:
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        hdr_l, hdr_r = st.columns([4, 1], vertical_alignment="center")
        with hdr_l:
            st.markdown(
                "Ask operational questions across loaded APAC hubs. Every figure is pulled via deterministic "
                "Python lookups, cited by site & month, and auditable below."
            )
        with hdr_r:
            if st.session_state["chat_history"] and st.button("Clear Chat", width="stretch"):
                st.session_state["chat_history"] = []
                st.rerun()

        st.markdown('<div class="section-heading">Starter Questions</div>', unsafe_allow_html=True)
        q_cols = st.columns(2)
        for idx, q_text in enumerate(STARTER_QUESTIONS):
            with q_cols[idx % 2]:
                if st.button(q_text, key=f"starter_{idx}", width="stretch"):
                    st.session_state["pending_question"] = q_text

        st.divider()

        for msg_idx, msg in enumerate(st.session_state["chat_history"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "context" in msg:
                    st.caption(f"Engine: {msg.get('engine', 'Deterministic')}")
                    missing_site = msg["context"].get("missing_site_requested")
                    if missing_site:
                        with st.expander(f"Draft Missing-Data Escalation to {missing_site} Site Lead"):
                            st.code(
                                generate_escalation_draft(
                                    missing_site=missing_site,
                                    reporting_period=payload["reporting_period"],
                                ),
                                language="text",
                            )
                    with st.expander("Verified Data Context Used"):
                        st.json(msg["context"])

        user_input = st.chat_input("Ask about APAC SLA trends, HVAC spend spikes, QBR risks, or a specific site...")
        active_question = st.session_state.pop("pending_question", None) or user_input

        if active_question:
            st.session_state["chat_history"].append({"role": "user", "content": active_question})
            with st.chat_message("user"):
                st.markdown(active_question)

            with st.chat_message("assistant"):
                with st.spinner("Running deterministic lookup & grounded synthesis..."):
                    answer, verified_ctx, engine_label = answer_ops_question(active_question, df, llm_config)
                st.markdown(answer)
                st.caption(f"Engine: {engine_label}")
                if verified_ctx.get("missing_site_requested"):
                    m_site = verified_ctx["missing_site_requested"]
                    with st.expander(f"Draft Missing-Data Escalation to {m_site} Site Lead"):
                        st.code(
                            generate_escalation_draft(
                                missing_site=m_site,
                                reporting_period=payload["reporting_period"],
                            ),
                            language="text",
                        )
                with st.expander("Verified Data Context Used"):
                    st.json(verified_ctx)

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": answer,
                    "context": verified_ctx,
                    "engine": engine_label,
                }
            )

    with tab_gov:
        st.markdown('<div class="section-heading">APAC Automation ROI Estimator</div>', unsafe_allow_html=True)
        with st.container(border=True):
            s1, s2, s3 = st.columns(3)
            with s1:
                num_sites = st.slider("APAC Hubs Onboarded", min_value=1, max_value=40, value=12)
            with s2:
                hrs_per_site = st.slider("Manual MBR Consolidation (hrs/site/mo)", min_value=0.5, max_value=4.0, value=1.5, step=0.25)
            with s3:
                qbr_deck_hrs = st.slider("Manual QBR Deck Prep (hrs/quarter)", min_value=2.0, max_value=24.0, value=8.0, step=1.0)

            monthly_hrs_saved = round(num_sites * hrs_per_site * 0.85, 1)
            annual_hrs_saved = round((monthly_hrs_saved * 12) + (qbr_deck_hrs * 0.80 * 4), 1)
            fte_weeks = round(annual_hrs_saved / 40.0, 1)

            r1, r2, r3 = st.columns(3)
            with r1:
                _render_kpi_card("Monthly Hours Saved (MBR)", f"{monthly_hrs_saved:,.1f} hrs", "Assuming 85% consolidation automation", "pos", TEAL)
            with r2:
                _render_kpi_card("Annual Hours Saved (MBR + QBR)", f"{annual_hrs_saved:,.1f} hrs", f"Across {num_sites} APAC hubs", "pos", NAVY)
            with r3:
                _render_kpi_card("Analyst Capacity Reclaimed", f"{fte_weeks:,.1f} wks/yr", "Redirected to vendor & energy optimization", "neutral", "#0F766E")

        st.markdown('<div class="section-heading">Enterprise Architecture & AI Governance</div>', unsafe_allow_html=True)
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                <div class="gov-card">
                    <strong>1. Deterministic Math Boundary</strong>
                    <p style="font-size:0.85rem;color:#475569;margin-top:0.5rem;">
                        All aggregations, MoM deltas, FX conversions, QBR rollups, and SLA/cost anomaly flags run strictly
                        in Python/Pandas—never inside an LLM prompt. Post-generation regex audits reconcile every cited figure.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="gov-card">
                    <strong>2. Grounded Guardrails & Escalation</strong>
                    <p style="font-size:0.85rem;color:#475569;margin-top:0.5rem;">
                        Enforces <code>temperature=0.1</code>, verified JSON-only tool context, and deterministic
                        missing-site refusal. Out-of-scope queries trigger structured regional site-lead escalation notes.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                """
                <div class="gov-card">
                    <strong>3. Production Client Ecosystem Path</strong>
                    <p style="font-size:0.85rem;color:#475569;margin-top:0.5rem;">
                        Swap CSV uploads for scheduled CMMS (Corrigo/Maximo) + BMS energy connectors, route OpenAI-compatible
                        SDK calls through the client's private AI gateway (JLL Falcon / Azure OpenAI / Vertex AI), and enforce SSO RBAC.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
