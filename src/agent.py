"""Grounded GREF Ops Chat Agent, Executive Brief Generator, and Escalation Note Drafter."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any

from dotenv import load_dotenv
import pandas as pd

from src.analytics import build_report_payload, detect_anomalies, verify_brief_numbers

load_dotenv()

KNOWN_EXTERNAL_LOCATIONS: set[str] = {
    "tokyo",
    "hong kong",
    "shanghai",
    "beijing",
    "seoul",
    "manila",
    "mumbai",
    "hyderabad",
    "pune",
    "chennai",
    "delhi",
    "gurugram",
    "melbourne",
    "brisbane",
    "auckland",
    "kuala lumpur",
    "jakarta",
    "bangkok",
    "taipei",
    "ho chi minh",
    "osaka",
    "london",
    "new york",
    "dubai",
}

BRIEF_SYSTEM_PROMPT = """You are a Senior Global Real Estate & Facilities (GREF) Operations Analyst supporting an APAC Integrated Facilities Management (IFM) leadership team.

STRICT GROUNDING RULES:
1. Use ONLY the verified Python/Pandas JSON metrics, anomaly alerts, and root-cause notes provided in the user message.
2. NEVER invent numbers, sites, months, percentages, or explanations not explicitly present in the provided JSON.
3. NEVER perform your own math or re-sum raw figures—report the exact pre-computed figures verbatim.
4. Cite exact site names and months (e.g., "Bengaluru, Dec 2026") for every numeric figure mentioned.
5. Structure the executive brief with these exact 4 Markdown headings:
   ## 1. Executive Summary
   ## 2. Site-by-Site Performance
   ## 3. Key Risks & Root Causes
   ## 4. Recommended Actions for Next Month
6. Keep prose crisp, executive-ready, and focused on operational decisions.
7.Do not infer causal links between metrics unless the root-cause note explicitly states that relationship."""

CHAT_SYSTEM_PROMPT = """You are the APAC GREF Ops Chat Agent for an Integrated Facilities Management (IFM) account team.

STRICT GROUNDING RULES:
1. Answer ONLY using the verified pre-computed Python/Pandas JSON context provided.
2. NEVER hallucinate, extrapolate, or estimate metrics, sites, or dates not in the context.
3. Cite the exact site name, month, and verified figures for every quantitative claim.
4. If the user asks about a site, time period, or metric missing from the dataset, explicitly state that the data is unavailable in the loaded APAC IFM CSVs and recommend escalating to the regional site lead or GREF account team.
5. Keep responses concise, structured with bullet points where helpful, and immediately actionable for an account manager.
6. Cite sites and months in plain business language (e.g., "Bengaluru, Dec 2026")—never expose internal JSON field names like `verified_site_records` or `sla_mom_delta_pp`."""

@dataclass
class LLMConfig:
    """Configuration for any OpenAI-compatible inference endpoint (OpenAI, Groq, Azure, etc.)."""

    api_key: str | None
    base_url: str | None
    model: str

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip() and not self.api_key.startswith("your_"))


def load_llm_config() -> LLMConfig:
    """Read LLM credentials from environment variables or Streamlit secrets."""
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
    base_url = os.getenv("LLM_BASE_URL") or None
    if not base_url and os.getenv("GROQ_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        base_url = "https://api.groq.com/openai/v1"
    model = os.getenv("LLM_MODEL") or "gpt-4o-mini"
    return LLMConfig(api_key=api_key, base_url=base_url, model=model)


def _call_openai_compatible(
    system_prompt: str,
    user_prompt: str,
    config: LLMConfig,
) -> str:
    """Invoke an OpenAI-compatible Chat Completions endpoint at temperature=0.1."""
    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": config.api_key}
    if config.base_url:
        client_kwargs["base_url"] = config.base_url

    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=config.model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("LLM returned an empty response.")
    return content.strip()


def _detect_missing_site(question: str, available_sites: list[str]) -> str | None:
    """Deterministically detect if the user asks about a site absent from loaded CSVs."""
    q_lower = question.lower()
    available_lower = {s.lower() for s in available_sites}

    for loc in sorted(KNOWN_EXTERNAL_LOCATIONS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(loc)}\b", q_lower) and loc not in available_lower:
            return loc.title()

    pattern = re.search(r"\b(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:site|campus|office)\b", question)
    if pattern:
        candidate = pattern.group(1).strip()
        stop_words = {"APAC", "Benchmark", "Worst", "Best", "Single", "Each", "Every", "Regional"}
        if candidate not in stop_words and candidate.lower() not in available_lower:
            return candidate

    return None


def retrieve_verified_context(question: str, df: pd.DataFrame) -> dict[str, Any]:
    """Deterministic lookup tool extracting only verified pre-computed summaries relevant to the query."""
    available_sites = sorted(df["site"].unique().tolist())
    missing_site = _detect_missing_site(question, available_sites)

    q_lower = question.lower()
    matched_sites = [s for s in available_sites if s.lower() in q_lower]

    qbr_payload = build_report_payload(df, mode="QBR", selected_site="All APAC")
    latest_month_label = qbr_payload["active_month"]
    latest_mbr_payload = build_report_payload(
        df, mode="MBR", selected_site="All APAC", target_month_label=latest_month_label
    )

    target_sites = matched_sites if matched_sites else available_sites
    filtered_df = df[df["site"].isin(target_sites)].sort_values(["site", "period_key"])

    monthly_site_records: list[dict[str, Any]] = []
    for row in filtered_df.itertuples(index=False):
        rec: dict[str, Any] = {
            "site": str(row.site),
            "month": str(row.month_label),
            "work_orders_opened": int(row.work_orders_opened),
            "work_orders_closed": int(row.work_orders_closed),
            "sla_compliance_pct": round(float(row.sla_compliance_pct), 2),
            "hvac_energy_cost_usd": round(float(row.hvac_energy_cost_usd), 2),
            "vendor_maintenance_cost_usd": round(float(row.vendor_maintenance_cost_usd), 2),
            "total_facilities_spend_usd": round(float(row.total_facilities_spend_usd), 2),
            "open_critical_incidents": int(row.open_critical_incidents),
            "incident_root_cause_note": str(row.incident_root_cause_note),
        }
        if pd.notna(row.sla_mom_delta_pp):
            rec["sla_mom_delta_pp"] = round(float(row.sla_mom_delta_pp), 2)
        if pd.notna(row.hvac_cost_mom_pct):
            rec["hvac_cost_mom_pct"] = round(float(row.hvac_cost_mom_pct), 2)
        if pd.notna(row.total_spend_mom_pct):
            rec["total_spend_mom_pct"] = round(float(row.total_spend_mom_pct), 2)
        monthly_site_records.append(rec)

    anomalies = [a for a in detect_anomalies(df) if a["site"] in target_sites]

    return {
        "available_sites": available_sites,
        "available_months": qbr_payload["available_months"],
        "latest_month": latest_month_label,
        "missing_site_requested": missing_site,
        "matched_sites": target_sites,
        "latest_mbr_kpis": latest_mbr_payload["kpis"],
        "latest_mbr_mom": latest_mbr_payload["mom_comparison"],
        "qbr_kpis": qbr_payload["kpis"],
        "benchmark_site": qbr_payload["benchmark_site"],
        "anomalies": anomalies,
        "verified_site_records": monthly_site_records,
    }


def _deterministic_brief(payload: dict[str, Any]) -> str:
    """Generate a complete, audit-ready MBR/QBR brief strictly from Pandas-computed numbers."""
    kpis = payload["kpis"]
    mom = payload["mom_comparison"]
    anomalies = payload["anomalies"]
    sites = payload["site_summaries"]
    mode = payload["report_mode"]
    period = payload["reporting_period"]
    active_month = payload["active_month"]

    mom_clause = ""
    if mom.get("available"):
        sla_sign = "+" if mom["sla_delta_pp"] > 0 else ""
        spend_sign = "+" if mom["total_spend_delta_pct"] > 0 else ""
        mom_clause = (
            f" Month-over-month ({mom['comparison_label']}), portfolio SLA moved "
            f"{sla_sign}{mom['sla_delta_pp']:.2f} pp and total facilities spend shifted "
            f"{spend_sign}{mom['total_spend_delta_pct']:.2f}%."
        )

    exec_summary = (
        f"For **{period}** across **{payload['scope_site']}**, IFM operations closed "
        f"**{kpis['total_work_orders_closed']:,}** of **{kpis['total_work_orders_opened']:,}** "
        f"work orders ({kpis['closure_rate_pct']:.2f}% closure rate) with an average SLA compliance of "
        f"**{kpis['avg_sla_compliance_pct']:.2f}%**, total facilities spend of "
        f"**${kpis['total_facilities_spend_usd']:,.0f}** "
        f"(HVAC energy: **${kpis['total_hvac_energy_cost_usd']:,.0f}**; vendor maintenance: "
        f"**${kpis['total_vendor_maintenance_cost_usd']:,.0f}**), and "
        f"**{kpis['open_critical_incidents']}** open critical incidents as of **{active_month}**."
        f"{mom_clause} **{payload['benchmark_site']}** served as the operational benchmark."
    )

    site_lines: list[str] = []
    for s in sites:
        mom_bits: list[str] = []
        if "latest_sla_mom_delta_pp" in s:
            sign = "+" if s["latest_sla_mom_delta_pp"] > 0 else ""
            mom_bits.append(f"SLA MoM: {sign}{s['latest_sla_mom_delta_pp']:.1f} pp")
        if "latest_hvac_cost_mom_pct" in s:
            sign = "+" if s["latest_hvac_cost_mom_pct"] > 0 else ""
            mom_bits.append(f"HVAC Energy MoM: {sign}{s['latest_hvac_cost_mom_pct']:.1f}%")
        mom_str = f" ({'; '.join(mom_bits)})" if mom_bits else ""

        if mode == "MBR":
            site_lines.append(
                f"- **{s['site']} ({s['latest_month']}):** Closed **{s['work_orders_closed']:,}** work orders | "
                f"SLA: **{s['latest_sla_compliance_pct']:.1f}%** | Total Spend: **${s['total_facilities_spend_usd']:,.0f}** "
                f"(HVAC: **${s['hvac_energy_cost_usd']:,.0f}**) | Open Critical Incidents: **{s['open_critical_incidents']}**"
                f"{mom_str}."
            )
        else:
            site_lines.append(
                f"- **{s['site']} ({s['months_covered'][0]} - {s['months_covered'][-1]}):** Closed "
                f"**{s['work_orders_closed']:,}** work orders | Avg SLA: **{s['avg_sla_compliance_pct']:.2f}%** "
                f"(Latest {s['latest_month']}: **{s['latest_sla_compliance_pct']:.1f}%**) | "
                f"Total Spend: **${s['total_facilities_spend_usd']:,.0f}** (Latest {s['latest_month']} HVAC: "
                f"**${s['latest_hvac_energy_cost_usd']:,.0f}**) | Open Critical Incidents ({s['latest_month']}): "
                f"**{s['open_critical_incidents']}**{mom_str}."
            )

    if anomalies:
        risk_lines = [
            f"- **[{a['severity']} | {a['alert_type']}] {a['summary']}** Root cause: {a['root_cause_note']}"
            for a in anomalies
        ]
    else:
        risk_lines = [
            f"- No threshold breaches detected for **{payload['scope_site']}** during **{period}** "
            f"(all sites maintained SLA >= {payload['thresholds']['sla_breach_pct']:.0f}%, "
            f"cost growth <= {payload['thresholds']['cost_spike_mom_pct']:.0f}% MoM, and "
            f"open critical incidents <= {payload['thresholds']['critical_incidents_max']})."
        ]

    action_lines: list[str] = []
    alert_types = {(a["site"], a["alert_type"]) for a in anomalies}
    for site_name, alert_type in sorted(alert_types):
        if alert_type == "SLA_BREACH":
            action_lines.append(
                f"- **{site_name} (SLA Recovery):** Activate contingency vendor staffing to close unfilled HVAC "
                f"technician roles, establish a daily preventive-maintenance backlog burn-down tracker, and return "
                f"SLA compliance above the {payload['thresholds']['sla_breach_pct']:.0f}% contract floor."
            )
        elif alert_type == "COST_SPIKE":
            action_lines.append(
                f"- **{site_name} (Energy Optimization):** Complete chiller plant heat-exchanger descaling and "
                f"kW/TR efficiency audit, and tighten after-hours BMS cooling schedules to bring monthly spend "
                f"variance back within {payload['thresholds']['cost_spike_mom_pct']:.0f}% MoM."
            )
        elif alert_type == "CRITICAL_INCIDENTS":
            action_lines.append(
                f"- **{site_name} (Incident Escalation):** Conduct joint root-cause review with regional IFM "
                f"engineering leads to resolve open critical faults and bring count back to <= "
                f"{payload['thresholds']['critical_incidents_max']}."
            )

    action_lines.append(
        f"- **APAC Best-Practice Transfer ({payload['benchmark_site']}):** Replicate {payload['benchmark_site']}'s "
        f"preventive maintenance scheduling and cross-trained technician coverage across high-variance APAC hubs."
    )

    return "\n\n".join(
        [
            "## 1. Executive Summary",
            exec_summary,
            "## 2. Site-by-Site Performance",
            "\n".join(site_lines),
            "## 3. Key Risks & Root Causes",
            "\n".join(risk_lines),
            "## 4. Recommended Actions for Next Month",
            "\n".join(action_lines),
        ]
    )


def generate_executive_brief(
    payload: dict[str, Any],
    config: LLMConfig | None = None,
) -> tuple[str, str]:
    """Generate an MBR/QBR executive brief with self-healing numeric verification."""
    cfg = config or load_llm_config()
    if not cfg.is_configured:
        return _deterministic_brief(payload), "Deterministic Template Engine (No API Key)"

    verified_json = json.dumps(payload, indent=2)
    user_prompt = (
        f"Generate a polished {payload['report_mode']} Executive Brief for {payload['scope_site']} "
        f"covering {payload['reporting_period']}.\n\n"
        f"VERIFIED PANDAS JSON DATA:\n{verified_json}"
    )
    try:
        brief = _call_openai_compatible(BRIEF_SYSTEM_PROMPT, user_prompt, cfg)
        audit = verify_brief_numbers(brief, payload)
        if audit.passed:
            return brief, f"Grounded LLM ({cfg.model}, temp=0.1)"

        repair_prompt = (
            f"Your previous draft failed deterministic numeric verification due to unverified figure(s): "
            f"{', '.join(audit.unverified_figures)}.\n"
            "Rewrite the full brief using ONLY exact numeric values present in the verified Pandas JSON below. "
            "Do not calculate or approximate any deltas yourself.\n\n"
            f"VERIFIED PANDAS JSON DATA:\n{verified_json}"
        )
        repaired_brief = _call_openai_compatible(BRIEF_SYSTEM_PROMPT, repair_prompt, cfg)
        repaired_audit = verify_brief_numbers(repaired_brief, payload)
        if repaired_audit.passed:
            return repaired_brief, f"Grounded LLM ({cfg.model}, auto-corrected by Pandas audit)"

        return (
            _deterministic_brief(payload),
            f"Deterministic Fallback (blocked unverified LLM figures: {', '.join(repaired_audit.unverified_figures)})",
        )
    except Exception as exc:
        fallback = _deterministic_brief(payload)
        return fallback, f"Deterministic Fallback (LLM call failed: {exc.__class__.__name__})"

def generate_escalation_draft(
    alert: dict[str, Any] | None = None,
    missing_site: str | None = None,
    reporting_period: str = "Current Period",
) -> str:
    """Create a ready-to-send Teams/Email escalation note grounded in verified variance data."""
    if missing_site:
        return (
            f"Subject: [ACTION REQUIRED] Missing APAC IFM Reporting Feed — {missing_site} | {reporting_period}\n"
            f"To: Regional IFM Site Lead ({missing_site}) | CC: APAC GREF Account Director\n\n"
            f"Hi {missing_site} Operations Team,\n\n"
            f"During our {reporting_period} APAC IFM consolidation, we noted that {missing_site} operational data "
            "is not currently onboarded in the consolidated reporting feed.\n\n"
            "Requested Action:\n"
            f"1. Confirm whether {missing_site} monthly work-order, SLA, and HVAC/vendor spend exports are available.\n"
            "2. Submit the site CSV (local currency supported—auto-normalized to USD) by EOD Friday for inclusion "
            "in the upcoming APAC Business Review.\n\n"
            "Best regards,\n"
            "APAC GREF Operations & AI Automation Team"
        )

    if not alert:
        return "No active alert provided for escalation."

    site = alert["site"]
    month = alert["month_label"]
    alert_type = alert["alert_type"]
    severity = alert["severity"]

    action_map = {
        "SLA_BREACH": (
            "Provide a 14-day staffing & preventive-maintenance backlog burn-down plan restoring SLA >= 90%."
        ),
        "COST_SPIKE": (
            "Share chiller kW/TR diagnostic findings, descaling completion date, and revised BMS cooling schedule."
        ),
        "CRITICAL_INCIDENTS": (
            "Confirm engineering owner, containment status, and target closure ETA for each open critical fault."
        ),
    }
    requested_step = action_map.get(alert_type, "Confirm corrective action plan and target resolution date.")

    return (
        f"Subject: [{severity} ESCALATION | {alert_type}] {site} IFM Variance — {month}\n"
        f"To: {site} Regional IFM Facility Manager | CC: APAC GREF Account Lead\n\n"
        f"Hi {site} Team,\n\n"
        f"Our automated {reporting_period} QA monitor flagged a {severity}-severity variance for {site} ({month}):\n"
        f"- Verified Finding: {alert['summary']}\n"
        f"- Logged Root Cause: {alert['root_cause_note']}\n\n"
        "Next Step Required (within 48 hours):\n"
        f"- {requested_step}\n\n"
        "Please reply directly to this thread so we can include your remediation status in the executive review pack.\n\n"
        "Best regards,\n"
        "APAC GREF Operations & AI Automation Team"
    )


def _deterministic_chat_answer(question: str, context: dict[str, Any]) -> str:
    """Answer GREF operational questions deterministically from verified context when offline."""
    missing = context.get("missing_site_requested")
    available_sites = ", ".join(context["available_sites"])
    if missing:
        return (
            f"Data for **{missing}** is **not available** in the currently loaded APAC IFM dataset "
            f"(available sites: **{available_sites}**; coverage: **{context['available_months'][0]} - "
            f"{context['available_months'][-1]}**).\n\n"
            f"**Recommended Escalation:** Please escalate this request to the regional **{missing} site lead** "
            f"or the APAC GREF account team to onboard {missing} into the monthly consolidation feed."
        )

    q_lower = question.lower()
    records: list[dict[str, Any]] = context["verified_site_records"]
    anomalies: list[dict[str, Any]] = context["anomalies"]
    latest_month = context["latest_month"]

    if any(k in q_lower for k in ("sla", "drop", "worst", "lowest", "breach")):
        latest_records = [r for r in records if r["month"] == latest_month]
        candidates = [r for r in latest_records if "sla_mom_delta_pp" in r] or latest_records
        worst = min(candidates, key=lambda r: r.get("sla_mom_delta_pp", r["sla_compliance_pct"]))
        prev_recs = [
            r for r in records if r["site"] == worst["site"] and r["month"] != worst["month"]
        ]
        prev_line = (
            f" (down from **{prev_recs[-1]['sla_compliance_pct']:.1f}%** in **{prev_recs[-1]['month']}**, "
            f"a **{worst['sla_mom_delta_pp']:+.1f} pp** MoM drop)"
            if prev_recs and "sla_mom_delta_pp" in worst
            else ""
        )
        return (
            f"**{worst['site']}** recorded the steepest SLA drop in **{worst['month']}**, falling to "
            f"**{worst['sla_compliance_pct']:.1f}%**{prev_line}.\n\n"
            f"- **Open Critical Incidents ({worst['site']}, {worst['month']}):** **{worst['open_critical_incidents']}**\n"
            f"- **Work Orders Closed ({worst['site']}, {worst['month']}):** **{worst['work_orders_closed']:,}** "
            f"of **{worst['work_orders_opened']:,}** opened\n"
            f"- **Verified Root Cause:** {worst['incident_root_cause_note']}"
        )

    if any(k in q_lower for k in ("spend", "cost", "hvac", "energy", "expense", "increase", "spike")):
        latest_records = [r for r in records if r["month"] == latest_month]
        candidates = [r for r in latest_records if "hvac_cost_mom_pct" in r] or latest_records
        top_spike = max(candidates, key=lambda r: r.get("hvac_cost_mom_pct", r["total_facilities_spend_usd"]))
        prev_recs = [
            r for r in records if r["site"] == top_spike["site"] and r["month"] != top_spike["month"]
        ]
        prev_hvac_str = (
            f" from **${prev_recs[-1]['hvac_energy_cost_usd']:,.0f}** in **{prev_recs[-1]['month']}**"
            if prev_recs
            else ""
        )
        prev_total_str = (
            f" from **${prev_recs[-1]['total_facilities_spend_usd']:,.0f}** in **{prev_recs[-1]['month']}**"
            if prev_recs
            else ""
        )
        return (
            f"**{top_spike['site']}** experienced a significant facilities spend increase in **{top_spike['month']}**:\n\n"
            f"- **HVAC Energy Cost ({top_spike['site']}, {top_spike['month']}):** "
            f"**${top_spike['hvac_energy_cost_usd']:,.0f}** "
            f"(**{top_spike.get('hvac_cost_mom_pct', 0.0):+.1f}% MoM**{prev_hvac_str})\n"
            f"- **Total Facilities Spend ({top_spike['site']}, {top_spike['month']}):** "
            f"**${top_spike['total_facilities_spend_usd']:,.0f}** "
            f"(**{top_spike.get('total_spend_mom_pct', 0.0):+.2f}% MoM**{prev_total_str}, including "
            f"**${top_spike['vendor_maintenance_cost_usd']:,.0f}** in vendor maintenance)\n"
            f"- **Verified Root Cause:** {top_spike['incident_root_cause_note']}"
        )

    if any(k in q_lower for k in ("risk", "qbr", "highlight", "alert", "anomal", "summary", "summarize")):
        qbr_kpis = context["qbr_kpis"]
        lines = [
            f"Key risks to highlight for the **APAC QBR ({context['available_months'][0]} - "
            f"{context['available_months'][-1]})** (Portfolio Total Spend: "
            f"**${qbr_kpis['total_facilities_spend_usd']:,.0f}**; Avg SLA: "
            f"**{qbr_kpis['avg_sla_compliance_pct']:.2f}%**; Total Work Orders Closed: "
            f"**{qbr_kpis['total_work_orders_closed']:,}**):"
        ]
        if anomalies:
            for a in anomalies:
                lines.append(f"- **[{a['alert_type']}] {a['summary']}** Root cause: {a['root_cause_note']}")
        else:
            lines.append("- No threshold anomalies detected across the loaded sites.")
        lines.append(
            f"- **Operational Benchmark:** **{context['benchmark_site']}** led APAC SLA compliance "
            f"with zero threshold breaches."
        )
        return "\n".join(lines)

    latest_records = [r for r in records if r["month"] == latest_month]
    lines = [f"Verified APAC IFM metrics for **{latest_month}**:"]
    for r in latest_records:
        lines.append(
            f"- **{r['site']} ({r['month']}):** SLA **{r['sla_compliance_pct']:.1f}%**, "
            f"Closed **{r['work_orders_closed']:,}** WOs, Total Spend **${r['total_facilities_spend_usd']:,.0f}** "
            f"(HVAC: **${r['hvac_energy_cost_usd']:,.0f}**), Open Critical Incidents: **{r['open_critical_incidents']}**."
        )
    return "\n".join(lines)


def answer_ops_question(
    question: str,
    df: pd.DataFrame,
    config: LLMConfig | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Answer an account manager question strictly grounded in verified Pandas lookup context."""
    context = retrieve_verified_context(question, df)

    if context.get("missing_site_requested"):
        return (
            _deterministic_chat_answer(question, context),
            context,
            "Deterministic Missing-Data Guardrail",
        )

    cfg = config or load_llm_config()
    if not cfg.is_configured:
        return (
            _deterministic_chat_answer(question, context),
            context,
            "Deterministic Lookup Mode (No API Key)",
        )

    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"VERIFIED PYTHON/PANDAS CONTEXT (JSON):\n{json.dumps(context, indent=2)}"
    )
    try:
        answer = _call_openai_compatible(CHAT_SYSTEM_PROMPT, user_prompt, cfg)
        return answer, context, f"Grounded LLM ({cfg.model}, temp=0.1)"
    except Exception as exc:
        fallback = _deterministic_chat_answer(question, context)
        return fallback, context, f"Deterministic Fallback (LLM call failed: {exc.__class__.__name__})"
