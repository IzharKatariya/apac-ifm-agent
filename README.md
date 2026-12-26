# APAC IFM Business Review & Grounded Ops Agent

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-2E86AB?style=for-the-badge)](https://apac-ifm-agent.streamlit.app/)
[![Tests](https://img.shields.io/badge/Pytest-10%2F10%20Passing-0F766E?style=for-the-badge)](#quickstart)

Lightweight enterprise prototype designed for **Global Real Estate & Facilities (GREF)** Integrated Facilities Management (IFM) teams. Automates Monthly Business Review (MBR) and Quarterly Business Review (QBR) consolidation, executive PowerPoint deck generation, and zero-hallucination operational Q&A.

- **Live App:** https://apac-ifm-agent.streamlit.app/
- **Repository:** https://github.com/IzharKatariya/apac-ifm-agent

## Core Architectural Principle: Deterministic Math, Constrained AI

```text
[Site CSVs: Bengaluru, Singapore, Sydney + Expansion Hubs]
                           |
                           v
  +---------------------------------------------------+
  |        src/analytics.py (Deterministic QA)        |
  |  * Auto-maps regional header aliases              |
  |  * Multi-currency FX normalization (JPY/INR/etc.) |
  |  * Multi-site MBR / QBR rollups & MoM deltas      |
  |  * SLA (<90%), cost (>15% MoM), P1 (>2) alerts    |
  +-------------------------+-------------------------+
                            | Verified JSON Payload (zero LLM math)
                            v
  +---------------------------------------------------+
  |          src/agent.py (temperature = 0.1)         |
  |  * Executive Brief Generator + self-healing audit |
  |  * Grounded Ops Chat Agent + missing-site refusal |
  |  * Ready-to-send Teams/Email escalation drafts    |
  |  * Offline deterministic fallback engine          |
  +-------------------------+-------------------------+
                            |
                            v
  +---------------------------------------------------+
  |    src/deck_generator.py & Executive Streamlit    |
  |  * 5-slide native editable PowerPoint (.pptx)     |
  |  * Pandas numeric reconciliation audit panel      |
  |  * APAC automation hours-saved ROI estimator      |
  +---------------------------------------------------+
```

## 60-Second Reviewer Walkthrough

1. **Executive Dashboard:** Toggle **Monthly (MBR)** vs. **Quarterly (QBR)** to inspect automated flags for Bengaluru's SLA drop (`84.2%`, `-12.3 pp MoM`) and Singapore's HVAC energy spike (`+24.0% MoM`), then click **Draft Escalation** on any alert.
2. **Report & Deck Studio:** Click **Generate MBR Brief** to view the audited narrative + Pandas ground-truth reconciliation table (`0 unverified figures`), and click **Download Deck (.pptx)** to export a 5-slide PowerPoint presentation with native editable charts.
3. **Zero-Hallucination & Pilot-to-APAC Scale:**
   - In **GREF Ops Chat Agent**, click *"What is the Tokyo site's SLA compliance?"* to verify deterministic missing-data refusal and escalation note drafting.
   - In the sidebar, click **Download Sample: tokyo_ifm.csv (JPY)** and upload it under **Add Expansion Site CSVs**. Confirm auto-mapped regional headers and JPY-to-USD FX normalization, then re-run the Tokyo question for live verified metrics (`96.2%` in Dec 2026).
4. **Architecture, Governance & ROI:** Adjust APAC hub counts in the ROI estimator and review the production path from CSV pilots to enterprise CMMS/BMS feeds and a private client AI gateway.

## Quickstart

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Synthetic APAC Data & Run Tests
```powershell
python data/generate_sample_data.py
pytest -v
```

### 3. Configure Optional LLM Provider & Launch
Copy `.env.example` to `.env` and add an OpenAI-compatible API key (OpenAI, Groq, Azure, etc.), or omit `.env` to run in **Deterministic Offline Mode**:
```powershell
streamlit run app.py
```

## Pilot-to-APAC Scaling Playbook

1. **Phase 1 — Single-Site Pilot (Weeks 1–3):** Deploy on 1 hub using monthly CMMS CSV exports to validate KPI definitions, SLA breach floors (`<90%`), and QBR brief structure with the local IFM Account Manager.
2. **Phase 2 — Sub-Regional Standardization (Weeks 4–8):** Onboard additional APAC hubs using automated regional header mapping and FX normalization without code changes.
3. **Phase 3 — Full APAC Enterprise Automation (Weeks 9–12+):** Replace manual CSV ingestion with scheduled CMMS (Corrigo/Maximo) and BMS energy connectors, route OpenAI-compatible SDK calls through the client's private AI gateway (zero data retention + SSO RBAC), and embed the grounded ops agent into Microsoft Teams.