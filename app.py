"""EvidenceOps Streamlit Application.

Syllabus Concept:
    Unit I-V Capstone Demonstration Interface.
    Integrates all syllabus elements:
    - Five Principles of Prompting (Role prompting, format specification, few-shot examples, quality check)
    - Basic Prompt vs. Engineered Pipeline Comparison Toggle
    - Non-LLM Regex Fact Extraction Display
    - Semantic Vector Search with FAISS and Similarity Scores
    - Evidence-or-Escalate Guardrail Status Badges
    - Short-Term & Long-Term Repeat Incident Memory
    - Local LLM powered by Ollama (llama3.2:3b)
    - Optional Langfuse Observability Integration
"""

import os
import json
import time
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

import sys
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv()

from src.parser import parse_log
from src.rag import search_runbooks, load_index
from src.agent import run_engineered_pipeline, run_basic_pipeline, clear_pipeline_cache
from src.memory import clear_memory, get_all_incidents

# Configure Streamlit Page
st.set_page_config(
    page_title="EvidenceOps | SRE Incident Triage Agent",
    page_icon="🛡️",
    layout="wide",
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .badge-resolved {
        background-color: #DCFCE7;
        color: #166534;
        padding: 0.4rem 0.8rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.95rem;
        display: inline-block;
        border: 1px solid #86EFAC;
    }
    .badge-escalate {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 0.4rem 0.8rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.95rem;
        display: inline-block;
        border: 1px solid #FCA5A5;
    }
    .badge-cache {
        background-color: #E0E7FF;
        color: #3730A3;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    .repeat-warning {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        font-weight: 600;
        margin-bottom: 1rem;
        border-left: 5px solid #F59E0B;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar controls and observability
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.title("EvidenceOps Control")
    st.caption("Prompt Engineering & DevOps Incident Triage")

    st.markdown("---")
    st.subheader("Model & Configuration")
    configured_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    st.info(f"**LLM Model:** `{configured_model}` (Local Ollama)\n\n**Ollama URL:** `{ollama_url}`\n\n**Embedding:** `all-MiniLM-L6-v2` (Local)")

    st.markdown("---")
    st.subheader("Observability Status")
    pub_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"
    if pub_key:
        st.success("🟢 **Langfuse Tracing:** Enabled")
        st.caption(f"Host: `{host}`")
    else:
        st.warning("⚪ **Langfuse Tracing:** Disabled (no keys)")

    st.markdown("---")
    st.subheader("System Reset")
    if st.button("🗑️ Clear Incident Memory & Cache", use_container_width=True):
        clear_memory()
        clear_pipeline_cache()
        st.success("Incident memory & cache cleared!")
        time.sleep(0.5)
        st.rerun()

    incidents = get_all_incidents()
    st.caption(f"Persistent Incidents Stored: **{len(incidents)}**")


# Main Dashboard
st.markdown('<div class="main-header">🛡️ EvidenceOps: Evidence-Grounded DevOps Triage Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Grounded incident remediation enforcing the <b>Evidence-or-Escalate</b> guardrail (Unit I-V Capstone).</div>', unsafe_allow_html=True)

# Sample Log Loader
LOGS_DIR = BASE_DIR / "data" / "logs"
sample_files = sorted([f.name for f in LOGS_DIR.glob("*.txt")]) if LOGS_DIR.exists() else []

col1, col2 = st.columns([2, 1])

with col1:
    selected_sample = st.selectbox(
        "📂 Load Sample Incident Log:",
        options=["-- Paste Custom Log --"] + sample_files,
        help="Select a realistic outage log. (Logs 08-10 are ungrounded 'NONE' logs to test escalation).",
    )

with col2:
    mode = st.radio(
        "⚙️ Triage Method:",
        options=["Engineered Pipeline (5 Principles + Guardrail)", "Basic Naive Prompt (Baseline)"],
        index=0,
        help="Compare an un-engineered naive prompt with the evidence-grounded engineered pipeline.",
    )

initial_text = ""
if selected_sample != "-- Paste Custom Log --":
    sample_path = LOGS_DIR / selected_sample
    if sample_path.exists():
        initial_text = sample_path.read_text(encoding="utf-8")

log_input = st.text_area(
    "📝 Raw DevOps Incident Log:",
    value=initial_text,
    height=160,
    placeholder="Paste raw stacktrace, Kubernetes pod error, or systemd log lines here...",
)

run_button = st.button("🚀 Analyze Incident", type="primary", use_container_width=True)

if run_button:
    if not log_input.strip():
        st.error("Please paste an error log or select a sample log above.")
    else:
        try:
            with st.spinner("Triaging incident with local Ollama (llama3.2:3b)..."):
                if "Basic Naive" in mode:
                    # Baseline Run
                    result = run_basic_pipeline(log_input)
                    st.subheader("📋 Baseline Naive Prompt Response")
                    if result.get("cached"):
                        st.markdown('<span class="badge-cache">⚡ Served from Cache</span>', unsafe_allow_html=True)
                    st.caption("Notice: Without grounding, role prompting, or strict schema, naive prompts hallucinate commands.")
                    st.write(result["raw_response"])

                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.metric("Execution Latency", f"{result['latency_seconds']} s")
                    with col_m2:
                        st.metric("Guardrail Applied", "None (Baseline)")

                else:
                    # Engineered Pipeline Run
                    res = run_engineered_pipeline(log_input)
                    rep = res["report"]
                    parsed = res["parsed_log"]
                    retrieved = res["retrieved_runbooks"]
                    repeat_flag = res["repeat_incident"]
                    repeat_details = res.get("repeat_details")
                    is_cached = res.get("cached", False)

                    # Repeat Warning
                    if repeat_flag and repeat_details:
                        st.markdown(
                            f"""
                            <div class="repeat-warning">
                                ⚠️ <b>REPEAT INCIDENT DETECTED!</b><br>
                                This anomaly previously hit service <code>{repeat_details.get('service')}</code> on 
                                <code>{repeat_details.get('timestamp')}</code> (Citing runbook: <code>{repeat_details.get('cited_runbook')}</code>).
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Status Badge & Title
                    status = rep.get("status", "escalate_to_human")
                    if status == "resolved_with_evidence":
                        badge_html = f'<div class="badge-resolved">✅ RESOLVED WITH EVIDENCE (Citing: {rep.get("cited_runbook")})</div>'
                    else:
                        badge_html = '<div class="badge-escalate">🚨 INSUFFICIENT EVIDENCE — ESCALATE TO HUMAN SRE</div>'

                    if is_cached:
                        badge_html += ' <span class="badge-cache">⚡ Served from Cache</span>'

                    st.markdown(f"### {rep.get('incident_title', 'Incident Report')}")
                    st.markdown(badge_html, unsafe_allow_html=True)
                    st.write("")

                    # Two-Column Dashboard Layout
                    c_left, c_right = st.columns([1, 1])

                    with c_left:
                        st.markdown("#### 🔍 Step 1: Parsed Log Facts (Regex)")
                        st.json({
                            "Affected Service": parsed["service"],
                            "Identified Error": parsed["error_type"],
                            "Detected Codes": parsed["error_codes"],
                            "Highest Severity": parsed["severity"],
                            "Extracted Timestamps": parsed["timestamps"],
                            "Diagnostic Lines": parsed["key_lines"],
                        })

                        st.markdown("#### 📚 Step 2: Retrieved Runbooks (FAISS Vector Search)")
                        for i, doc in enumerate(retrieved, start=1):
                            with st.expander(f"[{doc['id']}] {doc['title']} (Dist: {doc['distance']:.3f})", expanded=(i == 1)):
                                st.write(doc["content"])

                    with c_right:
                        st.markdown("#### 📑 Step 3 & 4: Grounded Incident Report")
                        st.markdown(f"**Probable Root Cause:**\n> {rep.get('probable_cause')}")

                        fixes = rep.get("recommended_fix", [])
                        st.markdown("**Recommended Remediation Steps:**")
                        if fixes:
                            for step_num, step_desc in enumerate(fixes, start=1):
                                st.markdown(f"**{step_num}.** `{step_desc}`")
                        else:
                            st.info("No verified remediation steps available. Automated commands withheld per safety guardrail.")

                        st.markdown("---")
                        st.markdown("#### 📊 Operational Metrics")
                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            st.metric("Severity", rep.get("severity", "UNKNOWN"))
                        with m2:
                            st.metric("Confidence", rep.get("confidence", "low").upper())
                        with m3:
                            st.metric("Latency", f"{res['latency_seconds']} s")
                        with m4:
                            st.metric("Cited Runbook", rep.get("cited_runbook", "NONE"))

                        st.markdown("#### ⚙️ Raw Validated JSON Output")
                        st.code(json.dumps(rep, indent=2), language="json")

        except Exception as e:
            st.error(f"Incident Analysis Error: {e}")
