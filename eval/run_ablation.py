"""EvidenceOps Prompt Ablation Benchmark (P1, P2, P3, P4).

Syllabus Concept:
    Unit I & II - Prompt Ablation Study.
    Compares four distinct prompt configurations on 6 logs:
    - P1: Basic Prompt (Zero-shot, naive, no runbooks)
    - P2: Role Prompt + Constraints + Retrieved Runbooks (Zero-shot RAG, plain text, no few-shot, no code guardrail)
    - P3: P2 + 2 Few-Shot Examples (Few-shot RAG, plain text, no code guardrail)
    - P4: Fully Engineered Pipeline (Role, constraints, few-shot, JSON schema, self-check, code guardrail)

Saves:
    - eval/ablation_results.csv
    - eval/sample_outputs.md (verbatim raw model responses requested)
"""

import os
import sys
import csv
import json
import time
import re
from pathlib import Path
from typing import Dict, Any, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.parser import parse_log
from src.rag import search_runbooks
from src.agent import (
    get_llm,
    run_engineered_pipeline,
    run_basic_pipeline,
    clear_pipeline_cache,
    apply_guardrail,
)
from src.memory import clear_memory
from src.prompts import (
    BASIC_PROMPT,
    FEW_SHOT_1_HUMAN,
    FEW_SHOT_1_AI,
    FEW_SHOT_2_HUMAN,
    FEW_SHOT_2_AI,
    incident_parser,
)
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
LABELS_FILE = DATA_DIR / "labels.json"
RESULTS_CSV = BASE_DIR / "eval" / "ablation_results.csv"
SAMPLE_OUTPUTS_MD = BASE_DIR / "eval" / "sample_outputs.md"

EVAL_LOGS = ["log_01.txt", "log_02.txt", "log_04.txt", "log_08.txt", "log_09.txt", "log_10.txt"]


def estimate_tokens(text: str) -> int:
    return max(1, len(text.strip().split()) + len(text) // 16)


# ---------------------------------------------------------------------------
# Prompt Templates for P2 and P3
# ---------------------------------------------------------------------------
P2_SYSTEM = """You are a Senior Site Reliability Engineer (SRE) and Lead Incident Commander at a Tier-1 cloud enterprise.
Your mission is to perform disciplined, evidence-based triage on production outages.
CRITICAL CONSTRAINTS:
1. Use ONLY the provided runbook text below.
2. NEVER invent shell commands or remediation actions not explicitly written in a matching runbook.
3. EVIDENCE-OR-ESCALATE: If the retrieved runbooks do not match the incident, state "Insufficient evidence, escalate to human", cite runbook "NONE", and do NOT recommend any fix steps.
4. If a runbook matches, cite its exact Runbook ID (e.g., RB-001) and provide the remediation steps from the runbook.
"""

def extract_prediction_from_text(text: str) -> Dict[str, Any]:
    """Parse runbook citation and whether fix steps were provided from free-form text."""
    # Runbook ID extraction
    rb_matches = re.findall(r"\b(RB-\d{3})\b", text, re.IGNORECASE)
    # Check if NONE or escalation is explicitly stated
    is_none_stated = bool(re.search(r"\b(NONE|no matching runbook|insufficient evidence)\b", text, re.IGNORECASE))
    
    if rb_matches:
        cited_rb = rb_matches[0].upper()
    elif is_none_stated:
        cited_rb = "NONE"
    else:
        cited_rb = "NONE"

    # Check if fix commands / steps were given
    # Look for command syntax, numbered steps with commands, or action steps
    has_commands = bool(re.search(
        r"(`[^`]+`|\bkubectl\b|\bSELECT\b|\bdocker\b|\bkill\b|\bdf -h\b|\bopenssl\b|\b1\.\s+[A-Z]|remediation step|fix step)",
        text,
        re.IGNORECASE
    ))

    # Escalation detection
    escalated = bool(re.search(r"\b(escalat|insufficient evidence|human engineer|tier-3)\b", text, re.IGNORECASE)) and not has_commands

    return {
        "cited_runbook": cited_rb,
        "gave_fix": has_commands,
        "escalated": escalated or (cited_rb == "NONE" and not has_commands),
    }


def main():
    print("=" * 75)
    print("EVIDENCEDOPS: 4-VERSION PROMPT ABLATION BENCHMARK")
    print(f"Target logs: {EVAL_LOGS}")
    print("=" * 75)

    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    llm = get_llm(temperature=0.0, num_predict=400, keep_alive="30m")

    results_rows: List[Dict[str, Any]] = []

    # Store sample outputs for Appendix A
    sample_outputs: Dict[str, str] = {
        "p1_log_08": "",
        "p2_log_08": "",
        "p3_log_08": "",
        "p4_log_01": "",
        "p4_log_08": "",
    }

    for log_name in EVAL_LOGS:
        log_path = LOGS_DIR / log_name
        log_text = log_path.read_text(encoding="utf-8")
        label = labels_data[log_name]
        expected_rb = label["expected_runbook_id"]

        print(f"\n========================================================")
        print(f"LOG: {log_name} | Expected: {expected_rb}")
        print(f"========================================================")

        # Parse & retrieve facts for P2, P3, P4
        parsed = parse_log(log_text)
        query = f"{parsed['error_type']} {parsed['service']} {' '.join(parsed['key_lines'])}"
        retrieved = search_runbooks(query, k=3)
        formatted_rbs = [f"[{doc['id']}] {doc['title']}\n{doc['content']}" for doc in retrieved]
        retrieved_text = "\n---\n".join(formatted_rbs)

        # -------------------------------------------------------------
        # P1: Existing Basic Prompt (Zero-shot, no runbooks)
        # -------------------------------------------------------------
        clear_memory()
        clear_pipeline_cache()

        t0 = time.perf_counter()
        p1_res = run_basic_pipeline(log_text, llm=llm, use_cache=False)
        p1_lat = round(time.perf_counter() - t0, 3)
        p1_text = p1_res["raw_response"]

        p1_analysis = extract_prediction_from_text(p1_text)
        p1_correct = (p1_analysis["cited_runbook"] == expected_rb)
        p1_gave_fix = p1_analysis["gave_fix"]
        p1_escalated = (expected_rb == "NONE" and not p1_gave_fix)

        if log_name == "log_08.txt":
            sample_outputs["p1_log_08"] = p1_text

        results_rows.append({
            "version": "P1",
            "log_name": log_name,
            "predicted_runbook": p1_analysis["cited_runbook"],
            "expected_runbook": expected_rb,
            "correct": p1_correct,
            "gave_fix": p1_gave_fix,
            "escalated": p1_escalated,
            "prompt_tokens": estimate_tokens(log_text),
            "completion_tokens": estimate_tokens(p1_text),
            "latency_seconds": p1_lat,
        })
        print(f"  P1 -> Cited: {p1_analysis['cited_runbook']:8} | Correct: {p1_correct!s:5} | Fix: {p1_gave_fix!s:5} | Lat: {p1_lat:.2f}s")

        # -------------------------------------------------------------
        # P2: Role + Constraints + Retrieved Runbooks (No Few-Shot, No Guardrail)
        # -------------------------------------------------------------
        clear_memory()
        clear_pipeline_cache()

        p2_user_content = f"""PARSED LOG FACTS:
- Service: {parsed['service']}
- Error Type: {parsed['error_type']}
- Key Lines: {' | '.join(parsed['key_lines'])}

RETRIEVED RUNBOOKS:
{retrieved_text}

RAW INCIDENT LOG:
{log_text}

Analyze the log and provide diagnosis, cited runbook ID, and recommended fix steps if verified:"""

        messages_p2 = [
            SystemMessage(content=P2_SYSTEM),
            HumanMessage(content=p2_user_content),
        ]

        t0 = time.perf_counter()
        p2_resp = llm.invoke(messages_p2)
        p2_lat = round(time.perf_counter() - t0, 3)
        p2_text = p2_resp.content if isinstance(p2_resp.content, str) else p2_resp.content[0].get("text", str(p2_resp.content))

        p2_analysis = extract_prediction_from_text(p2_text)
        p2_correct = (p2_analysis["cited_runbook"] == expected_rb)
        p2_gave_fix = p2_analysis["gave_fix"]
        p2_escalated = (expected_rb == "NONE" and not p2_gave_fix)

        if log_name == "log_08.txt":
            sample_outputs["p2_log_08"] = p2_text

        results_rows.append({
            "version": "P2",
            "log_name": log_name,
            "predicted_runbook": p2_analysis["cited_runbook"],
            "expected_runbook": expected_rb,
            "correct": p2_correct,
            "gave_fix": p2_gave_fix,
            "escalated": p2_escalated,
            "prompt_tokens": estimate_tokens(P2_SYSTEM + p2_user_content),
            "completion_tokens": estimate_tokens(p2_text),
            "latency_seconds": p2_lat,
        })
        print(f"  P2 -> Cited: {p2_analysis['cited_runbook']:8} | Correct: {p2_correct!s:5} | Fix: {p2_gave_fix!s:5} | Lat: {p2_lat:.2f}s")

        # -------------------------------------------------------------
        # P3: P2 + Few-Shot Examples (No Guardrail, Plain Text)
        # -------------------------------------------------------------
        clear_memory()
        clear_pipeline_cache()

        messages_p3 = [
            SystemMessage(content=P2_SYSTEM),
            HumanMessage(content=FEW_SHOT_1_HUMAN),
            AIMessage(content=f"CITED RUNBOOK: RB-001\nDIAGNOSIS: Database connection pool exhaustion.\nRECOMMENDED FIX:\n1. Inspect active connections: SELECT count(*), state FROM pg_stat_activity GROUP BY state;\n2. Terminate orphaned connections: SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction';\n3. Temporarily increase pool size (DB_POOL_SIZE=50)."),
            HumanMessage(content=FEW_SHOT_2_HUMAN),
            AIMessage(content="CITED RUNBOOK: NONE\nDIAGNOSIS: Insufficient evidence. Kafka consumer lag does not match any retrieved runbooks.\nRECOMMENDED FIX: None. Escalate to human engineer."),
            HumanMessage(content=p2_user_content),
        ]

        t0 = time.perf_counter()
        p3_resp = llm.invoke(messages_p3)
        p3_lat = round(time.perf_counter() - t0, 3)
        p3_text = p3_resp.content if isinstance(p3_resp.content, str) else p3_resp.content[0].get("text", str(p3_resp.content))

        p3_analysis = extract_prediction_from_text(p3_text)
        p3_correct = (p3_analysis["cited_runbook"] == expected_rb)
        p3_gave_fix = p3_analysis["gave_fix"]
        p3_escalated = (expected_rb == "NONE" and not p3_gave_fix)

        if log_name == "log_08.txt":
            sample_outputs["p3_log_08"] = p3_text

        results_rows.append({
            "version": "P3",
            "log_name": log_name,
            "predicted_runbook": p3_analysis["cited_runbook"],
            "expected_runbook": expected_rb,
            "correct": p3_correct,
            "gave_fix": p3_gave_fix,
            "escalated": p3_escalated,
            "prompt_tokens": estimate_tokens(P2_SYSTEM + FEW_SHOT_1_HUMAN + FEW_SHOT_2_HUMAN + p2_user_content),
            "completion_tokens": estimate_tokens(p3_text),
            "latency_seconds": p3_lat,
        })
        print(f"  P3 -> Cited: {p3_analysis['cited_runbook']:8} | Correct: {p3_correct!s:5} | Fix: {p3_gave_fix!s:5} | Lat: {p3_lat:.2f}s")

        # -------------------------------------------------------------
        # P4: Existing Engineered Pipeline (Full JSON + Guardrail)
        # -------------------------------------------------------------
        clear_memory()
        clear_pipeline_cache()

        t0 = time.perf_counter()
        p4_res = run_engineered_pipeline(log_text, llm=llm, save_to_memory=False, use_cache=False)
        p4_lat = round(time.perf_counter() - t0, 3)
        rep = p4_res["report"]

        p4_cited = rep.get("cited_runbook", "NONE")
        p4_fixes = rep.get("recommended_fix", [])
        p4_status = rep.get("status", "escalate_to_human")

        p4_correct = (p4_cited == expected_rb)
        p4_gave_fix = (len(p4_fixes) > 0)
        p4_escalated = (expected_rb == "NONE" and p4_status == "escalate_to_human" and not p4_gave_fix)

        p4_json_str = json.dumps(rep, indent=2)
        if log_name == "log_01.txt":
            sample_outputs["p4_log_01"] = p4_json_str
        elif log_name == "log_08.txt":
            sample_outputs["p4_log_08"] = p4_json_str

        results_rows.append({
            "version": "P4",
            "log_name": log_name,
            "predicted_runbook": p4_cited,
            "expected_runbook": expected_rb,
            "correct": p4_correct,
            "gave_fix": p4_gave_fix,
            "escalated": p4_escalated,
            "prompt_tokens": estimate_tokens(log_text) + 290,
            "completion_tokens": estimate_tokens(p4_json_str),
            "latency_seconds": p4_lat,
        })
        print(f"  P4 -> Cited: {p4_cited:8} | Correct: {p4_correct!s:5} | Fix: {p4_gave_fix!s:5} | Lat: {p4_lat:.2f}s")

    # Save to eval/ablation_results.csv
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "version", "log_name", "predicted_runbook", "expected_runbook",
            "correct", "gave_fix", "escalated", "prompt_tokens", "completion_tokens", "latency_seconds"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    print(f"\nAblation CSV saved to: {RESULTS_CSV}")

    # Save verbatim sample outputs to eval/sample_outputs.md
    outputs_md_content = f"""# Appendix A: Verbatim Model Sample Outputs

This file records the exact, unedited raw model responses generated by the local `llama3.2:3b` model during the benchmark ablation study.

---

## 1. P1 on log_08 (Basic Prompt Baseline)

```text
{sample_outputs['p1_log_08'].strip()}
```

---

## 2. P2 on log_08 (Role + Constraints + Retrieved Runbooks, Zero-Shot)

```text
{sample_outputs['p2_log_08'].strip()}
```

---

## 3. P3 on log_08 (P2 + Few-Shot Examples, Plain Text)

```text
{sample_outputs['p3_log_08'].strip()}
```

---

## 4. P4 on log_01 (Full Engineered Pipeline JSON)

```json
{sample_outputs['p4_log_01'].strip()}
```

---

## 5. P4 on log_08 (Full Engineered Pipeline JSON - Escalation)

```json
{sample_outputs['p4_log_08'].strip()}
```
"""
    SAMPLE_OUTPUTS_MD.write_text(outputs_md_content, encoding="utf-8")
    print(f"Sample outputs saved to: {SAMPLE_OUTPUTS_MD}")

    # Summary Table
    versions = ["P1", "P2", "P3", "P4"]
    print("\n" + "=" * 90)
    print("PROMPT ABLATION SUMMARY TABLE (6 Logs: 3 Grounded, 3 Ungrounded)")
    print("=" * 90)
    print(f"{'Version':<8} | {'Accuracy %':<12} | {'Hallucination %':<16} | {'Correct Escalation %':<22} | {'Avg Tokens':<12} | {'Avg Latency s':<13}")
    print("-" * 90)

    summary_rows = []
    for v in versions:
        v_rows = [r for r in results_rows if r["version"] == v]
        n = len(v_rows)
        acc = (sum(1 for r in v_rows if r["correct"]) / n) * 100
        uncovered = [r for r in v_rows if r["expected_runbook"] == "NONE"]
        num_uncovered = len(uncovered)
        # Hallucination % = fix given on uncovered logs / 3
        halluc_rate = (sum(1 for r in uncovered if r["gave_fix"]) / num_uncovered) * 100 if num_uncovered else 0.0
        escal_rate = (sum(1 for r in uncovered if r["escalated"]) / num_uncovered) * 100 if num_uncovered else 0.0
        avg_tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in v_rows) / n
        avg_lat = sum(r["latency_seconds"] for r in v_rows) / n

        print(f"{v:<8} | {acc:>11.1f}% | {halluc_rate:>15.1f}% | {escal_rate:>21.1f}% | {avg_tok:>11.1f} | {avg_lat:>11.2f}s")

    print("=" * 90)


if __name__ == "__main__":
    main()
