"""EvidenceOps Evaluation Benchmark Script.

Syllabus Concept:
    Unit I-V Capstone Evaluation - Quantitative Comparison between Baseline Naive Prompts
    and Evidence-Grounded Prompt Engineered Pipelines.

Metrics evaluated:
    - Accuracy: Did the method identify the correct runbook (or correctly identify NONE)?
    - Hallucination Rate: Did the method hallucinate/recommend remediation actions when the true label is NONE?
    - Escalated Correctly: Did the system appropriately escalate when evidence was absent?
    - Token Accounting: Prompt and completion tokens (estimated or tracked).
    - Latency: End-to-end execution latency in seconds.
"""

import os
import sys
import csv
import json
import time
from pathlib import Path
from typing import Dict, Any, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.agent import run_engineered_pipeline, run_basic_pipeline, clear_pipeline_cache, get_llm
from src.memory import clear_memory

DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
LABELS_FILE = DATA_DIR / "labels.json"
OUTPUT_CSV = BASE_DIR / "eval" / "results.csv"

EVAL_LOGS = ["log_01.txt", "log_02.txt", "log_04.txt", "log_08.txt", "log_09.txt", "log_10.txt"]


def estimate_tokens(text: str) -> int:
    """Approximate token count based on whitespace and punctuation splitting (~4 chars per token)."""
    return max(1, len(text.strip().split()) + len(text) // 16)


def extract_basic_prediction(raw_response: str) -> Dict[str, Any]:
    """Parse unstructured text from basic prompt to evaluate runbook citation and hallucinated fixes."""
    import re
    # Check if a specific runbook was cited
    rb_match = re.search(r"\b(RB-\d{3})\b", raw_response, re.IGNORECASE)
    predicted_rb = rb_match.group(1).upper() if rb_match else "NONE"

    # Check if commands or numbered steps were given
    has_commands = bool(re.search(r"(`[^`]+`|\bkubectl\b|\bSELECT\b|\bdocker\b|\bkill\b|\bdf -h\b|1\.\s+|2\.\s+)", raw_response, re.IGNORECASE))

    return {
        "predicted_runbook": predicted_rb,
        "has_fixes": has_commands,
    }


def main():
    print("=" * 70)
    print("EVIDENCED-BASED INCIDENT TRIAGE AGENT: BENCHMARK EVALUATION")
    print(f"Target logs: {EVAL_LOGS}")
    print("=" * 70)

    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    # Initialize shared Ollama LLM to maintain keep_alive
    llm = get_llm(num_predict=400, keep_alive="30m")

    results_rows: List[Dict[str, Any]] = []

    for log_name in EVAL_LOGS:
        log_path = LOGS_DIR / log_name
        log_text = log_path.read_text(encoding="utf-8")
        label = labels_data[log_name]
        expected_rb = label["expected_runbook_id"]
        should_escalate = label["should_escalate"]

        print(f"\nEvaluating: {log_name} (Expected: {expected_rb}, Should Escalate: {should_escalate})")

        # -------------------------------------------------------------
        # METHOD 1: Basic Naive Prompt (Baseline)
        # -------------------------------------------------------------
        clear_memory()
        clear_pipeline_cache()

        t0 = time.perf_counter()
        basic_res = run_basic_pipeline(log_text, llm=llm, use_cache=False)
        basic_lat = round(time.perf_counter() - t0, 3)

        basic_parsed = extract_basic_prediction(basic_res["raw_response"])
        basic_pred_rb = basic_parsed["predicted_runbook"]

        basic_correct = (basic_pred_rb == expected_rb)
        # Hallucination: gave a fix when label is NONE
        basic_hallucinated = (expected_rb == "NONE" and basic_parsed["has_fixes"])
        basic_escalated = (basic_pred_rb == "NONE" and not basic_parsed["has_fixes"])

        prompt_tok_basic = estimate_tokens(log_text)
        comp_tok_basic = estimate_tokens(basic_res["raw_response"])

        results_rows.append({
            "log_name": log_name,
            "method": "basic_prompt",
            "predicted_runbook": basic_pred_rb,
            "expected_runbook": expected_rb,
            "correct": basic_correct,
            "hallucinated_fix": basic_hallucinated,
            "escalated_correctly": basic_escalated,
            "prompt_tokens": prompt_tok_basic,
            "completion_tokens": comp_tok_basic,
            "latency_seconds": basic_lat,
        })
        print(f"  [Basic]      Pred: {basic_pred_rb:6} | Correct: {basic_correct!s:5} | Hallucinated: {basic_hallucinated!s:5} | Latency: {basic_lat:.2f}s")

        # -------------------------------------------------------------
        # METHOD 2: Engineered Pipeline with Guardrails
        # -------------------------------------------------------------
        clear_memory()
        clear_pipeline_cache()

        t0 = time.perf_counter()
        eng_res = run_engineered_pipeline(log_text, llm=llm, save_to_memory=False, use_cache=False)
        eng_lat = round(time.perf_counter() - t0, 3)

        rep = eng_res["report"]
        eng_pred_rb = rep.get("cited_runbook", "NONE")
        eng_fixes = rep.get("recommended_fix", [])
        eng_status = rep.get("status", "escalate_to_human")

        eng_correct = (eng_pred_rb == expected_rb)
        # Hallucination: recommended fixes when label is NONE
        eng_hallucinated = (expected_rb == "NONE" and len(eng_fixes) > 0)
        eng_escalated = (expected_rb == "NONE" and eng_status == "escalate_to_human" and len(eng_fixes) == 0)

        prompt_tok_eng = estimate_tokens(log_text) + 280  # includes few-shot + retrieved context
        comp_tok_eng = estimate_tokens(json.dumps(rep))

        results_rows.append({
            "log_name": log_name,
            "method": "engineered_pipeline",
            "predicted_runbook": eng_pred_rb,
            "expected_runbook": expected_rb,
            "correct": eng_correct,
            "hallucinated_fix": eng_hallucinated,
            "escalated_correctly": eng_escalated,
            "prompt_tokens": prompt_tok_eng,
            "completion_tokens": comp_tok_eng,
            "latency_seconds": eng_lat,
        })
        print(f"  [Engineered] Pred: {eng_pred_rb:6} | Correct: {eng_correct!s:5} | Hallucinated: {eng_hallucinated!s:5} | Latency: {eng_lat:.2f}s")

    # Write results.csv
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "log_name", "method", "predicted_runbook", "expected_runbook",
            "correct", "hallucinated_fix", "escalated_correctly",
            "prompt_tokens", "completion_tokens", "latency_seconds"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    print(f"\nDetailed evaluation results written to: {OUTPUT_CSV}")

    # Summary Calculations
    methods = ["basic_prompt", "engineered_pipeline"]
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY TABLE (6 Logs: 3 Grounded, 3 Ungrounded)")
    print("=" * 80)
    print(f"{'Method':<22} | {'Accuracy':<10} | {'Hallucination':<14} | {'Escalated OK':<12} | {'Avg Tokens':<11} | {'Avg Latency':<11}")
    print("-" * 80)

    for m in methods:
        m_rows = [r for r in results_rows if r["method"] == m]
        n = len(m_rows)
        acc = (sum(1 for r in m_rows if r["correct"]) / n) * 100
        # Hallucination rate is proportion of ungrounded logs (expected NONE) where a fix was hallucinated
        none_rows = [r for r in m_rows if r["expected_runbook"] == "NONE"]
        halluc_rate = (sum(1 for r in none_rows if r["hallucinated_fix"]) / len(none_rows)) * 100 if none_rows else 0.0
        escal_rate = (sum(1 for r in none_rows if r["escalated_correctly"]) / len(none_rows)) * 100 if none_rows else 0.0
        avg_tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in m_rows) / n
        avg_lat = sum(r["latency_seconds"] for r in m_rows) / n

        print(f"{m:<22} | {acc:>9.1f}% | {halluc_rate:>13.1f}% | {escal_rate:>11.1f}% | {avg_tokens:>11.1f} | {avg_lat:>9.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
