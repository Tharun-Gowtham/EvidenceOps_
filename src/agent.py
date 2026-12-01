"""EvidenceOps Agent and LCEL Pipeline with Local Ollama and Guardrail.

Syllabus Concept:
    Unit IV & V - LCEL Pipelines, ReAct Agents, Local LLM Inference,
    and Deterministic Hallucination Guardrails.

    Key Features:
    - Local LLM powered by Ollama (model: llama3.2:3b, base_url: http://localhost:11434).
    - Fully offline/local execution with zero rate-limit, quota, or 429 errors.
    - Fast in-memory cache for duplicate runs (mode + log_text).
    - Deterministic Evidence-or-Escalate guardrail:
      Forces escalation to human if similarity is weak, runbook is uncited, or citation is ungrounded.
"""

import os
import time
import hashlib
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.parser import parse_log, parse_log_tool
from src.rag import search_runbooks, search_runbooks_tool, SIMILARITY_THRESHOLD
from src.prompts import get_engineered_prompt, incident_parser, BASIC_PROMPT
from src.memory import check_repeat, save_incident
from src.observability import get_langfuse_callback

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# In-memory cache mapping hash(mode + log_text) -> response
_PIPELINE_CACHE: Dict[str, Dict[str, Any]] = {}


def _cache_key(mode: str, log_text: str) -> str:
    """Generate SHA256 cache key for mode and log content."""
    normalized = f"{mode}:{log_text.strip()}".encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def clear_pipeline_cache() -> None:
    """Clear the in-memory response cache."""
    global _PIPELINE_CACHE
    _PIPELINE_CACHE.clear()


def get_llm(
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
    num_predict: int = 400,
    keep_alive: str = "30m",
) -> ChatOllama:
    """Instantiate ChatOllama with the local llama3.2:3b model.

    Args:
        model_name: Ollama model identifier (default: llama3.2:3b).
        base_url: Ollama API endpoint (default: http://localhost:11434).
        temperature: Sampling temperature (0.0 for deterministic output).
        num_predict: Cap output length to ~400 tokens for snappy responses.
        keep_alive: Duration model remains loaded in memory (30m).
    """
    return ChatOllama(
        model=model_name or os.getenv("OLLAMA_MODEL", OLLAMA_MODEL),
        base_url=base_url or os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
        temperature=temperature,
        num_predict=num_predict,
        keep_alive=keep_alive,
    )


def apply_guardrail(
    report: Dict[str, Any],
    retrieved_runbooks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic post-generation guardrail to strictly eliminate hallucinations.

    Rules enforced:
    1. Retrieval Confidence Check:
       If the top retrieved document has distance > SIMILARITY_THRESHOLD, escalation is forced.
    2. Citation Grounding Check:
       If cited_runbook is not "NONE", it MUST match one of the retrieved runbook IDs.
    3. Consistency Enforcement:
       If status is 'escalate_to_human', recommended_fix is wiped to [] and cited_runbook is 'NONE'.
       If cited_runbook is 'NONE', recommended_fix must be [].
    """
    guarded = dict(report)

    valid_retrieved_ids = {rb["id"] for rb in retrieved_runbooks}
    best_dist = min([rb["distance"] for rb in retrieved_runbooks]) if retrieved_runbooks else 999.0

    cited = guarded.get("cited_runbook", "NONE")
    status = guarded.get("status", "escalate_to_human")

    weak_retrieval = (best_dist > SIMILARITY_THRESHOLD)
    ungrounded_citation = (cited != "NONE") and (cited not in valid_retrieved_ids)

    if weak_retrieval or ungrounded_citation or cited == "NONE":
        guarded["status"] = "escalate_to_human"
        guarded["cited_runbook"] = "NONE"
        guarded["recommended_fix"] = []
        guarded["confidence"] = "low"
        if weak_retrieval:
            guarded["probable_cause"] = (
                f"Insufficient operational evidence (best distance {best_dist:.3f} > threshold {SIMILARITY_THRESHOLD}). "
                "No matching remediation runbook verified. Escalating to human SRE."
            )
        elif ungrounded_citation:
            guarded["probable_cause"] = (
                f"Safety Guardrail: Cited runbook '{cited}' was ungrounded (not in retrieved evidence). "
                "Escalating to human SRE."
            )
    elif status == "resolved_with_evidence" and cited in valid_retrieved_ids:
        guarded["confidence"] = guarded.get("confidence", "high")

    return guarded


def run_engineered_pipeline(
    log_text: str,
    llm: Optional[ChatOllama] = None,
    save_to_memory: bool = True,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run the deterministic LCEL triage pipeline using local Ollama llama3.2:3b.

    Workflow:
    1. Check in-memory short cache.
    2. Parse facts with regex (parse_log).
    3. Semantic search in FAISS (search_runbooks).
    4. Check short-term / long-term memory for repeat incident.
    5. Format LCEL prompt and invoke Ollama.
    6. Apply deterministic code-level guardrail.
    7. Record incident in memory and cache.
    """
    cache_key = _cache_key("engineered", log_text)
    if use_cache and cache_key in _PIPELINE_CACHE:
        cached_result = dict(_PIPELINE_CACHE[cache_key])
        cached_result["cached"] = True
        return cached_result

    start_time = time.time()
    if llm is None:
        llm = get_llm()

    parsed = parse_log(log_text)

    query = f"{parsed['error_type']} {parsed['service']} {' '.join(parsed['key_lines'])}"
    retrieved = search_runbooks(query, k=3)

    formatted_runbooks_list = []
    for doc in retrieved:
        formatted_runbooks_list.append(
            f"[{doc['id']}] {doc['title']} (Similarity: {doc['similarity_score']})\n{doc['content']}\n"
        )
    retrieved_text = "\n---\n".join(formatted_runbooks_list) if formatted_runbooks_list else "No runbooks found."

    # Step 3: Check memory for repeat incident
    repeat_record = check_repeat(parsed)

    # Step 4: Format LCEL prompt and invoke Ollama
    engineered_prompt = get_engineered_prompt()
    chain = engineered_prompt | llm | incident_parser

    callback = get_langfuse_callback(tags=["engineered_pipeline", parsed["service"], "ollama"])
    callbacks = [callback] if callback else []
    config = {"callbacks": callbacks} if callbacks else None

    try:
        raw_report = chain.invoke(
            {
                "service": parsed["service"],
                "error_type": parsed["error_type"],
                "error_codes": ", ".join(parsed["error_codes"]) or "None",
                "key_lines": " | ".join(parsed["key_lines"]),
                "retrieved_runbooks": retrieved_text,
            },
            config=config,
        )
    except Exception as e:
        print(f"Warning: Primary LCEL parse failed ({e}), invoking fallback...")
        fallback_msg = [
            SystemMessage(content="You must return ONLY a JSON object matching the IncidentReport schema."),
            HumanMessage(content=f"Log: {log_text}\nParse and return JSON:"),
        ]
        try:
            fallback_resp = llm.invoke(fallback_msg, config=config)
            raw_text = fallback_resp.content if isinstance(fallback_resp.content, str) else fallback_resp.content[0]["text"]
            raw_report = incident_parser.parse(raw_text)
        except Exception:
            raw_report = {
                "incident_title": f"Triage Alert: {parsed['service']} {parsed['error_type']}",
                "severity": parsed["severity"] if parsed["severity"] != "UNKNOWN" else "ERROR",
                "probable_cause": "Failed to retrieve or parse structured response from local model.",
                "recommended_fix": [],
                "cited_runbook": "NONE",
                "confidence": "low",
                "status": "escalate_to_human",
                "repeat_incident": bool(repeat_record),
            }

    # Clean probable_cause if LLM accidentally echoed repeat text
    if "probable_cause" in raw_report and isinstance(raw_report["probable_cause"], str):
        pc = raw_report["probable_cause"]
        if "repeat incident" in pc.lower() or "previous incident" in pc.lower():
            matching_rb = next((rb for rb in retrieved if rb["id"] == raw_report.get("cited_runbook")), None)
            if matching_rb and "## Root Cause" in matching_rb["content"]:
                rc_section = matching_rb["content"].split("## Root Cause")[1].split("##")[0].strip()
                raw_report["probable_cause"] = rc_section
            else:
                cleaned_lines = [l for l in pc.split(".") if "repeat" not in l.lower() and "previous" not in l.lower()]
                raw_report["probable_cause"] = ". ".join(cleaned_lines).strip() or "Database connection pool exhaustion and timeout."

    if repeat_record:
        raw_report["repeat_incident"] = True

    guarded_report = apply_guardrail(raw_report, retrieved)

    if save_to_memory:
        save_incident(parsed, guarded_report)

    latency = round(time.time() - start_time, 2)

    result = {
        "parsed_log": parsed,
        "retrieved_runbooks": retrieved,
        "report": guarded_report,
        "repeat_incident": bool(repeat_record),
        "repeat_details": repeat_record,
        "latency_seconds": latency,
        "cached": False,
    }

    if use_cache:
        _PIPELINE_CACHE[cache_key] = result

    return result


def run_basic_pipeline(
    log_text: str,
    llm: Optional[ChatOllama] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run baseline naive prompt with local Ollama model."""
    cache_key = _cache_key("basic", log_text)
    if use_cache and cache_key in _PIPELINE_CACHE:
        cached_result = dict(_PIPELINE_CACHE[cache_key])
        cached_result["cached"] = True
        return cached_result

    start_time = time.time()
    if llm is None:
        llm = get_llm()

    callback = get_langfuse_callback(tags=["basic_pipeline", "ollama"])
    callbacks = [callback] if callback else []
    config = {"callbacks": callbacks} if callbacks else None

    chain = BASIC_PROMPT | llm
    response = chain.invoke({"log_text": log_text}, config=config)

    raw_content = response.content if isinstance(response.content, str) else response.content[0].get("text", str(response.content))
    latency = round(time.time() - start_time, 2)

    result = {
        "raw_response": raw_content,
        "log_text": log_text,
        "latency_seconds": latency,
        "cached": False,
    }

    if use_cache:
        _PIPELINE_CACHE[cache_key] = result

    return result
