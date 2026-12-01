"""EvidenceOps Incident Memory Module.

Syllabus Concept:
    Unit V - Agent Memory (Short-Term Session State vs. Long-Term Persistent State).
    Maintains incident history to automatically detect recurring operational anomalies.
    - Short-Term Memory: In-memory session tracking during the active triage workflow.
    - Long-Term Memory: Durable JSON persistence on disk (`data/incident_memory.json`).
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List

BASE_DIR = Path(__file__).resolve().parent.parent
MEMORY_FILE = BASE_DIR / "data" / "incident_memory.json"

# In-memory short-term session storage
_SHORT_TERM_MEMORY: List[Dict[str, Any]] = []


def _load_long_term_memory() -> List[Dict[str, Any]]:
    """Load persistent incident memory records from data/incident_memory.json."""
    if not MEMORY_FILE.exists():
        return []
    try:
        content = MEMORY_FILE.read_text(encoding="utf-8")
        return json.loads(content) if content.strip() else []
    except Exception:
        return []


def _save_long_term_memory(records: List[Dict[str, Any]]) -> None:
    """Save persistent incident records to data/incident_memory.json."""
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")


def check_repeat(parsed_log: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Check both short-term session and long-term storage for a matching incident.

    A repeat is identified when an earlier record has the same error_type and service.

    Args:
        parsed_log (Dict[str, Any]): Parsed incident facts.

    Returns:
        Optional[Dict[str, Any]]: The previous matching incident record if found, else None.
    """
    service = parsed_log.get("service", "").lower().strip()
    error_type = parsed_log.get("error_type", "").lower().strip()

    if not service or not error_type or service == "unknown-service":
        return None

    # 1. Check Short-Term Session Memory first
    for rec in reversed(_SHORT_TERM_MEMORY):
        if rec.get("service", "").lower() == service and rec.get("error_type", "").lower() == error_type:
            return rec

    # 2. Check Long-Term Persistent JSON Memory
    long_term = _load_long_term_memory()
    for rec in reversed(long_term):
        if rec.get("service", "").lower() == service and rec.get("error_type", "").lower() == error_type:
            return rec

    return None


def save_incident(
    parsed_log: Dict[str, Any],
    report: Dict[str, Any],
) -> Dict[str, Any]:
    """Record a triage incident into both short-term session and long-term disk memory.

    Args:
        parsed_log (Dict[str, Any]): Parsed log facts.
        report (Dict[str, Any]): Final incident report.

    Returns:
        Dict[str, Any]: The created memory record.
    """
    record = {
        "timestamp": datetime.now().isoformat(),
        "service": parsed_log.get("service", "unknown"),
        "error_type": parsed_log.get("error_type", "GenericError"),
        "severity": report.get("severity", "UNKNOWN"),
        "cited_runbook": report.get("cited_runbook", "NONE"),
        "incident_title": report.get("incident_title", ""),
        "status": report.get("status", "unknown"),
    }

    # Record into Short-Term Session Memory
    _SHORT_TERM_MEMORY.append(record)

    # Persist into Long-Term File Memory
    long_term = _load_long_term_memory()
    long_term.append(record)
    _save_long_term_memory(long_term)

    return record


def get_all_incidents() -> List[Dict[str, Any]]:
    """Retrieve all recorded incidents from persistent memory."""
    return _load_long_term_memory()


def clear_memory() -> None:
    """Clear both short-term session and long-term persistent memory."""
    global _SHORT_TERM_MEMORY
    _SHORT_TERM_MEMORY = []
    _save_long_term_memory([])
