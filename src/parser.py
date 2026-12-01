"""EvidenceOps Log Parser Tool.

Syllabus Concept:
    Unit IV - Tool Use / Function Calling & Information Extraction.
    This module implements a deterministic regex-based log parser that extracts
    structured telemetry (service name, error types, HTTP/database codes, timestamps,
    and severity) from raw, noisy DevOps logs without relying on LLM parsing.
    It is wrapped as a LangChain StructuredTool for agent consumption.
"""

import re
from typing import Dict, Any, List
from langchain_core.tools import tool


def parse_log(text: str) -> Dict[str, Any]:
    """Parse raw log text to extract structured incident facts using deterministic regex.

    Args:
        text (str): The raw log snippet to parse.

    Returns:
        Dict[str, Any]: Extracted metadata containing:
            - error_type: Best identified exception or error name
            - service: Affected microservice or component
            - error_codes: List of HTTP status codes or OS error numbers
            - timestamps: List of ISO/standard timestamps identified
            - severity: Highest detected severity (CRITICAL, FATAL, ERROR, WARN, INFO)
            - key_lines: Most informative diagnostic log lines
    """
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]

    # 1. Extract Timestamps (e.g., 2026-11-23 14:22:01.104 or 2026-11-23T00:00:00Z)
    timestamp_pattern = re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z)?\b")
    timestamps: List[str] = []
    for line in lines:
        matches = timestamp_pattern.findall(line)
        for m in matches:
            if m not in timestamps:
                timestamps.append(m)

    # 2. Extract Severity
    severity_order = ["FATAL", "CRITICAL", "ERROR", "WARN", "WARNING", "INFO"]
    found_severities = set()
    for line in lines:
        for sev in severity_order:
            if re.search(rf"\b{sev}\b", line, re.IGNORECASE):
                found_severities.add("CRITICAL" if sev == "FATAL" else sev.upper())

    highest_severity = "UNKNOWN"
    for sev in ["CRITICAL", "ERROR", "WARN", "WARNING", "INFO"]:
        if sev in found_severities:
            highest_severity = sev
            break

    # 3. Extract Service Name
    # Patterns like [order-service], service="checkout", pod payment-processor-xxx, deployment/order-service
    service = "unknown-service"
    service_match = re.search(
        r"\[([a-zA-Z0-9_\-]+(?:-service|-processor|-collector|-engine|-worker|-gateway|-node|\bapp\b))\]",
        text,
        re.IGNORECASE,
    )
    if not service_match:
        service_match = re.search(
            r"\b(?:pod|deployment|service|node)\s+([a-zA-Z0-9_\-]+)",
            text,
            re.IGNORECASE,
        )
    if not service_match:
        # Match bracketed tokens like [storage-node-4] or [analytics-engine]
        bracketed = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", text)
        filtered = [b for b in bracketed if b.upper() not in ["ERROR", "CRITICAL", "FATAL", "WARN", "INFO", "DEBUG"]]
        if filtered:
            service = filtered[0]
    else:
        service = service_match.group(1)

    # 4. Extract Error Codes (HTTP codes 4xx/5xx, Errno \d+, exit code \d+)
    error_codes: List[str] = []
    http_matches = re.findall(r"\bHTTP\s+([45]\d{2})\b|\bstatuscode:\s*([45]\d{2})\b|\bstatus\s+code\s+([45]\d{2})\b", text, re.IGNORECASE)
    for group in http_matches:
        for code in group:
            if code and code not in error_codes:
                error_codes.append(f"HTTP_{code}")

    errno_matches = re.findall(r"\bErrno\s+(-?\d+)\b", text, re.IGNORECASE)
    for code in errno_matches:
        formatted = f"Errno_{code}"
        if formatted not in error_codes:
            error_codes.append(formatted)

    exit_matches = re.findall(r"\bexit\s+code\s+(\d+)\b", text, re.IGNORECASE)
    for code in exit_matches:
        formatted = f"ExitCode_{code}"
        if formatted not in error_codes:
            error_codes.append(formatted)

    # 5. Extract Error Type (Python/Java/OS Exceptions, e.g. TimeoutError, QueuePool, OOMKilled, SSLError, gaierror)
    error_type = "GenericError"
    exception_match = re.search(
        r"\b([A-Z][a-zA-Z0-9]+(?:Error|Exception|Alert|Timeout))\b",
        text,
    )
    if exception_match:
        error_type = exception_match.group(1)
    elif "OOMKilled" in text or "out of memory" in text.lower():
        error_type = "OOMKilled"
    elif "CrashLoopBackOff" in text:
        error_type = "CrashLoopBackOff"
    elif "DiskPressure" in text:
        error_type = "DiskPressureAlert"
    elif "EADDRINUSE" in text or "already in use" in text.lower():
        error_type = "AddressAlreadyInUse"
    elif "QueuePool" in text:
        error_type = "ConnectionPoolExhausted"
    elif "SERVFAIL" in text or "gaierror" in text.lower():
        error_type = "DNSResolutionFailure"

    # 6. Extract Key Diagnostic Lines
    key_lines: List[str] = []
    for line in lines:
        if any(keyword in line.upper() for keyword in ["ERROR", "CRITICAL", "FATAL", "PANIC", "TIMEOUT", "OOMKILLED", "EXCEPTION"]):
            if len(key_lines) < 4:
                key_lines.append(line)

    if not key_lines and lines:
        key_lines = lines[:2]

    return {
        "error_type": error_type,
        "service": service,
        "error_codes": error_codes,
        "timestamps": timestamps,
        "severity": highest_severity,
        "key_lines": key_lines,
    }


@tool("parse_log")
def parse_log_tool(log_text: str) -> Dict[str, Any]:
    """Parse raw log lines to extract facts: error_type, service, error_codes, timestamps, severity, key_lines."""
    return parse_log(log_text)
