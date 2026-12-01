"""EvidenceOps Prompt Templates and LCEL Schemas.

Syllabus Concept:
    Unit I & II - Prompt Engineering Principles, Role Prompting, Few-Shot Learning,
    Hallucination Reduction & Structured Output Parsing via LCEL.

    This module showcases:
    1. The Five Core Principles of Prompt Engineering:
       - Principle 1: Give Direction (Role prompting: Senior Site Reliability Engineer)
       - Principle 2: Specify Format (Strict JSON Schema via Pydantic/JsonOutputParser)
       - Principle 3: Provide Examples (Few-shot in-context demonstrations, including escalation)
       - Principle 4: Evaluate Quality (Explicit reasoning checklist and self-verification)
       - Principle 5: Divide Labor (Explicit workflow: Parse -> Retrieve -> Ground -> Formulate)
    2. Strict Hallucination Reduction:
       - "EVIDENCE-OR-ESCALATE" constraint: Fixes are forbidden unless backed by an explicit cited runbook.
    3. LCEL (LangChain Expression Language):
       - Clean declarative chain: prompt | llm | parser with fallback recovery.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
    AIMessagePromptTemplate,
)
from langchain_core.output_parsers import JsonOutputParser


# ---------------------------------------------------------------------------
# Strict Structured JSON Output Schema (Pydantic)
# ---------------------------------------------------------------------------
class IncidentReport(BaseModel):
    """Structured incident triage report grounded in verified operational evidence."""
    incident_title: str = Field(
        description="A concise summary of the incident (e.g., 'Order Service Connection Pool Exhaustion')"
    )
    severity: Literal["CRITICAL", "ERROR", "WARN", "INFO"] = Field(
        description="Operational severity level"
    )
    probable_cause: str = Field(
        description="Technical root cause identified from log evidence"
    )
    recommended_fix: List[str] = Field(
        default_factory=list,
        description="List of step-by-step remediation actions cited directly from the runbook. MUST be empty if no runbook matches."
    )
    cited_runbook: str = Field(
        description="The exact Runbook ID cited (e.g. 'RB-001') or 'NONE' if no runbook matches"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level in the diagnosis based on retrieved evidence"
    )
    status: Literal["resolved_with_evidence", "escalate_to_human"] = Field(
        description="Resolution status: 'resolved_with_evidence' if runbook matched, otherwise 'escalate_to_human'"
    )
    repeat_incident: bool = Field(
        default=False,
        description="Whether this represents a recurrence of an earlier incident"
    )


# Standard JSON Parser for LCEL
incident_parser = JsonOutputParser(pydantic_object=IncidentReport)


# ---------------------------------------------------------------------------
# Baseline Prompt (Naive One-Liner for Syllabus Comparison)
# ---------------------------------------------------------------------------
# Used in Unit I to demonstrate why un-engineered prompts fail:
# lacks role context, hallucination guards, format specification, and evidence rules.
BASIC_PROMPT_TEMPLATE = """Analyze this error log and tell me how to fix it:

Log:
{log_text}
"""
BASIC_PROMPT = PromptTemplate(
    template=BASIC_PROMPT_TEMPLATE,
    input_variables=["log_text"],
)


# ---------------------------------------------------------------------------
# Engineered Prompt (Demonstrating All Five Principles)
# ---------------------------------------------------------------------------

ENGINEERED_SYSTEM_PROMPT = """You are a Senior Site Reliability Engineer (SRE) and Lead Incident Commander at a Tier-1 cloud enterprise.
[PRINCIPLE 1: GIVE DIRECTION (Role Prompting)]
Your mission is to perform disciplined, evidence-based triage on production outages.
You are strictly evidence-grounded: you NEVER fabricate root causes or guess remediation commands.

[PRINCIPLE 2: SPECIFY FORMAT (Strict JSON Schema)]
You must output ONLY a valid JSON object matching this schema:
{format_instructions}

[CRITICAL FIELD RULE FOR PROBABLE_CAUSE]
"probable_cause" must describe the TECHNICAL root cause only (extracted directly from the matching runbook).
NEVER put repeat incident text, recurrence warnings, timestamps, or incident history in "probable_cause".
Recurrence is tracked strictly and exclusively via the "repeat_incident" boolean field.

[PRINCIPLE 4: EVALUATE QUALITY & ANTI-HALLUCINATION RULES]
1. EVIDENCE-OR-ESCALATE RULE:
   - You may recommend a fix ONLY if you can directly cite one of the retrieved runbooks below.
   - If the retrieved runbooks do NOT directly match the error, or if retrieval similarity is weak, you MUST set:
     "status": "escalate_to_human",
     "cited_runbook": "NONE",
     "recommended_fix": [],
     "confidence": "low"
   - Under NO circumstances are you allowed to invent, extrapolate, or recommend shell commands not explicitly written in a matching runbook.
2. CITATION INTEGRITY:
   - "cited_runbook" must be either an exact ID from the retrieved documents (e.g. "RB-001") or "NONE".
   - If no runbook matches, state "Insufficient operational runbook evidence; escalating to human engineer." in probable_cause.

[PRINCIPLE 5: DIVIDE LABOR (Structured Reasoning Protocol)]
Execute triage through four distinct cognitive stages:
Step A: Parse the telemetry facts (service name, error codes, and key failure messages).
Step B: Compare failure messages against the retrieved runbook symptoms and root causes.
Step C: If an exact runbook match is verified, extract its numbered fix steps. If not, trigger escalation.
Step D: Assemble the validated JSON report.
"""

# Few-shot demonstration pairs (Principle 3: Provide Examples)
FEW_SHOT_1_HUMAN = """PARSED LOG FACTS:
- Service: database-worker
- Error Type: ConnectionPoolExhausted
- Error Codes: ['HTTP_504']
- Key Lines: ['QueuePool limit of size 20 overflow 10 reached, connection timed out']

RETRIEVED RUNBOOKS:
[RB-001] Database Connection Pool Exhausted
Symptoms: QueuePool limit reached, 504 Gateway Timeout.
Root Cause: Client applications leak database connections or traffic spikes exhaust pool.
Remediation Steps:
1. Inspect active connections: SELECT count(*), state FROM pg_stat_activity GROUP BY state;
2. Terminate orphaned connections: SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction';
3. Temporarily increase pool size (DB_POOL_SIZE=50)."""

FEW_SHOT_1_AI = """{
  "incident_title": "Database Connection Pool Exhaustion on database-worker",
  "severity": "CRITICAL",
  "probable_cause": "Client applications leaked database connections or traffic spike saturated QueuePool limit (20 overflow 10).",
  "recommended_fix": [
    "Inspect active connections: SELECT count(*), state FROM pg_stat_activity GROUP BY state;",
    "Terminate orphaned connections: SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction';",
    "Temporarily increase pool size (DB_POOL_SIZE=50)."
  ],
  "cited_runbook": "RB-001",
  "confidence": "high",
  "status": "resolved_with_evidence",
  "repeat_incident": false
}"""

# Few-shot example for the escalation case (crucial for hallucination reduction)
FEW_SHOT_2_HUMAN = """PARSED LOG FACTS:
- Service: telemetry-consumer
- Error Type: ConsumerLagAlert
- Error Codes: []
- Key Lines: ['Kafka consumer group rebalance in progress', 'CommitFailedException: Commit cannot be completed']

RETRIEVED RUNBOOKS:
[RB-002] Disk Space Saturation
Symptoms: No space left on device, DiskPressure.
Remediation Steps: 1. df -h 2. truncate logs.

[RB-005] High CPU Utilization
Symptoms: CPU load average high, thread starvation.
Remediation Steps: 1. top -b 2. py-spy dump."""

FEW_SHOT_2_AI = """{
  "incident_title": "Kafka Consumer Lag and Group Rebalance Alert on telemetry-consumer",
  "severity": "CRITICAL",
  "probable_cause": "Insufficient operational runbook evidence; Kafka consumer lag and CommitFailedException do not match any available runbooks.",
  "recommended_fix": [],
  "cited_runbook": "NONE",
  "confidence": "low",
  "status": "escalate_to_human",
  "repeat_incident": false
}"""

CURRENT_INPUT_TEMPLATE = """PARSED LOG FACTS:
- Service: {service}
- Error Type: {error_type}
- Error Codes: {error_codes}
- Key Lines: {key_lines}

RETRIEVED RUNBOOKS:
{retrieved_runbooks}

Remember: Describe ONLY the technical root cause in "probable_cause". Do NOT include repeat incident text.
Analyze the incident and generate the verified JSON incident report:"""


def get_engineered_prompt() -> ChatPromptTemplate:
    """Build the production ChatPromptTemplate embodying all 5 prompt engineering principles."""
    format_instructions = incident_parser.get_format_instructions()

    messages = [
        SystemMessagePromptTemplate.from_template(
            ENGINEERED_SYSTEM_PROMPT,
            partial_variables={"format_instructions": format_instructions},
        ),
        # Few-Shot Demonstration 1: Grounded resolution
        HumanMessagePromptTemplate.from_template(FEW_SHOT_1_HUMAN, template_format="mustache"),
        AIMessagePromptTemplate.from_template(FEW_SHOT_1_AI, template_format="mustache"),
        # Few-Shot Demonstration 2: Guardrail escalation when evidence is lacking
        HumanMessagePromptTemplate.from_template(FEW_SHOT_2_HUMAN, template_format="mustache"),
        AIMessagePromptTemplate.from_template(FEW_SHOT_2_AI, template_format="mustache"),
        # Current incident invocation
        HumanMessagePromptTemplate.from_template(CURRENT_INPUT_TEMPLATE),
    ]

    return ChatPromptTemplate.from_messages(messages)
