"""EvidenceOps Observability and LangFuse Callback Integration.

Syllabus Concept:
    Unit V - Observability, LLM Tracing, Token and Cost Accounting.
    Connects Langfuse callback handlers for end-to-end LLM execution tracing.
    If credentials are missing or invalid, silently disables tracing and prints 'LangFuse disabled'.
"""

import os
from typing import Optional, List, Any
from dotenv import load_dotenv

load_dotenv()


def get_langfuse_callback(tags: Optional[List[str]] = None) -> Optional[Any]:
    """Initialize Langfuse callback handler if environment credentials are valid.

    Rules:
    - Reads LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY.
    - Reads host from LANGFUSE_HOST, with fallback to LANGFUSE_BASE_URL.
    - If keys are missing, prints 'LangFuse disabled' and returns None.
    - If keys are present and valid, configures environment for Langfuse 5.x and returns CallbackHandler.
    """
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    host = os.getenv("LANGFUSE_HOST", "").strip() or os.getenv("LANGFUSE_BASE_URL", "").strip() or "https://cloud.langfuse.com"

    if not public_key or not secret_key:
        print("LangFuse disabled")
        return None

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        # Set environment variables for Langfuse SDK
        os.environ["LANGFUSE_PUBLIC_KEY"] = public_key
        os.environ["LANGFUSE_SECRET_KEY"] = secret_key
        os.environ["LANGFUSE_HOST"] = host
        os.environ["LANGFUSE_BASEURL"] = host

        # Verification check
        client = Langfuse()
        if not client.auth_check():
            print("LangFuse disabled (Auth check failed)")
            return None

        handler = CallbackHandler()
        return handler
    except Exception as e:
        print(f"LangFuse disabled (Init failed: {e})")
        return None
