"""Provider dispatch for LLM requests: one entry point per provider string.

Backends import lazily per case: importing this dispatcher must never pull
the ML/browser stacks, so the dependency extras stay opt-in (README.md).
Each backend module owns its provider's transport and prompt handling.
"""

from typing import Literal

from billocr.schemas.request_types import OpenAIRequest

PROVIDERS = Literal["ocr_items", "agent", "local_ocr", "names"]


async def constructor(request: OpenAIRequest, provider: PROVIDERS) -> str:
    """Dispatches one OpenAI-shaped request to its backend and returns the
    model text."""
    match provider:
        case "ocr_items":
            from billocr.backends.ocr_items import ocr_items_request

            return await ocr_items_request(request)
        case "agent":
            from billocr.backends.agent import agent_request

            return await agent_request(request)
        case "local_ocr":
            from billocr.backends.local_ocr import local_ocr_request

            return await local_ocr_request(request)
        case "names":
            from billocr.backends.names import names_request

            return await names_request(request)
        case other:
            raise ValueError(f"Unrecognized provider '{other}' passed.")