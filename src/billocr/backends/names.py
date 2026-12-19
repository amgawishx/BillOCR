"""names: the name-aggregation slot - web-search titles condensed into
product names (the request's text part carries the data; the built-in prompt
wraps it). Configured through BILL_OCR_NAMES_MODEL, which accepts either a
local text-model id/path (in-process transformers; [local] extra) or an
http(s) OpenAI-compatible endpoint URL ([endpoints] extra). The value shape
selects the transport; nothing switches mid-run."""

import asyncio
import logging
import os

from billocr.backends.openai_compat import endpoint_chat, is_endpoint
from billocr.schemas.request_types import OpenAIRequest

LOGGER = logging.getLogger("names")

# The text model's id/path comes from BILL_OCR_NAMES_MODEL.
NAMES_MODEL_ID = os.environ.get("BILL_OCR_NAMES_MODEL", "")
# Built-in instruction; the request's text part is the data (product lines)
# spliced in - no default data, so a missing text part raises (below).
NAMES_PROMPT = (
    "aggregate and extract the full product name from the following data, "
    "return only one string\\name:\n {data}"
)

_names_model = None
_names_processor = None


def load_names():
    """Loads once on the first request; never at import time."""
    global _names_model, _names_processor
    if is_endpoint(NAMES_MODEL_ID):
        return None, None  # endpoint transport: no in-process model exists
    if _names_model is None:
        if not NAMES_MODEL_ID:
            raise ValueError(
                "BILL_OCR_NAMES_MODEL is unset: it must name the model id, "
                "local path, or endpoint URL"
            )
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        _names_processor = AutoProcessor.from_pretrained(NAMES_MODEL_ID, use_fast=False)
        _names_model = AutoModelForCausalLM.from_pretrained(
            NAMES_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
    return _names_model, _names_processor


def _names_transcribe(request: OpenAIRequest) -> str:
    """One blocking name aggregation. The text part carries the data itself
    (product lines) rather than an instruction - required here, unlike the
    vision backends; the built-in prompt supplies the wrapping instruction."""
    # The text part carries the data itself (product lines) rather than an
    # instruction - required here, unlike the vision backends that fall back
    # to a default.
    texts = [p.text for p in request.content if p.type == "text" and p.text]
    if not texts:
        raise ValueError(
            "names request must carry a text part with the data to aggregate"
        )
    instruction = NAMES_PROMPT.format(data=texts[0])
    if is_endpoint(NAMES_MODEL_ID):
        return endpoint_chat(
            NAMES_MODEL_ID,
            [{"role": "user", "content": [{"type": "text", "text": instruction}]}],
            "names slot",
        )
    import torch

    model, processor = load_names()
    messages = [
        {"role": "user", "content": [{"type": "text", "text": instruction}]}
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    # the unsupported multimodal argument is removed
    inputs.pop("mm_token_type_ids", None)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=8000, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(gen, skip_special_tokens=True)[0]


async def names_request(request: OpenAIRequest) -> str:
    """Async wrapper for the names-model text aggregation."""
    return await asyncio.to_thread(_names_transcribe, request)