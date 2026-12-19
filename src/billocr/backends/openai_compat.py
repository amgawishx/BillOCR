"""Shared OpenAI-compatible endpoint transport for the model slots.

Each slot's configuration variable accepts either form: a local checkpoint
(HF hub id or filesystem path -> in-process transformers loading) or an
http(s) URL (-> one chat-completions call against that endpoint). The value
shape decides the transport at configuration time; nothing switches
mid-run. Endpoint mode requires the [endpoints] extra (openai) and never
imports torch.

Credential and model-name policy: the optional shared BILL_OCR_ENDPOINT_KEY
authenticates every slot endpoint, and the optional BILL_OCR_ENDPOINT_MODEL
names the model served there (many local servers ignore it; validating
endpoints require it). Both are read per call. Every call is bounded: one
attempt (SDK retries suppressed) under ENDPOINT_TIMEOUT, mirroring the
transcript lane's one-attempt-per-image contract - the sequential lanes
must never wait out a hung endpoint for the SDK's default minutes. The agent slot deliberately
keeps its own BILL_OCR_AGENT_* trio: it speaks the tool-capable protocol
with watchdog and session semantics the plain slots do not need.
"""

import logging
import os

LOGGER = logging.getLogger("endpoint")

# hard per-call budget for slot endpoints (seconds); the strictest lane is
# the sequential transcript queue, where an unbounded call stalls the batch
ENDPOINT_TIMEOUT = 600.0


def is_endpoint(value: str) -> bool:
    """True when a slot configuration value addresses an OpenAI-compatible
    endpoint rather than a local checkpoint."""
    v = (value or "").strip().lower()
    return v.startswith(("http://", "https://"))


def slot_content(request, fallback_prompt: str) -> list:
    """Maps an OpenAIRequest onto chat-completions content parts: image paths
    become data URIs, image_url parts pass through unchanged, and the text
    part - or the fallback instruction - closes the list."""
    from billocr.backends.media import data_uri_for

    texts = [p.text for p in request.content if p.type == "text" and p.text]
    content: list = []
    for part in request.content:
        if part.type == "image":
            if not part.image:
                raise ValueError("image part without image path")
            content.append(
                {"type": "image_url", "image_url": {"url": data_uri_for(part.image)}}
            )
        elif part.type == "image_url":
            content.append({"type": "image_url", "image_url": part.image_url})
    content.append({"type": "text", "text": texts[0] if texts else fallback_prompt})
    return content


def endpoint_chat(base_url: str, messages: list, label: str) -> str:
    """One blocking chat-completions call against a slot endpoint; returns
    the assistant text."""
    from openai import OpenAI

    client = OpenAI(
        base_url=base_url.strip(),
        api_key=os.environ.get("BILL_OCR_ENDPOINT_KEY") or "not-needed",
        timeout=ENDPOINT_TIMEOUT,
        max_retries=0,
    )
    try:
        resp = client.chat.completions.create(
            model=os.environ.get("BILL_OCR_ENDPOINT_MODEL", ""),
            messages=messages,
        )
        text = resp.choices[0].message.content or ""
    finally:
        client.close()  # release the connection pool; clients are per-call
    LOGGER.info("%s: endpoint replied (%d chars)", label, len(text))
    return text
