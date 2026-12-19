"""ocr_items: the items-reading slot returning per-line {name, code} items
for the bill, configured through BILL_OCR_ITEMS_MODEL, which accepts either a
local vision-language model id/path (in-process; [local] extra) or an http(s)
OpenAI-compatible endpoint URL ([endpoints] extra). In local mode batch runs
hold parallel replicas (one worker each); a replica that exhausts its memory
mid-decode is retired and never retried - endpoint failures propagate per
image instead, since no instance can be exhausted. The value shape selects
the transport; nothing switches mid-run."""

import asyncio
import json
import logging
import os
import random
import re

from billocr.backends.openai_compat import (
    endpoint_chat,
    is_endpoint,
    slot_content,
)
from billocr.schemas.request_types import OpenAIRequest
from billocr.schemas.response_types import code_valid

LOGGER = logging.getLogger("ocr_items")

# The model id/path comes from BILL_OCR_ITEMS_MODEL.
OCR_ITEMS_MODEL_ID = os.environ.get("BILL_OCR_ITEMS_MODEL", "")
# Task prompt locked per task type by the upstream model family: free-form
# instructions can silently degrade quality. The default is the upstream
# structured-parse instruction for invoices/receipts (plain text lines); the
# configured VL model's own task instruction replaces it.
OCR_ITEMS_PROMPT = "提取图中的文字。"
OCR_ITEMS_SEED = 42

# Endpoint transports serve arbitrary frontier models, which do not share the
# upstream family's implicit output convention; this instruction states the
# per-line shape _extract_items parses explicitly (a price/quantity/barcode
# line, then the product name on the following line). Tuning surface for a
# specific endpoint model.
ITEMS_ENDPOINT_PROMPT = (
    "Transcribe every purchased line of this bill exactly as printed, one "
    "line per item, in this exact shape: '<line total price> <quantity> "
    "<barcode digits>' followed on the next line by the product name. "
    "Output only these lines - no headings, totals or commentary."
)

_ocr_items_model = None
_ocr_items_processor = None
_ocr_items_replicas: list = (
    []
)  # batch pipeline: parallel instances; index 0 is the singleton


def _load_ocr_items():
    """Loads once on the first request; the model is large and is never
    loaded at import time."""
    global _ocr_items_model, _ocr_items_processor
    if _ocr_items_model is None:
        if not OCR_ITEMS_MODEL_ID:
            raise ValueError("BILL_OCR_ITEMS_MODEL is unset: it must name the model id, local path, or endpoint URL")
        import torch
        from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

        _ocr_items_processor = AutoProcessor.from_pretrained(
            OCR_ITEMS_MODEL_ID, use_fast=False
        )
        _ocr_items_model = HunYuanVLForConditionalGeneration.from_pretrained(
            OCR_ITEMS_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
    return _ocr_items_model, _ocr_items_processor


def load_ocr_items_replicas(n: int = 3) -> list:
    """n parallel instances (the model is sufficiently small to support
    several concurrent instances). Index 0 additionally serves as the
    default singleton; if a subsequent replica exhausts its memory, the
    instances loaded thus far are retained."""
    global _ocr_items_model, _ocr_items_processor
    if is_endpoint(OCR_ITEMS_MODEL_ID):
        # endpoint transport: concurrency is request-level, not instance-level;
        # sentinels keep the worker topology unchanged without loading weights
        return [(None, None)] * max(int(n), 1)
    if not OCR_ITEMS_MODEL_ID:
        raise ValueError("BILL_OCR_ITEMS_MODEL is unset: it must name the model id, local path, or endpoint URL")
    import torch
    from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

    while len(_ocr_items_replicas) < n:
        proc = AutoProcessor.from_pretrained(OCR_ITEMS_MODEL_ID, use_fast=False)
        try:
            m = HunYuanVLForConditionalGeneration.from_pretrained(
                OCR_ITEMS_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
            ).eval()
        except Exception as e:
            LOGGER.error(
                "items replica %d failed to load (%s); keeping %d",
                len(_ocr_items_replicas),
                type(e).__name__,
                len(_ocr_items_replicas),
            )
            break
        if not _ocr_items_replicas:
            _ocr_items_model, _ocr_items_processor = m, proc
        _ocr_items_replicas.append((m, proc))
    return _ocr_items_replicas


def _ocr_items_transcribe(request: OpenAIRequest, replica=None) -> str:
    """One blocking greedy decode on the specified replica (or the default
    singleton); the seed is set because unseeded runs exhibited digit
    drift."""
    if is_endpoint(OCR_ITEMS_MODEL_ID):
        # the raw transcript flows back; _extract_items parses it downstream
        # exactly as for the local decode
        return endpoint_chat(
            OCR_ITEMS_MODEL_ID,
            [{"role": "user", "content": slot_content(request, ITEMS_ENDPOINT_PROMPT)}],
            "items slot",
        )
    import torch

    # an endpoint sentinel (None, None) is truthy: check membership
    # explicitly so a misplaced call can never bind None weights
    model, processor = (
        replica
        if replica is not None and replica[0] is not None
        else _load_ocr_items()
    )
    # do_sample=False denotes greedy decoding (temperature 0, no sampling).
    # The seed ensures reproducibility: with it, runs on the same image are
    # byte-identical; without it, digit drift appeared between runs.
    random.seed(OCR_ITEMS_SEED)
    torch.manual_seed(OCR_ITEMS_SEED)
    torch.cuda.manual_seed_all(OCR_ITEMS_SEED)

    texts = [p.text for p in request.content if p.type == "text" and p.text]
    content: list = []
    for part in request.content:
        if part.type == "image":
            content.append({"type": "image", "image": part.image})
        elif part.type == "image_url":
            content.append({"type": "image", "image": part.image_url["url"]})
    content.append({"type": "text", "text": texts[0] if texts else OCR_ITEMS_PROMPT})

    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=8000, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(gen, skip_special_tokens=True)[0]


# Post-processing: each item row has the form "<price> <qty> <barcode
# digits>"; the product name is the next non-price line. Captured digits
# pass code_valid; implausible values become None.
ITEM_ROW = re.compile(r"^\s*\d+(?:\.\d+)?\s+\d+\s+(\d+)\s*$")
PRICE_LINE = re.compile(r"^\d+(?:\.\d+)?$|\d+\.\d+$")


def _extract_items(text: str) -> list:
    """Parses the items-OCR transcript into per-line {name, code} dicts: a
    price line initiates an item, and the name is the next non-price line
    within the following two lines (Arabic names, so the price pattern
    matches unanchored)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items = []
    for i, line in enumerate(lines):
        m = ITEM_ROW.match(line)
        if not m:
            continue
        code = m.group(1) if code_valid(m.group(1)) else None
        name = ""
        for j in range(i + 1, min(i + 3, len(lines))):
            # search (not match): name and discount lines begin with
            # Arabic text, so the trailing-price pattern must match
            # unanchored
            if not PRICE_LINE.search(lines[j]):
                name = lines[j]
                break
        items.append({"name": name, "code": code})
    return items


async def ocr_items_request(request: OpenAIRequest, replica=None) -> str:
    """Async wrapper for the items-model decode; returns the per-line items
    as a JSON string. replica denotes one of the batch's parallel instances;
    None denotes the default singleton."""
    # replica: a (model, processor) pair from load_ocr_items_replicas - the
    # batch pipeline runs several instances in parallel; None denotes the
    # default singleton
    text = await asyncio.to_thread(_ocr_items_transcribe, request, replica)
    return json.dumps(_extract_items(text), ensure_ascii=False, indent=2)