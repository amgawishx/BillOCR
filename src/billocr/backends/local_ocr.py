"""local_ocr: the transcript-reading slot. Configured through
BILL_OCR_MODEL, which accepts either a local vision-model id/path (loaded
in-process via transformers, [local] extra; images pass a
prepare/sharpen/contrast chain tuned for small encoders) or an http(s)
OpenAI-compatible endpoint URL ([endpoints] extra; the raw photograph goes
as a data URI - frontier endpoints handle phone photography directly). The
value shape selects the transport; nothing switches mid-run."""

import asyncio
import logging
import os
import time

from billocr.backends.openai_compat import endpoint_chat, is_endpoint, slot_content
from billocr.schemas.request_types import OpenAIRequest

LOGGER = logging.getLogger("local_ocr")

LOCAL_OCR_MODEL_ID = os.environ.get("BILL_OCR_MODEL", "")
# the full transcription instruction sent with each image
LOCAL_OCR_PROMPT = (
    "Transcribe the text in the bill in this image exactly as written. "
    "Results should be mixed Latin Numbers-Arabic according to the exact text."
)

_local_ocr_model = None
_local_ocr_processor = None


def _load_local_ocr():
    """Loads once on the first request from the HF cache or a local path;
    never at import time."""
    global _local_ocr_model, _local_ocr_processor
    if _local_ocr_model is None:
        if not LOCAL_OCR_MODEL_ID:
            raise ValueError(
                "BILL_OCR_MODEL is unset: the transcript slot requires a "
                "model id, local path, or endpoint URL"
            )
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        t0 = time.time()
        _local_ocr_processor = AutoProcessor.from_pretrained(LOCAL_OCR_MODEL_ID)
        _local_ocr_model = AutoModelForImageTextToText.from_pretrained(
            LOCAL_OCR_MODEL_ID,
            device_map="auto",
            low_cpu_mem_usage=True,
        ).eval()
        LOGGER.info("local OCR model loaded in %.1fs", time.time() - t0)
    return _local_ocr_model, _local_ocr_processor


def _bill_prepare(im):
    """Resamples frames toward ~2.4 MP for small vision encoders: every
    frame whose pixel area exceeds ~2.4 MP, and every page-ratio frame
    (long edge <= 2x the short edge, short edge >= 450 px), which includes
    upscaling smaller page-ratio frames to the common target scale."""
    from PIL import Image

    # page-ratio frames are resampled toward ~2.4 MP (upscaling included):
    # small encoders stall on large images and benefit from consistent scale
    w, h = im.size
    page = max(w, h) <= 2 * min(w, h) and min(w, h) >= 450
    if page or w * h > 2_400_000:
        k = (2_400_000 / (w * h)) ** 0.5
        im = im.resize(
            (max(32, int(w * k)), max(32, int(h * k))), Image.Resampling.LANCZOS
        )
    return im


def _bill_sharpen(im):
    """Applies sharpening with the 5-tap unsharp kernel prior to OCR (bill
    text tends to be faint)."""
    import cv2
    import numpy as np
    from PIL import Image

    arr = np.array(im)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    arr = cv2.filter2D(arr, -1, kernel)
    return Image.fromarray(arr)


def _local_ocr_transcribe(request: OpenAIRequest) -> str:
    """One blocking transcription attempt. The text part is a full
    transcription instruction (image-only requests fall back to the built-in
    prompt); the local image part passes through prepare -> sharpen ->
    contrast, the endpoint part travels as a data URI."""
    if is_endpoint(LOCAL_OCR_MODEL_ID):
        return endpoint_chat(
            LOCAL_OCR_MODEL_ID,
            [{"role": "user", "content": slot_content(request, LOCAL_OCR_PROMPT)}],
            "transcript slot",
        )
    import torch
    from PIL import Image, ImageEnhance

    model, processor = _load_local_ocr()
    # the text part carries the full transcription instruction;
    # image-only requests fall back to the built-in prompt
    texts = [p.text for p in request.content if p.type == "text" and p.text]
    content = []
    for part in request.content:
        if part.type == "image":
            if not part.image:
                raise ValueError("image part without image path")
            im = Image.open(part.image).convert("RGB")
            # this preprocessing chain feeds the local model
            im = ImageEnhance.Contrast(_bill_sharpen(_bill_prepare(im))).enhance(1.8)
            content.append({"type": "image", "image": im})
        elif part.type == "image_url":
            if not part.image_url:
                raise ValueError("image_url part without image_url")
            content.append({"type": "image", "image": part.image_url["url"]})
    content.append({"type": "text", "text": texts[0] if texts else LOCAL_OCR_PROMPT})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)
    # the unsupported multimodal argument is removed
    inputs.pop("mm_token_type_ids", None)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
    return processor.decode(
        out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )


async def local_ocr_request(request: OpenAIRequest) -> str:
    """Async wrapper: executes the local OCR transcription in a worker
    thread, with timing."""
    t0 = time.time()
    try:
        text = await asyncio.to_thread(_local_ocr_transcribe, request)
    except Exception as e:
        LOGGER.error("transcript reading failed: %s", e)
        raise
    LOGGER.info("transcript reading done in %.1fs (%d chars)", time.time() - t0, len(text))
    return text